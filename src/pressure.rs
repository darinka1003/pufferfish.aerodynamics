//! Periodic pressure projection in Fourier space. Reuse all full-volume arrays.
//! For each x-slab do a real FFT in z and a complex FFT in y. The remaining
//! x transforms are batched after a blocked transpose to keep reads local.
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{num_complex::Complex32 as C, Fft, FftPlanner};
use std::sync::Arc;

pub struct Poisson {
    nx: usize,
    n: usize,
    zf: Arc<dyn RealToComplex<f32>>,
    zi: Arc<dyn ComplexToReal<f32>>,
    yf: Arc<dyn Fft<f32>>,
    yi: Arc<dyn Fft<f32>>,
    xf: Arc<dyn Fft<f32>>,
    xi: Arc<dyn Fft<f32>>,
    green: Vec<f32>,
    slabs: Vec<C>,
    columns: Vec<C>,
}

fn transpose(src: &[C], dst: &mut [C], width: usize, height: usize) {
    for (i, row) in src.chunks_exact(width).enumerate() {
        for (j, &z) in row.iter().enumerate() {
            dst[j * height + i] = z;
        }
    }
}

impl Poisson {
    pub fn new(nx: usize, n: usize) -> Self {
        let mut r = RealFftPlanner::<f32>::new();
        let mut c = FftPlanner::<f32>::new();
        let nz = n / 2 + 1;
        let count = nx * n * nz;
        let mut green = vec![0.; count];
        let symbol = |m| {
            (0..m)
                .map(|i| (4. * (std::f64::consts::PI * i as f64 / m as f64).sin().powi(2)) as f32)
                .collect::<Vec<_>>()
        };
        let (a, b) = (symbol(nx), symbol(n));
        // Fold the inverse FFT normalization into the symbol. Set the
        // singular zero mode to zero to choose the mean pressure.
        for z in 0..nz {
            for y in 0..n {
                for x in 0..nx {
                    if x + y + z != 0 {
                        green[(z * n + y) * nx + x] =
                            -1. / (a[x] + b[y] + b[z]) / (nx * n * n) as f32;
                    }
                }
            }
        }
        Self {
            nx,
            n,
            green,
            zf: r.plan_fft_forward(n),
            zi: r.plan_fft_inverse(n),
            xf: c.plan_fft_forward(nx),
            xi: c.plan_fft_inverse(nx),
            yf: c.plan_fft_forward(n),
            yi: c.plan_fft_inverse(n),
            slabs: vec![C::default(); count],
            columns: vec![C::default(); count],
        }
    }

    pub fn invert(&mut self, values: &mut [f32]) {
        let (nx, n) = (self.nx, self.n);
        let nz = n / 2 + 1;
        let plane = nz * n;
        let scratch_len = self
            .zf
            .get_scratch_len()
            .max(self.zi.get_scratch_len())
            .max(self.yf.get_inplace_scratch_len())
            .max(self.yi.get_inplace_scratch_len());
        let workspace = || (vec![C::default(); plane], vec![C::default(); scratch_len]);
        self.slabs
            .par_chunks_mut(plane)
            .zip(values.par_chunks_mut(n * n))
            .for_each_init(workspace, |(tmp, scratch), (out, rows)| {
                for (row, frequency) in rows.chunks_exact_mut(n).zip(tmp.chunks_exact_mut(nz)) {
                    self.zf
                        .process_with_scratch(row, frequency, scratch)
                        .unwrap();
                }
                transpose(tmp, out, nz, n);
                self.yf.process_with_scratch(out, scratch);
            });
        const TILE: usize = 16;
        let len = self
            .xf
            .get_inplace_scratch_len()
            .max(self.xi.get_inplace_scratch_len());
        let input = &self.slabs;
        self.columns
            .par_chunks_mut(TILE * nx)
            .enumerate()
            .for_each_init(
                || vec![C::default(); len],
                |buf, (i, batch)| {
                    let j = i * TILE;
                    let size = batch.len() / nx;
                    for (x, row) in input.chunks_exact(plane).enumerate() {
                        for (k, &value) in row[j..j + size].iter().enumerate() {
                            batch[k * nx + x] = value;
                        }
                    }
                    self.xf.process_with_scratch(batch, buf);
                    for (v, &g) in batch.iter_mut().zip(&self.green[j * nx..]) {
                        *v *= g;
                    }
                    self.xi.process_with_scratch(batch, buf);
                },
            );
        let columns = &self.columns;
        self.slabs
            .par_chunks_mut(plane * TILE)
            .enumerate()
            .for_each(|(i, batch)| {
                let x = i * TILE;
                let size = batch.len() / plane;
                for (j, line) in columns.chunks_exact(nx).enumerate() {
                    for (k, &v) in line[x..x + size].iter().enumerate() {
                        batch[k * plane + j] = v;
                    }
                }
            });
        self.slabs
            .par_chunks_mut(plane)
            .zip(values.par_chunks_mut(n * n))
            .for_each_init(workspace, |(tmp, scratch), (input, rows)| {
                self.yi.process_with_scratch(input, scratch);
                transpose(input, tmp, n, nz);
                for (row, frequency) in rows.chunks_exact_mut(n).zip(tmp.chunks_exact_mut(nz)) {
                    // Real-valued DC and Nyquist components, up to rounding.
                    frequency[0].im = 0.;
                    frequency[nz - 1].im = 0.;
                    self.zi
                        .process_with_scratch(frequency, row, scratch)
                        .unwrap();
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recovers_periodic_pressure() {
        let (nx, n) = (20, 12);
        let mut rhs = Vec::new();
        let mut reference = Vec::new();
        for x in 0..nx {
            for y in 0..n {
                for z in 0..n {
                    let angle = std::f32::consts::TAU;
                    let u = (angle * (x as f32 / nx as f32 + (y + 2 * z) as f32 / n as f32)).cos();
                    let eig = [nx as f32, n as f32, n as f32 / 2.]
                        .map(|l| -4. * (angle / (2. * l)).sin().powi(2));
                    reference.push(u);
                    rhs.push(u * eig.iter().sum::<f32>());
                }
            }
        }
        Poisson::new(nx, n).invert(&mut rhs);
        for (p, r) in rhs.iter().zip(reference) {
            assert!((p - r).abs() < 1e-5);
        }
    }
}

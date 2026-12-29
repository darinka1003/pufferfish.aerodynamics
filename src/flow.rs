//! Incompressible fractional-step solver on a periodic staggered (MAC) grid.
//! Variables are in units of R and U. At index i the velocity components
//! are on the three positive cell faces. z is contiguous in memory.
use crate::{
    geometry::{smooth, Part},
    pressure::Poisson,
};
use glam::{vec3, Mat3, Vec3};
use rayon::prelude::*;
use std::time::Instant;

type Velocity = [Vec<f32>; 3];
fn zeros(m: usize) -> Velocity {
    std::array::from_fn(|_| vec![0.; m])
}

#[derive(Copy, Clone)]
pub struct Grid {
    pub nx: usize,
    pub n: usize,
    pub r: usize,
}

#[derive(Clone, Copy)]
struct Row {
    p: usize,
    xp: usize,
    xm: usize,
    yp: usize,
    ym: usize,
    xpym: usize,
    xmyp: usize,
}

impl Grid {
    pub fn new(r: usize) -> Self {
        Self {
            nx: 10 * r,
            n: 6 * r,
            r,
        }
    }
    pub fn size(self) -> usize {
        self.nx * self.n * self.n
    }
    fn row(self, idx: usize) -> Row {
        let n = self.n;
        let (x, y) = (idx / n, idx % n);
        let (xp, xm) = ((x + 1) % self.nx, (x + self.nx - 1) % self.nx);
        let (yp, ym) = ((y + 1) % n, (y + n - 1) % n);
        let start = |i, j| (i * n + j) * n;
        Row {
            p: idx * n,
            xp: start(xp, y),
            xm: start(xm, y),
            yp: start(x, yp),
            ym: start(x, ym),
            xpym: start(xp, ym),
            xmyp: start(xm, yp),
        }
    }

    fn distance(self, parts: &[Part]) -> Vec<f32> {
        let r = self.r as f32;
        let origin = vec3(4., 3., 3.);
        let mut sdf = vec![10.0f32; self.size()];
        for part in parts {
            let (lo, hi) = part.bounds(Mat3::IDENTITY);
            let index = |p: Vec3| {
                ((p + origin) * r)
                    .ceil()
                    .as_uvec3()
                    .to_array()
                    .map(|a| a as usize)
            };
            let [x0, y0, z0] = index(lo - Vec3::splat(2. / r));
            let [x1, y1, z1] = index(hi + Vec3::splat(2. / r));
            for x in x0..self.nx.min(x1) {
                for y in y0..self.n.min(y1) {
                    for z in z0..self.n.min(z1) {
                        let p = vec3(x as f32, y as f32, z as f32) / r - origin;
                        let d = part.distance(p);
                        let old = &mut sdf[(x * self.n + y) * self.n + z];
                        let blend = part.blend;
                        let diff = (blend - (*old - d).abs()).max(0.);
                        *old = old.min(d)
                            - if blend > 0. {
                                diff * diff / (4. * blend)
                            } else {
                                0.
                            };
                    }
                }
            }
        }
        sdf
    }
}

struct Boundary {
    open: Velocity,
    sponge: Vec<f32>,
}
impl Boundary {
    fn new(g: Grid, parts: &[Part]) -> Self {
        let d = g.distance(parts);
        let mut open = zeros(g.size());
        let r = g.r as f32;
        let sponge: Vec<_> = (0..g.nx)
            .map(|x| {
                let p = x as f32 / r - 4.;
                smooth(((-2.74 - p) / 1.1).max((p - 4.26) / 1.45))
            })
            .collect();
        for row in 0..g.nx * g.n {
            let Row { p, xp, yp, .. } = g.row(row);
            for z in 0..g.n {
                let k = p + z;
                for (face, near) in open.iter_mut().zip([xp + z, yp + z, p + (z + 1) % g.n]) {
                    face[k] = (1. - sponge[row / g.n]) * smooth(0.5 + 0.5 * r * (d[k] + d[near]));
                }
            }
        }
        Self { open, sponge }
    }
}

// Evaluate all three components together. The previous RHS can be reused
// in-place, but the old velocities must stay readable until all rows finish.
struct Predictor {
    g: Grid,
    boundary: Boundary,
    cfl: f32,
    diffusion: f32,
    previous: Velocity,
}
impl Predictor {
    fn advance(&mut self, old: &Velocity, new: &mut Velocity, first: bool) {
        let g = self.g;
        let n = g.n;
        let [u, v, w] = old;
        let [a, b, c] = new;
        let [ha, hb, hc] = &mut self.previous;
        let (f, h) = if first { (1., 0.) } else { (1.5, 0.5) };
        let diff = self.diffusion;
        let half = 0.5 * self.cfl;
        let term = |mid, lo, hi, adv| diff * (hi + lo - 2. * mid) - half * adv * (hi - lo);
        let [ma, mb, mc] = &self.boundary.open;
        let sponge = &self.boundary.sponge;
        (
            a.par_chunks_mut(n),
            b.par_chunks_mut(n),
            c.par_chunks_mut(n),
            ha.par_chunks_mut(n),
            hb.par_chunks_mut(n),
            hc.par_chunks_mut(n),
        )
            .into_par_iter()
            .enumerate()
            .with_min_len(16)
            .for_each(|(row, (a, b, c, ha, hb, hc))| {
                let Row {
                    p,
                    xp,
                    xm,
                    yp,
                    ym,
                    xpym,
                    xmyp,
                } = g.row(row);
                let inlet = sponge[row / n];
                for z in 0..n {
                    let zm = if z == 0 { n - 1 } else { z - 1 };
                    let zp = if z + 1 == n { 0 } else { z + 1 };
                    let i = p + z;
                    // Average four adjacent transverse face velocities on each face.
                    let vx = 0.25 * ((v[i] + v[xp + z]) + (v[ym + z] + v[xpym + z]));
                    let wx = 0.25 * ((w[i] + w[xp + z]) + (w[p + zm] + w[xp + zm]));
                    let uy = 0.25 * ((u[i] + u[yp + z]) + (u[xm + z] + u[xmyp + z]));
                    let wy = 0.25 * ((w[i] + w[yp + z]) + (w[p + zm] + w[yp + zm]));
                    let uz = 0.25 * ((u[i] + u[p + zp]) + (u[xm + z] + u[xm + zp]));
                    let vz = 0.25 * ((v[i] + v[p + zp]) + (v[ym + z] + v[ym + zp]));
                    let rhs = |s: &[f32], ax, ay, az| {
                        term(s[i], s[xm + z], s[xp + z], ax)
                            + term(s[i], s[ym + z], s[yp + z], ay)
                            + term(s[i], s[p + zm], s[p + zp], az)
                    };
                    let du = rhs(u, u[i], vx, wx);
                    let dv = rhs(v, uy, v[i], wy);
                    let dw = rhs(w, uz, vz, w[i]);
                    a[z] = (u[i] + (f * du - h * ha[z])) * ma[i] + inlet;
                    b[z] = (v[i] + (f * dv - h * hb[z])) * mb[i];
                    c[z] = (w[i] + (f * dw - h * hc[z])) * mc[i];
                    ha[z] = du;
                    hb[z] = dv;
                    hc[z] = dw;
                }
            });
    }
}

fn divergence(g: Grid, field: &Velocity, q: &mut [f32]) {
    let [u, v, w] = field;
    q.par_chunks_mut(g.n).enumerate().for_each(|(row, out)| {
        let Row { p, xm, ym, .. } = g.row(row);
        for (z, value) in out.iter_mut().enumerate() {
            let i = p + z;
            let zm = if z == 0 { g.n - 1 } else { z - 1 };
            *value = (u[i] - u[xm + z]) + (v[i] - v[ym + z]) + (w[i] - w[p + zm]);
        }
    });
}

fn project(g: Grid, field: &mut Velocity, q: &mut [f32], poisson: &mut Poisson) {
    divergence(g, field, q);
    poisson.invert(q);
    let [u, v, w] = field;
    (
        u.par_chunks_mut(g.n),
        v.par_chunks_mut(g.n),
        w.par_chunks_mut(g.n),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(row, (a, b, c))| {
            let Row { p, xp, yp, .. } = g.row(row);
            for z in 0..g.n {
                let zp = if z + 1 == g.n { 0 } else { z + 1 };
                a[z] -= q[xp + z] - q[p + z];
                b[z] -= q[yp + z] - q[p + z];
                c[z] -= q[p + zp] - q[p + z];
            }
        });
}

pub struct Field {
    pub g: Grid,
    pub velocity: Velocity,
    pub re: f64,
    pub travel: f64,
}

impl Field {
    pub fn sample(&self, p: Vec3) -> Vec3 {
        let g = self.g;
        let coord = ((p + vec3(4., 3., 3.)) * g.r as f32).clamp(
            Vec3::ZERO,
            vec3((g.nx - 1) as f32, (g.n - 1) as f32, (g.n - 1) as f32),
        );
        let [x, y, z] = coord.as_uvec3().to_array().map(|val| val as usize);
        let [dx, dy, dz] = coord.fract().to_array();
        let mut result = Vec3::ZERO;
        for (i, wx) in [(x, 1. - dx), ((x + 1).min(g.nx - 1), dx)] {
            for (j, wy) in [(y, 1. - dy), ((y + 1).min(g.n - 1), dy)] {
                let k = (i * g.n + j) * g.n;
                let l = k + (z + 1).min(g.n - 1);
                for (axis, v) in self.velocity.iter().enumerate() {
                    result[axis] += wx * wy * ((1. - dz) * v[k + z] + dz * v[l]);
                }
            }
        }
        result
    }
}

pub fn solve(parts: &[Part], g: Grid, re: f64) -> Field {
    let start = Instant::now();
    let travel = 9.;
    let nu = 2. / re;
    let r = g.r as f64;
    let steps = (travel * r / 0.26_f64.min(0.115 / (nu * r))).ceil() as usize;
    let cfl = travel * r / steps as f64;
    let mut step = Predictor {
        g,
        boundary: Boundary::new(g, parts),
        previous: zeros(g.size()),
        cfl: cfl as f32,
        diffusion: (cfl * nu * r) as f32,
    };
    let mut poisson = Poisson::new(g.nx, g.n);
    let mut u = zeros(g.size());
    u[0].fill(1.);
    let mut next = zeros(g.size());
    let mut q = vec![0.; g.size()];
    eprintln!(
        "{} x {} x {}, Re={re}, {steps} steps, {} workers",
        g.nx,
        g.n,
        g.n,
        rayon::current_num_threads()
    );
    for _ in 0..8 {
        for (component, mask) in u.iter_mut().zip(&step.boundary.open) {
            component
                .par_iter_mut()
                .zip(mask)
                .for_each(|(a, m)| *a *= m);
        }
        for (slab, s) in u[0].chunks_exact_mut(g.n * g.n).zip(&step.boundary.sponge) {
            for a in slab {
                *a += s;
            }
        }
        project(g, &mut u, &mut q, &mut poisson);
    }
    for t in 0..steps {
        step.advance(&u, &mut next, t == 0);
        project(g, &mut next, &mut q, &mut poisson);
        std::mem::swap(&mut u, &mut next);
        if (t + 1) % 100 == 0 || t + 1 == steps {
            let max = u
                .iter()
                .flatten()
                .map(|x| {
                    if x.is_finite() {
                        x.abs()
                    } else {
                        f32::INFINITY
                    }
                })
                .fold(0., f32::max);
            assert!(max < 4., "unstable flow");
            eprintln!(
                "{}/{steps}   max component {max:.5} U    {:.2?}",
                t + 1,
                start.elapsed()
            );
        }
    }
    divergence(g, &u, &mut q);
    let residual = q.iter().map(|x| x.abs()).fold(0., f32::max) * g.r as f32;
    eprintln!("max |div u| = {residual:.3e} U/R");
    // Convert face velocities to cell centers for the tracer and the renderer.
    let [a, b, c] = &mut next;
    for row in 0..g.nx * g.n {
        let Row { p, xm, ym, .. } = g.row(row);
        for z in 0..g.n {
            let i = p + z;
            a[i] = 0.5 * (u[0][i] + u[0][xm + z]);
            b[i] = 0.5 * (u[1][i] + u[1][ym + z]);
            c[i] = 0.5 * (u[2][i] + u[2][p + (z + g.n - 1) % g.n]);
        }
    }
    eprintln!("Solver {:.3?}", start.elapsed());
    Field {
        g,
        velocity: next,
        re,
        travel,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_preserves_uniform_flow_and_removes_divergence() {
        let g = Grid::new(2);
        let mut flow = zeros(g.size());
        flow[0].fill(1.);
        let mut q = vec![0.; g.size()];
        let mut poisson = Poisson::new(g.nx, g.n);
        project(g, &mut flow, &mut q, &mut poisson);
        assert!(flow[0].iter().all(|v| *v == 1.));
        flow[0][14] = 1.67;
        flow[1][0] = 1.;
        flow[2][g.size() - 2] = -1.;
        project(g, &mut flow, &mut q, &mut poisson);
        divergence(g, &flow, &mut q);
        assert!(q.iter().all(|x| x.abs() < 1e-5));
    }
}

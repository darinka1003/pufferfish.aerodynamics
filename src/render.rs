//! Orthographic ray casting of the same implicit surfaces as the solver.
use crate::{
    flow::Field,
    geometry::{frame, smooth, Part, Shape},
};
use glam::{vec2, vec3 as v, Mat3, Vec3};
use rayon::prelude::*;

pub const VMAX: f32 = 1.25;
const BACK: f32 = -8.;
pub fn color(u: f32) -> Vec3 {
    const RAMP: [(f32, u32); 11] = [
        (0., 0x071583),
        (0.090, 0x0028ed),
        (0.215, 0x0081fc),
        (0.345, 0x00d3ff),
        (0.435, 0x00f2e5),
        (0.535, 0x00ed74),
        (0.61, 0x81f415),
        (0.686, 0xfbfa00),
        (0.8, 0xffae00),
        (0.91, 0xff4a05),
        (1., 0xec0000),
    ];
    let rgb = |x: u32| v((x >> 16) as f32, ((x >> 8) & 255) as f32, (x & 255) as f32) / 255.;
    let u = u.clamp(0., 1.);
    let j = RAMP.partition_point(|(at, _)| *at < u).max(1);
    let ((a, ca), (b, cb)) = (RAMP[j - 1], RAMP[j]);
    rgb(ca).lerp(rgb(cb), (u - a) / (b - a))
}

pub struct View {
    pub w: usize,
    pub h: usize,
    scale: f32,
    view: Mat3,
    center: Vec3,
    mult: Vec3,
}

impl View {
    pub fn new(w: usize) -> Self {
        let h = w * 17 / 25;
        let (yaw, pitch, roll) = (25f32.to_radians(), 10f32.to_radians(), 12f32.to_radians());
        let front = v(
            -yaw.sin() * pitch.cos(),
            pitch.sin(),
            yaw.cos() * pitch.cos(),
        );
        let eye = frame(front, Vec3::Y);
        let (right, top) = (-eye.z_axis, eye.y_axis);
        let view = Mat3::from_cols(
            roll.cos() * right - roll.sin() * top,
            roll.sin() * right + roll.cos() * top,
            front,
        )
        .transpose();
        let scale = w as f32 / 5.3;
        let center = v(
            w as f32 * 0.5 - 0.325 * scale,
            h as f32 * 0.5 - 0.025 * scale,
            0.,
        );
        Self {
            w,
            h,
            scale,
            view,
            center,
            mult: v(scale, -scale, 1.),
        }
    }
    pub fn screen(&self, p: Vec3) -> Vec3 {
        (self.view * p) * self.mult + self.center
    }
    fn world(&self, x: usize, y: usize, z: f32) -> Vec3 {
        self.view.transpose() * ((v(x as f32 + 0.5, y as f32 + 0.5, z) - self.center) / self.mult)
    }
}

fn hit(part: &Part, base: Vec3, ray: Vec3, lo: f32, hi: f32) -> f32 {
    if matches!(part.shape, Shape::Body | Shape::Eye | Shape::Cavity) {
        let s = part.local(base) / part.radius;
        let t = part.frame.transpose() * ray / part.radius;
        let a = t.dot(t);
        let b = s.dot(t);
        let disc = b * b - a * (s.dot(s) - 1.);
        return if disc >= 0. {
            (disc.sqrt() - b) / a
        } else {
            BACK
        };
    }
    let step = if part.shape == Shape::Spine {
        0.004
    } else {
        0.007
    };
    let mut z = hi;
    while z > lo {
        let d = part.distance(base + ray * z);
        if d < 0. {
            let mut end = z + 0.066;
            for _ in 0..14 {
                let mid = (z + end) * 0.5;
                if part.distance(base + ray * mid) < 0. {
                    z = mid;
                } else {
                    end = mid;
                }
            }
            return z;
        }
        z -= (0.75 * d).clamp(step, 0.065);
    }
    BACK
}

#[derive(Clone, Copy)]
struct Pixel {
    z: f32,
    part: u16,
}
fn trace(view: &View, parts: &[Part]) -> Vec<Pixel> {
    let mut pixels = vec![Pixel { z: BACK, part: 0 }; view.w * view.h];
    let ray = view.view.transpose().z_axis;
    let bounds: Vec<_> = parts
        .iter()
        .map(|part| {
            let (lo, hi) = part.bounds(view.view);
            let a = (v(lo.x, hi.y, 0.) * view.mult + view.center)
                .floor()
                .as_uvec3();
            let b = (v(hi.x, lo.y, 0.) * view.mult + view.center)
                .ceil()
                .as_uvec3();
            (a, b, lo.z, hi.z)
        })
        .collect();
    pixels
        .par_chunks_mut(view.w)
        .enumerate()
        .for_each(|(y, row)| {
            for (i, (part, &(a, b, lo, hi))) in parts.iter().zip(&bounds).enumerate() {
                if y < a.y as usize || y >= b.y as usize {
                    continue;
                }
                let left = (a.x as usize).min(view.w);
                for (j, pix) in row[left..(b.x as usize).min(view.w)].iter_mut().enumerate() {
                    if pix.z >= hi + part.blend {
                        continue;
                    }
                    let depth = hit(part, view.world(left + j, y, 0.), ray, lo, hi);
                    if depth <= BACK {
                        continue;
                    }
                    if depth > pix.z {
                        pix.part = i as u16;
                    }
                    let k = part.blend;
                    let t = (k - (depth - pix.z).abs()).max(0.);
                    pix.z = depth.max(pix.z) + if k > 0. { t * t / (4. * k) } else { 0. };
                }
            }
        });
    pixels
}

fn normal(depth: &[Pixel], i: usize, view: &View) -> Vec3 {
    let diff = |stride: usize| {
        let a = (depth[i].z - depth[i - stride].z) * view.scale;
        let b = (depth[i + stride].z - depth[i].z) * view.scale;
        if (a - b).abs() < 0.35 * (1. + a.abs().min(b.abs())) {
            0.5 * (a + b)
        } else if a.abs() < b.abs() {
            a
        } else {
            b
        }
    };
    v(-diff(1), diff(view.w), 1.).normalize()
}

// The camera framing leaves a margin larger than the occlusion kernel.
struct Ambient([[(isize, Vec3); 3]; 12]);
impl Ambient {
    fn new(view: &View) -> Self {
        Self(std::array::from_fn(|j| {
            let (s, c) = (j as f32 * std::f32::consts::PI / 6.).sin_cos();
            [0.016, 0.048, 0.108].map(|r| {
                let x = (view.scale * r * c).round();
                let y = (view.scale * r * s).round();
                (
                    y as isize * view.w as isize + x as isize,
                    v(x, -y, 0.) / view.scale,
                )
            })
        }))
    }
    fn shade(&self, pix: &[Pixel], i: usize, ns: Vec3) -> f32 {
        let mut shadow = 0.;
        for direction in &self.0 {
            let mut occ = 0f32;
            for &(delta, mut d) in direction {
                let Some(other) = pix.get(i.wrapping_add_signed(delta)) else {
                    continue;
                };
                d.z = other.z - pix[i].z;
                let length = d.length();
                occ = occ.max((ns.dot(d) / length - 0.08) * (1. - length / 0.30).max(0.));
            }
            shadow += occ;
        }
        (1. - 1.48 * shadow / 12.).clamp(0., 1.)
    }
}

fn eye(q: Vec3, ns: Vec3) -> Vec3 {
    let (a, b) = (q.z, q.y);
    let iris = 0.38 + 0.42 * (-b + 0.22).clamp(0., 1.) + 0.18 * (48. * a.atan2(b)).cos().powi(2);
    let col = (iris * v(0.075, 0.52, 0.75) + v(0.012, 0.029, 0.099))
        * (1. - 0.81 * smooth((vec2(a, b).length() - 0.75) / 0.13));
    let pupil = smooth((vec2(a + 0.055, b - 0.018).length() - 0.535) / 0.055);
    let glint = 0.87 * smooth((0.134 - vec2(a + 0.22, b - 0.31).length()) / 0.044)
        + 0.69 * smooth((0.055 - vec2(a + 0.022, b - 0.385).length()) / 0.024)
        + 0.19 * ns.dot(v(-0.2, 0.75, 1.).normalize()).max(0.).powi(33);
    v(0.008, 0.020, 0.072).lerp(col, pupil) + Vec3::splat(glint)
}

pub fn rgb8(c: Vec3) -> [u8; 3] {
    c.to_array().map(|x| (x * 255. + 0.5) as u8)
}

pub struct Picture {
    pub view: View,
    pub depth: Vec<f32>,
    pub rgb: Vec<u8>,
}

pub fn render(parts: &[Part], field: &Field, offset: f32, quick: bool) -> Picture {
    let (width, aa) = if quick { (1200, 1) } else { (2400, 2) };
    let view = View::new(width);
    let hd = View::new(width * aa);
    let rays = trace(&hd, parts);
    let ambient = Ambient::new(&hd);
    let sun = v(-0.44, 0.72, 0.61).normalize();
    let specular = (sun + Vec3::Z).normalize();
    let mut depth = vec![BACK; view.w * view.h];
    let mut rgb = vec![255; 3 * view.w * view.h];
    depth
        .par_chunks_mut(width)
        .zip(rgb.par_chunks_mut(3 * width))
        .enumerate()
        .for_each(|(y, (zs, colors))| {
            for (x, (z, out)) in zs
                .iter_mut()
                .zip(colors.as_chunks_mut::<3>().0.iter_mut())
                .enumerate()
            {
                let mut total = Vec3::ZERO;
                for dy in 0..aa {
                    for dx in 0..aa {
                        let (xx, yy) = (x * aa + dx, y * aa + dy);
                        let i = yy * hd.w + xx;
                        let pixel = rays[i];
                        if pixel.z == BACK {
                            total += Vec3::ONE;
                            continue;
                        }
                        *z = z.max(pixel.z);
                        let p = hd.world(xx, yy, pixel.z);
                        let part = &parts[pixel.part as usize];
                        let ns = normal(&rays, i, &hd);
                        let mut rgb = if part.shape == Shape::Eye {
                            eye(part.local(p) / 0.189, ns)
                        } else {
                            let velocity = field.sample(p + offset * (hd.view.transpose() * ns));
                            let base = color(velocity.length() / VMAX);
                            let ao = ambient.shade(&rays, i, ns);
                            let lum = (0.8 + 0.2 * ns.dot(sun) + 0.085 * ns.z) * (0.45 + 0.55 * ao);
                            let spec = 0.075 * ns.dot(specular).max(0.).powi(38)
                                + 0.035 * (1. - ns.z).powi(4);
                            base * lum + Vec3::splat(spec)
                        };
                        if part.shape == Shape::Cavity {
                            rgb *= v(0.093, 0.128, 0.235);
                        }
                        total += rgb.clamp(Vec3::ZERO, Vec3::ONE);
                    }
                }
                out.copy_from_slice(&rgb8(total / (aa * aa) as f32));
            }
        });
    Picture { view, depth, rgb }
}

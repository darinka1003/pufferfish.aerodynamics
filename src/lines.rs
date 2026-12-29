//! RK4 streamlines in a frozen velocity snapshot. The projection, depths
//! and distances to their strokes are cached once for all 240 movie frames.
use crate::{
    flow::Field,
    geometry::smooth,
    render::{color, rgb8, Picture, VMAX},
};
use glam::{vec2, vec3, Vec3};

const SEEDS: [(f32, f32); 16] = [
    (-2.13, -0.37),
    (-1.81, -0.46),
    (-1.36, -0.29),
    (-1.02, -0.44),
    (-0.71, -0.22),
    (-0.36, -0.36),
    (-0.02, -0.65),
    (0.206, -0.42),
    (0.45, -0.23),
    (0.91, -0.25),
    (1.25, -0.47),
    (1.79, -0.28),
    (2.16, -0.30),
    (0.058, 0.786),
    (0.825, 0.694),
    (1.353, 0.855),
];
const DT: f32 = 0.0125;

fn rk4(field: &Field, p: Vec3, a: Vec3) -> Vec3 {
    let b = field.sample(p + 0.5 * DT * a);
    let c = field.sample(p + 0.5 * DT * b);
    let d = field.sample(p + DT * c);
    p + (DT / 6.) * (a + 2. * b + 2. * c + d)
}

struct Stroke {
    index: usize,
    tint: Vec3,
    opacity: f32,
    fade: f32,
    time: f32,
    distance: f32,
}
pub struct Lines {
    strokes: Vec<Stroke>,
    size: f32,
}

impl Lines {
    pub fn new(pic: &Picture, field: &Field) -> Self {
        let camera = &pic.view;
        let (width, height) = (camera.w, camera.h);
        let size = width as f32 / 1200.;
        let rad = 1.41 * size + 0.61;
        let mut strokes: Vec<Stroke> = Vec::new();
        let mut index = vec![usize::MAX; width * height];
        for (j, (y, z)) in SEEDS.into_iter().enumerate() {
            let mut p = vec3(-3.82, y, z);
            let mut a = camera.screen(p);
            let mut velocity = field.sample(p);
            let start = strokes.len();
            for step in 0..1000 {
                let speed = velocity.length();
                let next = rk4(field, p, velocity);
                velocity = field.sample(next);
                let end_speed = velocity.length();
                let b = camera.screen(next);
                let delta = b - a;
                let length_sq = delta.truncate().length_squared().max(1e-10);
                let lo = (a.min(b) - Vec3::splat(rad)).floor().as_uvec3();
                let hi = (a.max(b) + Vec3::splat(rad)).ceil().as_uvec3();
                for py in lo.y as usize..height.min(hi.y as usize) {
                    for px in lo.x as usize..width.min(hi.x as usize) {
                        let d = vec2(px as f32 + 0.5, py as f32 + 0.5) - a.truncate();
                        let t = (d.dot(delta.truncate()) / length_sq).clamp(0., 1.);
                        let pos = py * width + px;
                        let distance = (d - t * delta.truncate()).length();
                        if distance > rad || a.z + t * delta.z <= pic.depth[pos] {
                            continue;
                        }
                        let cached = index[pos];
                        if cached != usize::MAX && strokes[cached].distance <= distance {
                            continue;
                        }
                        let opacity = if pic.depth[pos] > -5. {
                            0.40
                        } else if z > 0. {
                            0.61
                        } else {
                            0.52
                        };
                        let fade = 1.
                            - smooth((py as f32 / height as f32 - 0.834) / 0.05)
                                * (1.
                                    - smooth(
                                        ((px as f32 / width as f32 - 0.5).abs() - 0.204) / 0.086,
                                    ));
                        let tint = 0.73 * color(((1. - t) * speed + t * end_speed) / VMAX);
                        let time = (step as f32 + t) * DT + 0.361 * j as f32;
                        let stroke = Stroke {
                            index: pos,
                            tint,
                            opacity,
                            fade,
                            time,
                            distance,
                        };
                        if cached == usize::MAX {
                            index[pos] = strokes.len();
                            strokes.push(stroke);
                        } else {
                            strokes[cached] = stroke;
                        }
                    }
                }
                p = next;
                a = b;
                if p.x > 4.9 {
                    break;
                }
            }
            for s in &strokes[start..] {
                index[s.index] = usize::MAX;
            }
        }
        Self { strokes, size }
    }

    pub fn paint(&self, image: &mut [u8], phase: Option<f32>, legend: bool) {
        for s in &self.strokes {
            let (width, opacity) = if let Some(phase) = phase {
                let u = (s.time - phase + 0.5).rem_euclid(1.) - 0.5;
                let pulse = (-((u + 0.066) / 0.118).powi(2)).exp();
                let dot = (-(u / 0.024).powi(2)).exp();
                (
                    0.65 + 0.39 * pulse + 0.28 * dot,
                    (s.opacity * (0.48 + 0.85 * pulse + 0.64 * dot)).min(0.97),
                )
            } else {
                (0.90, s.opacity)
            };
            let alpha = opacity
                * (0.53 + width * self.size - s.distance).clamp(0., 1.)
                * if legend { s.fade } else { 1. };
            let offset = 3 * s.index;
            let pixel = &mut image[offset..offset + 3];
            let old = vec3(pixel[0] as f32, pixel[1] as f32, pixel[2] as f32) / 255.;
            pixel.copy_from_slice(&rgb8(old.lerp(s.tint, alpha)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::Grid;
    #[test]
    fn uniform_wind_advances_at_inlet_speed() {
        let g = Grid::new(1);
        let field = Field {
            g,
            velocity: [vec![1.; g.size()], vec![0.; g.size()], vec![0.; g.size()]],
            re: 260.,
            travel: 9.,
        };
        let start = vec3(-1.3, 0.41, -0.16);
        let initial = field.sample(start);
        let speed = initial.length();
        let next = rk4(&field, start, initial);
        assert!((speed - 1.).abs() < 1e-6);
        assert!((next - start - Vec3::X * DT).length() < 1e-6);
    }
}

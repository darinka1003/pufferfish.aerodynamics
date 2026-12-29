//! Shared implicit surfaces. Columns of the local frame are world-space axes.
use glam::{vec2, vec3 as v, Mat3, Vec3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Body,
    Eye,
    Cavity,
    Lips,
    Spine,
    Fan { rays: f32, wave: f32 },
}

pub struct Part {
    pub shape: Shape,
    pub center: Vec3,
    pub radius: Vec3,
    pub frame: Mat3,
    pub blend: f32,
}

pub fn smooth(x: f32) -> f32 {
    let x = x.clamp(0., 1.);
    x * x * (3. - 2. * x)
}

pub fn frame(dir: Vec3, up: Vec3) -> Mat3 {
    let x = dir.normalize();
    let z = x.cross(up).normalize();
    Mat3::from_cols(x, z.cross(x), z)
}

fn corner(d: f32, h: f32) -> f32 {
    d.max(h).min(0.) + vec2(d.max(0.), h.max(0.)).length()
}

impl Part {
    pub fn local(&self, p: Vec3) -> Vec3 {
        self.frame.transpose() * (p - self.center)
    }

    pub fn bounds(&self, view: Mat3) -> (Vec3, Vec3) {
        let mut r = self.radius;
        if let Shape::Fan { wave, .. } = self.shape {
            r.z += wave.abs();
        }
        let axes = view * self.frame;
        let extent = axes.x_axis.abs() * r.x
            + axes.y_axis.abs() * r.y
            + axes.z_axis.abs() * r.z
            + Vec3::splat(0.012);
        let p = view * self.center;
        (p - extent, p + extent)
    }

    pub fn distance(&self, p: Vec3) -> f32 {
        let local = self.local(p);
        let [x, y, z] = local.to_array();
        let [a, b, c] = self.radius.to_array();
        match self.shape {
            Shape::Body | Shape::Eye | Shape::Cavity => {
                ((local / self.radius).length() - 1.) * self.radius.min_element()
            }
            Shape::Lips => {
                let q = vec2(y / 0.09, z / 0.151).length();
                vec2(x + 0.021 * (z / 0.15).powi(2), (q - 1.) * 0.104).length()
                    - (0.044 - 0.009 * y / 0.1)
            }
            Shape::Spine => {
                let t = ((x + a) / (2. * a)).clamp(0., 1.);
                let d = vec2(y, z).length() - (b * (1. - t) * (1. - 0.5 * t) + 0.004);
                corner(d, x.abs() - a)
            }
            Shape::Fan { rays, wave } => {
                let t = ((x + a) / (2. * a)).clamp(0., 1.);
                let half = b * (0.225 + 0.775 * t.powf(0.88));
                let s = y / half;
                let ray = (rays * std::f32::consts::PI * (s + 1.)).cos();
                let end = x - a + a * (0.29 * s * s - 0.027 * ray);
                let side = (y.abs() - half).max((-x - a).max(end));
                let mid = wave * t * t + c * 0.16 * t * ray;
                corner(
                    side,
                    (z - mid).abs() - c * (0.88 - 0.58 * t + 0.14 * t * ray),
                ) - 0.005
            }
        }
    }
}

fn ellipsoid(center: Vec3, radius: Vec3, blend: f32) -> Part {
    Part {
        center,
        radius,
        frame: Mat3::IDENTITY,
        blend,
        shape: Shape::Body,
    }
}

fn fan(start: Vec3, end: Vec3, width: f32, thick: f32, rays: f32, wave: f32, up: Vec3) -> Part {
    Part {
        center: (start + end) * 0.5,
        radius: v((end - start).length() * 0.5, width, thick),
        frame: frame(end - start, up),
        blend: 0.016,
        shape: Shape::Fan { rays, wave },
    }
}

pub fn fish() -> Vec<Part> {
    let mut parts = vec![
        ellipsoid(Vec3::ZERO, v(1.158, 1., 0.984), 0.),
        ellipsoid(v(-0.545, 0.216, 0.), v(0.654, 0.551, 0.770), 0.135),
        ellipsoid(v(-1.075, 0.166, 0.), v(0.245, 0.239, 0.315), 0.110),
    ];
    for s in [-1., 1.] {
        let center = v(-0.895, 0.387, s * 0.535);
        let eye = frame(v(-0.70, 0.32, s * 0.737), Vec3::Y);
        parts.push(Part {
            frame: eye,
            ..ellipsoid(center, v(0.200, 0.237, 0.244), 0.064)
        });
        parts.push(Part {
            frame: eye,
            shape: Shape::Eye,
            ..ellipsoid(center + 0.064 * eye.x_axis, v(0.175, 0.189, 0.189), 0.009)
        });
        let nost = frame(v(-0.91, 0.33, s * 0.35), Vec3::Y);
        let center = v(-1.201, 0.308, 0.137 * s);
        parts.push(Part {
            frame: nost,
            ..ellipsoid(center, v(0.052, 0.057, 0.060), 0.030)
        });
        parts.push(Part {
            frame: nost,
            shape: Shape::Cavity,
            ..ellipsoid(center + 0.045 * nost.x_axis, v(0.009, 0.016, 0.023), 0.0)
        });
    }
    let mouth = frame(v(-1., 0.115, 0.), Vec3::Y);
    parts.push(Part {
        frame: mouth,
        shape: Shape::Cavity,
        ..ellipsoid(v(-1.310, 0.142, 0.), v(0.048, 0.091, 0.152), 0.021)
    });
    parts.push(Part {
        frame: mouth,
        shape: Shape::Lips,
        ..ellipsoid(v(-1.355, 0.145, 0.), v(0.088, 0.16, 0.232), 0.012)
    });
    parts.push(Part {
        frame: frame(v(1., 0.09, 0.), Vec3::Y),
        ..ellipsoid(v(1.160, 0.132, 0.), v(0.505, 0.142, 0.130), 0.150)
    });
    parts.push(fan(
        v(1.405, 0.145, 0.),
        v(2.315, 0.202, -0.04),
        0.414,
        0.056,
        14.,
        -0.08,
        Vec3::Y,
    ));
    parts.push(fan(
        v(0.70, 0.527, 0.),
        v(1.260, 0.885, 0.),
        0.191,
        0.036,
        9.,
        0.017,
        Vec3::NEG_X,
    ));
    parts.push(fan(
        v(0.70, -0.487, 0.),
        v(1.265, -0.655, 0.),
        0.163,
        0.035,
        8.,
        -0.009,
        Vec3::Y,
    ));
    for s in [-1., 1.] {
        parts.push(ellipsoid(
            v(-0.394, 0.092, s * 0.913),
            v(0.132, 0.158, 0.104),
            0.052,
        ));
        parts.push(fan(
            v(-0.445, 0.111, s * 0.909),
            v(0.118, 0.010, s * 1.295),
            0.244,
            0.044,
            10.,
            s * 0.061,
            Vec3::Y,
        ));
    }
    // Freeze the original seeded layout so the two solvers see the same fish.
    for row in include_str!("../assets/spines.csv").lines().skip(1) {
        let mut nums = row
            .split(',')
            .map(|x| x.parse::<f32>().expect("invalid spine coordinate"));
        let [x, y, z, a, b, c] =
            std::array::from_fn(|_| nums.next().expect("missing spine coordinate"));
        let (base, tip) = (v(x, y, z), v(a, b, c));
        parts.push(Part {
            shape: Shape::Spine,
            center: (base + tip) * 0.5,
            radius: v((tip - base).length() * 0.5, 0.076, 0.076),
            frame: frame(tip - base, Vec3::Y),
            blend: 0.026,
        });
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_matches_the_reference() {
        let parts = fish();
        assert_eq!(
            parts.iter().filter(|p| p.shape == Shape::Spine).count(),
            205
        );
        assert_eq!(
            parts
                .iter()
                .filter(|p| matches!(p.shape, Shape::Fan { .. }))
                .count(),
            5
        );
        for p in parts {
            assert!(p.frame.is_finite());
            assert!((p.frame.determinant() - 1.).abs() < 1e-5);
            let (lo, hi) = p.bounds(Mat3::IDENTITY);
            assert!(lo.cmplt(p.center).all() && p.center.cmplt(hi).all());
        }
    }
}

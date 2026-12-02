//! Angular fitting in the lens-corrected, square-pixel image plane.
use super::{Mode, Segment};
use glam::{DMat3, DQuat, DVec3, EulerRot};
use std::f64::consts::{FRAC_PI_2, PI};

pub(super) struct Line {
    normal: DVec3,
    vertical: bool,
    weight: f64,
}

impl Line {
    pub fn new(segment: &Segment, f: f64, vertical: bool, weight: f64) -> Self {
        let [a, b, c] = segment.plane();
        // Kᵀ l is the normal of the plane through this image line and the optical center.
        Self {
            normal: DVec3::new(f * a, f * b, c),
            vertical,
            weight,
        }
    }

    fn residual(&self, inverse: DQuat) -> (f64, DVec3) {
        let n = inverse * self.normal;
        let xy2 = n.x * n.x + n.y * n.y;
        if xy2 <= f64::EPSILON * n.length_squared() {
            return (f64::INFINITY, DVec3::ZERO);
        }
        let target = if self.vertical { 0. } else { FRAC_PI_2 };
        let angle = (n.y.atan2(n.x) - target + FRAC_PI_2).rem_euclid(PI) - FRAC_PI_2;
        // With R' = R exp(δ), the corrected normal changes by n × δ.
        let scale = n.z / xy2;
        (angle, DVec3::new(n.x * scale, n.y * scale, -1.))
    }
}

/// Fit only the requested slider coordinates in a single-axis mode. Both uses
/// body-frame SO(3) increments. All three use the renderer's Y-X-Z convention.
fn step_axes(pose: DQuat, mode: Mode) -> DMat3 {
    match mode {
        Mode::Both => DMat3::IDENTITY,
        Mode::Vertical => {
            let (_, _, roll) = pose.to_euler(EulerRot::YXZ);
            DMat3::from_cols(
                DQuat::from_rotation_z(-roll) * DVec3::X,
                DVec3::ZERO,
                DVec3::Z,
            )
        }
        Mode::Horizontal => DMat3::from_cols(DVec3::ZERO, pose.inverse() * DVec3::Y, DVec3::Z),
    }
}

fn step(pose: DQuat, delta: DVec3, mode: Mode) -> DQuat {
    if mode == Mode::Both {
        (pose * DQuat::from_scaled_axis(delta)).normalize()
    } else {
        let (yaw, pitch, roll) = pose.to_euler(EulerRot::YXZ);
        DQuat::from_euler(
            EulerRot::YXZ,
            yaw + delta.y,
            pitch + delta.x,
            roll + delta.z,
        )
    }
}

fn least_squares(lines: &[Line], weights: &[f64], mode: Mode, mut pose: DQuat) -> DQuat {
    for _ in 0..24 {
        let inverse = pose.inverse();
        let basis = step_axes(pose, mode).transpose();
        let mut hessian = DMat3::ZERO;
        let mut gradient = DVec3::ZERO;
        let mut cost = 0.;
        for (line, &w) in lines.iter().zip(weights) {
            let (angle, jacobian) = line.residual(inverse);
            let j = basis * jacobian;
            gradient += w * angle * j;
            let v = w * j;
            hessian += DMat3::from_cols(v * j.x, v * j.y, v * j.z);
            cost += w * angle * angle;
        }
        // A fixed coordinate has a zero Jacobian. Damping also conditions
        // nearly parallel rays when guides are close together in the image.
        let damping = 1e-10 * (hessian.x_axis.x + hessian.y_axis.y + hessian.z_axis.z);
        let mut delta = -(hessian + DMat3::IDENTITY * damping).inverse() * gradient;
        if !delta.is_finite() || delta.length() < 1e-10 {
            break;
        }
        let mut improved = false;
        for _ in 0..12 {
            let candidate = step(pose, delta, mode);
            let inverse = candidate.inverse();
            let next: f64 = lines
                .iter()
                .zip(weights)
                .map(|(line, w)| w * line.residual(inverse).0.powi(2))
                .sum();
            if next < cost {
                pose = candidate;
                improved = true;
                break;
            }
            delta *= 0.5;
        }
        if !improved {
            break;
        }
    }
    pose
}

pub(super) fn fit(lines: &[Line], mode: Mode, initial: DQuat, manual: bool) -> DQuat {
    let mut weights: Vec<_> = lines.iter().map(|line| line.weight).collect();
    let mut pose = least_squares(lines, &weights, mode, initial);
    if !manual {
        return pose;
    }

    // Lawson reweighting approximates the minimum worst angular error over
    // the explicitly enabled guides. Seed with length weights, then let the
    // guides with the largest remaining errors pull on the same rotation.
    let mut best = pose;
    let mut best_error = f64::INFINITY;
    for _ in 0..80 {
        let inverse = pose.inverse();
        let errors: Vec<_> = lines
            .iter()
            .map(|line| line.residual(inverse).0.abs())
            .collect();
        let worst = errors.iter().copied().fold(0., f64::max);
        if worst < best_error {
            best = pose;
            best_error = worst;
        }
        if worst < 1e-8 {
            break;
        }
        for (w, e) in weights.iter_mut().zip(errors) {
            *w = (*w * (e / worst)).max(1e-15);
        }
        pose = least_squares(lines, &weights, mode, pose);
    }
    best
}

pub(super) fn reported_error(lines: &[Line], pose: DQuat, manual: bool) -> f64 {
    let inverse = pose.inverse();
    let error = |line: &Line| line.residual(inverse).0.abs().to_degrees();
    if manual {
        return lines.iter().map(error).fold(0., f64::max);
    }
    [true, false]
        .into_iter()
        .map(|vertical| {
            let mut angles: Vec<_> = lines
                .iter()
                .filter(|l| l.vertical == vertical)
                .map(error)
                .collect();
            angles.sort_unstable_by(f64::total_cmp);
            angles.get(angles.len() * 9 / 10).copied().unwrap_or(0.)
        })
        .fold(0., f64::max)
}

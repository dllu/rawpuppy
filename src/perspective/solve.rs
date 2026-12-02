//! Vanishing direction consensus and constrained pinhole rectification.
use super::{Mode, Report, Segment, pose};
use crate::edits::{GeometryEdits, GuideAxis, PerspectiveGuide};
use anyhow::{Result, ensure};
use glam::{DMat3, DQuat, DVec3, EulerRot};

/// Fit verified source-image edges. Kept separate from raster extraction for
/// independent camera/line regression tests and reviewable diagnostics.
pub fn fit_segments(
    segments: Vec<Segment>,
    analysis_size: [usize; 2],
    geometry: &GeometryEdits,
    mode: Mode,
) -> Result<Report> {
    fit(segments, analysis_size, geometry, mode, None)
}

/// Explicitly labeled user evidence can establish a direction with two lines.
/// Automatic detection retains its stricter consensus and spatial-support gates.
pub fn fit_guides(
    guides: &[PerspectiveGuide],
    size: [usize; 2],
    geometry: &GeometryEdits,
    mode: Mode,
) -> Result<Report> {
    ensure!(size.iter().all(|v| *v > 0), "Invalid guide canvas");
    let aspect = size[1] as f64 / size[0] as f64;
    let point = |p: [f32; 2]| [p[0] as f64 - 0.5, (p[1] as f64 - 0.5) * aspect];
    let mut segments = vec![];
    let mut vertical = vec![];
    let mut horizontal = vec![];
    for guide in guides.iter().filter(|g| g.enabled) {
        match guide.axis {
            GuideAxis::Vertical => vertical.push(segments.len()),
            GuideAxis::Horizontal => horizontal.push(segments.len()),
        }
        segments.push(Segment {
            start: point(guide.start),
            end: point(guide.end),
            straightness: 0.15,
        });
    }
    fit(segments, size, geometry, mode, Some((vertical, horizontal)))
}

fn fit(
    segments: Vec<Segment>,
    analysis_size: [usize; 2],
    geometry: &GeometryEdits,
    mode: Mode,
    labels: Option<(Vec<usize>, Vec<usize>)>,
) -> Result<Report> {
    ensure!(
        analysis_size.iter().all(|v| *v > 0)
            && geometry.field_of_view.is_finite()
            && geometry.field_of_view > 0.
            && geometry.field_of_view < 175.,
        "Invalid perspective canvas or intrinsics"
    );
    ensure!(
        segments.iter().all(
            |s| s.start.iter().chain(s.end.iter()).all(|v| v.is_finite())
                && s.length() > 1e-8
                && s.straightness.is_finite()
                && s.straightness >= 0.
        ),
        "Invalid straight-line evidence"
    );
    let mut report = Report {
        analysis_size,
        mask_provider: "classical".into(),
        segments,
        vertical_inliers: vec![],
        horizontal_inliers: vec![],
        vertical_vanishing_point: None,
        horizontal_vanishing_point: None,
        residual_degrees: None,
        reason: "Not enough consistent, spatially separated straight architectural edges".into(),
        solution: None,
    };
    let manual = labels.is_some();
    if manual {
        report.mask_provider = "manual".into();
    }
    let f = 0.5 / (f64::from(geometry.field_of_view).to_radians() * 0.5).tan();
    let aspect = analysis_size[1] as f64 / analysis_size[0] as f64;
    let fixed_yaw = f64::from(geometry.yaw).to_radians();
    let fixed_pitch = f64::from(geometry.pitch).to_radians();
    let mut initial = match mode {
        Mode::Vertical => DQuat::from_rotation_y(fixed_yaw),
        Mode::Horizontal => DQuat::from_rotation_x(fixed_pitch),
        Mode::Both => DQuat::IDENTITY,
    };
    let mut lines = Vec::new();
    for vertical in [true, false] {
        if (vertical && mode == Mode::Horizontal) || (!vertical && mode == Mode::Vertical) {
            continue;
        }
        let axis = if vertical { "vertical" } else { "horizontal" };
        let evidence = if let Some((v, h)) = &labels {
            trusted(&report.segments, if vertical { v } else { h })
        } else {
            detected_family(
                &report.segments,
                analysis_size[0],
                f,
                vertical,
                mode,
                initial,
            )
        };
        let Some(family) = evidence else {
            report.reason = if manual {
                format!("Draw or enable at least two separated {axis} guides")
            } else {
                format!("No unambiguous, spatially separated {axis} direction")
            };
            return Ok(report);
        };
        let [u, v, w] = family.point;
        let mut ray = DVec3::new(u / f, v / f, w).normalize();
        if vertical {
            report.vertical_vanishing_point = Some(family.point);
            report.vertical_inliers = family.inliers.clone();
            if !manual && w.abs() > 1e-8 && (v / w).abs() < aspect * 0.6 {
                report.reason = "The apparent verticals converge inside the photograph; they may be receding structures".into();
                return Ok(report);
            }
            if ray.y < 0. {
                ray = -ray;
            }
            let yaw = if mode == Mode::Vertical {
                fixed_yaw
            } else {
                0.
            };
            let up = DQuat::from_rotation_y(-yaw) * ray;
            initial = DQuat::from_euler(
                EulerRot::YXZ,
                yaw,
                up.z.atan2(up.y),
                (-up.x).clamp(-1., 1.).asin(),
            );
        } else {
            report.horizontal_vanishing_point = Some(family.point);
            report.horizontal_inliers = family.inliers.clone();
            if ray.x < 0. {
                ray = -ray;
            }
            if mode == Mode::Horizontal {
                let roll = (ray.y / fixed_pitch.cos()).clamp(-1., 1.).asin();
                let yaw =
                    (-ray.z).atan2(ray.x) + (fixed_pitch.sin() * roll.sin()).atan2(roll.cos());
                initial = DQuat::from_euler(EulerRot::YXZ, yaw, fixed_pitch, roll);
            } else {
                let up = initial * DVec3::Y;
                let Some(forward) = ray.cross(up).try_normalize() else {
                    report.reason = "The guides describe only one direction".into();
                    return Ok(report);
                };
                initial = DQuat::from_mat3(&DMat3::from_cols(up.cross(forward), up, forward));
            }
        }
        for i in family.inliers {
            let s = &report.segments[i];
            let weight = if manual {
                s.weight()
            } else {
                detection_weight(s, family.point, analysis_size[0])
            };
            lines.push(pose::Line::new(s, f, vertical, weight));
        }
    }
    let rotation = pose::fit(&lines, mode, initial, manual);
    let (yaw, pitch, roll) = rotation.to_euler(EulerRot::YXZ);
    let (yaw, pitch, roll) = (yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees());
    let limit = if manual { 84. } else { 55. };
    if !rotation.is_finite()
        || (rotation * DVec3::Z).z <= 0.
        || mode != Mode::Horizontal && pitch.abs() > limit
        || mode != Mode::Vertical && yaw.abs() > limit
        || roll.abs() > if manual { 84. } else { 30. }
    {
        report.reason = "The estimated camera pose is too extreme for a reliable correction".into();
        return Ok(report);
    }
    let residual = pose::reported_error(&lines, rotation, manual);
    let statistic = if manual {
        "worst guide error"
    } else {
        "90th-percentile error"
    };
    report.residual_degrees = Some(residual);
    if !residual.is_finite() || residual > if manual { 2. } else { 1. } {
        report.reason = format!("Inconsistent directions · {statistic} {residual:.2}°");
        return Ok(report);
    }
    let mut solution = geometry.clone();
    if mode != Mode::Horizontal {
        solution.pitch = pitch as f32;
    }
    if mode != Mode::Vertical {
        solution.yaw = yaw as f32;
    }
    solution.rotation = roll as f32;
    let vp = |axis: DVec3| {
        let dir = rotation * axis;
        DVec3::new(f * dir.x, f * dir.y, dir.z)
            .normalize()
            .to_array()
    };
    report.vertical_vanishing_point = report.vertical_vanishing_point.map(|_| vp(DVec3::Y));
    report.horizontal_vanishing_point = report.horizontal_vanishing_point.map(|_| vp(DVec3::X));
    let counts = [
        (report.vertical_inliers.len(), "vertical"),
        (report.horizontal_inliers.len(), "horizontal"),
    ]
    .into_iter()
    .filter(|(n, _)| *n != 0)
    .map(|(n, axis)| format!("{n} {axis}"))
    .collect::<Vec<_>>()
    .join(", ");
    report.reason = format!("{counts} · {statistic} {residual:.2}°");
    report.solution = Some(solution);
    Ok(report)
}

struct Consensus {
    point: [f64; 3],
    inliers: Vec<usize>,
}

fn detected_family(
    segments: &[Segment],
    width: usize,
    f: f64,
    vertical: bool,
    mode: Mode,
    initial: DQuat,
) -> Option<Consensus> {
    // Classify candidates in the view with the locked angle applied, or
    // with the initial vertical correction when looking for the second axis.
    let inverse = initial.inverse();
    let candidates: Vec<_> = segments
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            let [a, b, c] = s.plane();
            let n = inverse * DVec3::new(f * a, f * b, c);
            let (major, minor) = if vertical { (n.x, n.y) } else { (n.y, n.x) };
            (major.abs() > minor.abs() * 1.3).then_some(i)
        })
        .collect();
    let find = |constraint| consensus(segments, &candidates, vertical, width, constraint);
    // The horizon can disambiguate competing façade families during
    // detection. Both line families can subsequently move the fitted horizon.
    if !vertical && mode == Mode::Both {
        let up = initial * DVec3::Y;
        find(Some([up.x / f, up.y / f, up.z])).or_else(|| find(None))
    } else {
        find(None)
    }
}

fn trusted(segments: &[Segment], indices: &[usize]) -> Option<Consensus> {
    if indices.len() < 2 {
        return None;
    }
    let mut matrix = [[0.; 3]; 3];
    for &i in indices {
        let p = segments[i].plane();
        for r in 0..3 {
            for c in 0..3 {
                matrix[r][c] += segments[i].weight() * p[r] * p[c];
            }
        }
    }
    // Coincident guides leave an entire null plane and cannot determine a VP.
    let independent = indices.iter().enumerate().any(|(a, &i)| {
        indices[a + 1..].iter().any(|&j| {
            let p = cross(segments[i].plane(), segments[j].plane());
            dot(p, p) > 1e-8
        })
    });
    if !independent {
        return None;
    }
    let point = smallest_eigenvector(matrix);
    point.iter().all(|v| v.is_finite()).then(|| Consensus {
        point,
        inliers: indices.to_vec(),
    })
}
fn error(s: &Segment, p: [f64; 3]) -> f64 {
    let plane = s.plane();
    let mid = s.midpoint();
    let distance = (p[0] - mid[0] * p[2]).hypot(p[1] - mid[1] * p[2]);
    if distance < 1e-9 {
        return f64::INFINITY;
    }
    (dot(plane, p).abs() / distance).min(1.).asin()
}
fn consensus(
    segments: &[Segment],
    candidates: &[usize],
    vertical: bool,
    width: usize,
    constraint: Option<[f64; 3]>,
) -> Option<Consensus> {
    if candidates.len() < 4 {
        return None;
    }
    let threshold = 0.7_f64.to_radians();
    let mut hypotheses = vec![];
    for (a, &i) in candidates.iter().enumerate() {
        let planes: Vec<_> = if let Some(horizon) = constraint {
            vec![horizon]
        } else {
            candidates[a + 1..]
                .iter()
                .map(|&j| segments[j].plane())
                .collect()
        };
        for plane in planes {
            let point = normalize(cross(segments[i].plane(), plane));
            if point.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let inliers: Vec<_> = candidates
                .iter()
                .copied()
                .filter(|&k| error(&segments[k], point) < threshold)
                .collect();
            let score = inliers.iter().map(|&k| segments[k].weight()).sum::<f64>();
            hypotheses.push((score, point, inliers));
        }
    }
    hypotheses.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    // A steep receding façade can contain more nominally vertical image lines
    // than the actual gravity direction. Select the near-upright family, and
    // let strongly supported non-gravity families account for their own votes.
    let gravity = |p: [f64; 3]| p[0].abs() <= p[1].abs() * 0.466307658;
    let (score, mut point, mut inliers) = hypotheses
        .iter()
        .find(|h| !vertical || gravity(h.1))?
        .clone();
    let mut excluded = vec![false; segments.len()];
    if vertical {
        for (support, alternative, other) in &hypotheses {
            if gravity(*alternative) || *support < score || other.len() < 4 {
                continue;
            }
            if other.iter().filter(|i| inliers.contains(i)).count() * 4 > inliers.len() {
                continue;
            }
            for &i in other {
                if !inliers.contains(&i) {
                    excluded[i] = true;
                }
            }
        }
    }
    let total = candidates
        .iter()
        .filter(|&&i| !excluded[i])
        .map(|&i| segments[i].weight())
        .sum::<f64>();
    if inliers.len() < 4 || score < total * 0.48 {
        return None;
    }
    for (_, alternative, other) in hypotheses.iter().skip(1).take_while(|h| h.0 > score * 0.88) {
        if vertical && !gravity(*alternative) {
            continue;
        }
        // Distinct, comparably supported directions indicate a competing
        // façade or accidental tree structure. Shared models are harmless.
        let overlap = other.iter().filter(|i| inliers.contains(i)).count();
        if overlap * 2 < inliers.len() && dot(point, *alternative).abs() < 0.9994 {
            return None;
        }
    }
    for _ in 0..12 {
        let mut matrix = [[0.; 3]; 3];
        for &i in &inliers {
            let s = &segments[i];
            let p = s.plane();
            let m = s.midpoint();
            let d = (point[0] - m[0] * point[2]).hypot(point[1] - m[1] * point[2]);
            let weight = detection_weight(s, point, width) / d.max(0.1).powi(2);
            for r in 0..3 {
                for c in 0..3 {
                    matrix[r][c] += weight * p[r] * p[c];
                }
            }
        }
        point = if let Some(constraint) = constraint {
            let normal = normalize(constraint);
            let u = normalize(cross(normal, [0., 0., 1.]));
            let v = cross(normal, u);
            let apply = |p: [f64; 3]| std::array::from_fn(|i| dot(matrix[i], p));
            let a = dot(u, apply(u));
            let b = dot(u, apply(v));
            let c = dot(v, apply(v));
            let angle = 0.5 * (2. * b).atan2(a - c);
            normalize(std::array::from_fn(|i| {
                -angle.sin() * u[i] + angle.cos() * v[i]
            }))
        } else {
            smallest_eigenvector(matrix)
        };
        inliers = candidates
            .iter()
            .copied()
            .filter(|&i| error(&segments[i], point) < threshold)
            .collect();
    }
    if inliers.len() < 4 {
        return None;
    }
    let positions: Vec<_> = inliers
        .iter()
        .map(|&i| segments[i].midpoint()[usize::from(!vertical)])
        .collect();
    let spread = positions.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - positions.iter().copied().fold(f64::INFINITY, f64::min);
    if spread < 0.08 {
        return None;
    }
    Some(Consensus { point, inliers })
}

fn smallest_eigenvector(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    let mut v = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    for _ in 0..32 {
        let (p, q) = [(0, 1), (0, 2), (1, 2)]
            .into_iter()
            .max_by(|&(p, q), &(r, s)| a[p][q].abs().total_cmp(&a[r][s].abs()))
            .unwrap();
        if a[p][q].abs() < 1e-14 {
            break;
        }
        let theta = 0.5 * (2. * a[p][q]).atan2(a[q][q] - a[p][p]);
        let (s, c) = theta.sin_cos();
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = c * c * app - 2. * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2. * s * c * apq + c * c * aqq;
        a[p][q] = 0.;
        a[q][p] = 0.;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let i = (0..3).min_by(|&i, &j| a[i][i].total_cmp(&a[j][j])).unwrap();
    normalize([v[0][i], v[1][i], v[2][i]])
}
fn normalize(p: [f64; 3]) -> [f64; 3] {
    let n = dot(p, p).sqrt();
    p.map(|x| x / n)
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Inverse angular variance with a Cauchy discount for noisy detected edges.
fn detection_weight(s: &Segment, point: [f64; 3], width: usize) -> f64 {
    let pixels = s.length() * width as f64;
    let variance =
        12. * s.straightness.max(0.15).powi(2) / pixels.powi(3) + 0.08_f64.to_radians().powi(2);
    let robust_scale = (2.5 * variance.sqrt()).max(0.15_f64.to_radians());
    1. / (variance * (1. + (error(s, point) / robust_scale).powi(2)))
}

//! Undenoised Bayer luminance. The low-pass ratio correction follows the published
//! RCD principle (Luis Sanz Rodríguez). Only a scalar residual survives each tile.
use crate::{
    color,
    input::{SensorImage, pixel_count},
};
use anyhow::{Result, ensure};
use rayon::prelude::*;

// A chroma neighbor needs its green estimate, whose two-step guide needs a 3×3 window.
const HALO: usize = 4;
const TILE_WIDTH: usize = 256;
const TILE_HEIGHT: usize = 32;
const EPS: f32 = 1e-6;

// Inverse-gradient interpolation. Both costs include a positive floor.
fn along_edge(a: f32, b: f32, cost_a: f32, cost_b: f32) -> f32 {
    a + (b - a) * (cost_a / (cost_a + cost_b))
}

fn green_axis(raw: &[f32], guide: &[f32], i: usize, step: usize) -> (f32, f32) {
    let center = guide[i].max(0.);
    let estimate = |near: usize, far: usize, outer: usize| {
        let other = guide[far].max(0.);
        let ratio = (center - other) / (center + other + EPS);
        let green = raw[near] * (1. + ratio);
        // Compare like-colored photosites. A saturated color on a flat field
        // must not by itself suggest an edge in either direction.
        let cost = EPS + (raw[i] - raw[far]).abs() + (raw[near] - raw[outer]).abs();
        (green, cost)
    };
    let (a, ca) = estimate(i - step, i - 2 * step, i - 3 * step);
    let (b, cb) = estimate(i + step, i + 2 * step, i + 3 * step);
    let gradient = ca + cb + (raw[i - step] - raw[i + step]).abs();
    (along_edge(a, b, ca, cb), gradient)
}

// Transport a pair of measured color-minus-green differences to the center.
fn color_difference(raw: &[f32], green: &[f32], i: usize, step: usize) -> (f32, f32) {
    let a = i - step;
    let b = i + step;
    let ca = EPS + (green[i] - green[a]).abs();
    let cb = EPS + (green[i] - green[b]).abs();
    (
        along_edge(raw[a] - green[a], raw[b] - green[b], ca, cb),
        ca + cb + (raw[a] - raw[b]).abs(),
    )
}

struct BayerLuma<'a> {
    source: &'a SensorImage,
    phase: [[usize; 2]; 2],
    hot: bool,
    // CIE Y coefficients for white-balanced camera samples.
    weights: [f32; 3],
}

impl BayerLuma<'_> {
    fn tile(&self, left: usize, top: usize, width: usize, height: usize, output: &mut [f32]) {
        let source = self.source;
        let pitch = width + 2 * HALO;
        let rows = height + 2 * HALO;
        let mut raw = vec![0.; pitch * rows];
        let active_position = |position: usize, axis: usize| {
            let origin = source.origin[axis];
            origin
                + SensorImage::reflect(
                    position as isize - HALO as isize - origin as isize,
                    source.active[axis],
                )
        };
        let xs: Vec<_> = (left..left + pitch)
            .map(|x| active_position(x, 0))
            .collect();
        for (y, row) in raw.chunks_exact_mut(pitch).enumerate() {
            let sy = active_position(top + y, 1);
            for (pixel, &sx) in row.iter_mut().zip(&xs) {
                let c = self.phase[sy & 1][sx & 1];
                let value = if self.hot {
                    source.corrected_bayer(sx, sy)
                } else {
                    source.data[sy * source.metadata.sensor_width + sx]
                };
                *pixel = value * source.metadata.as_shot[c];
            }
        }

        // The separable [1,2,1] filter integrates the same CFA proportions at
        // every phase. It guides ratios only. Measured greens retain their grain.
        let mut guide = vec![0.; raw.len()];
        for y in 1..rows - 1 {
            for x in 1..pitch - 1 {
                let i = y * pitch + x;
                let horizontal = |j: usize| raw[j - 1] + 2. * raw[j] + raw[j + 1];
                guide[i] =
                    (horizontal(i - pitch) + 2. * horizontal(i) + horizontal(i + pitch)) / 16.;
            }
        }
        let mut green = vec![0.; raw.len()];
        for y in HALO - 1..rows - (HALO - 1) {
            for x in HALO - 1..pitch - (HALO - 1) {
                let i = y * pitch + x;
                green[i] = if self.phase[(top + y) & 1][(left + x) & 1] == 1 {
                    raw[i]
                } else {
                    let (h, ch) = green_axis(&raw, &guide, i, 1);
                    let (v, cv) = green_axis(&raw, &guide, i, pitch);
                    along_edge(h, v, ch * ch, cv * cv)
                };
            }
        }

        let stride = source.metadata.sensor_width;
        for y in 0..height {
            let row = &mut output[y * stride..y * stride + width];
            for (x, value) in row.iter_mut().enumerate() {
                let i = (y + HALO) * pitch + x + HALO;
                let colors = self.phase[(top + y) & 1];
                let parity = (left + x) & 1;
                let c = colors[parity];
                // Y = sum(w) G + wR (R-G) + wB (B-G). At each location one
                // channel is measured. Interpolate only the missing differences.
                let difference = if c == 1 {
                    let horizontal = colors[1 - parity];
                    self.weights[horizontal] * color_difference(&raw, &green, i, 1).0
                        + self.weights[2 - horizontal] * color_difference(&raw, &green, i, pitch).0
                } else {
                    let (p, cp) = color_difference(&raw, &green, i, pitch - 1);
                    let (q, cq) = color_difference(&raw, &green, i, pitch + 1);
                    self.weights[c] * (raw[i] - green[i])
                        + self.weights[2 - c] * along_edge(p, q, cp, cq)
                };
                *value = green[i] + difference;
            }
        }
    }
}

/// Append one plane to the resident reconstruction. The AI disk cache stays reusable.
pub(crate) fn prepare(source: &SensorImage, prepared: &mut SensorImage, hot: bool) -> Result<()> {
    let [width, height] = [source.metadata.sensor_width, source.metadata.sensor_height];
    let count = pixel_count(width, height, 1)?;
    let cfa = source.cfa.as_ref().expect("validated Bayer reconstruction");
    let shot = &source.metadata.as_shot;
    let camera_scene = crate::edits::SceneEdits {
        illuminant: crate::calibration::Illuminant::Camera,
        ..Default::default()
    };
    let mut weights =
        if let Ok(matrix) = crate::calibration::matrix(&source.metadata, &camera_scene) {
            let y = color::multiply(color::SRGB_TO_XYZ, matrix)[1];
            std::array::from_fn(|c| y[c] / shot[c])
        } else {
            color::multiply(color::SRGB_TO_XYZ, source.metadata.camera_to_working)[1]
        };
    // Express the residual in units of as-shot neutral so exposure and
    // calibration can scale it later without introducing a color cast.
    let white: f32 = weights.iter().sum();
    ensure!(
        white.is_finite() && white > 1e-6,
        "Invalid camera luminance transform"
    );
    weights = weights.map(|w| w / white);
    let camera_weights: [f32; 3] = std::array::from_fn(|c| weights[c] * shot[c]);
    let bayer = BayerLuma {
        source,
        hot,
        weights,
        phase: std::array::from_fn(|y| std::array::from_fn(|x| cfa.color_at(y, x))),
    };
    let offset = prepared.data.len();
    prepared.data.try_reserve_exact(count)?;
    prepared.data.resize(offset + count, 0.);
    let (rgb, residual) = prepared.data.split_at_mut(offset);
    let rgb = rgb[..3 * count].as_chunks::<3>().0;
    let band = width * TILE_HEIGHT.min(height);
    residual
        .par_chunks_mut(band)
        .enumerate()
        .for_each(|(n, strip)| {
            let top = n * TILE_HEIGHT;
            let rows = strip.len() / width;
            for left in (0..width).step_by(TILE_WIDTH) {
                bayer.tile(
                    left,
                    top,
                    TILE_WIDTH.min(width - left),
                    rows,
                    &mut strip[left..],
                );
            }
            for (y, pixel) in strip.iter_mut().zip(&rgb[top * width..]) {
                *y -= camera_weights[0] * pixel[0]
                    + camera_weights[1] * pixel[1]
                    + camera_weights[2] * pixel[2];
            }
        });
    prepared.luma_offset = Some(offset);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        edits::{Edits, ToneMapper},
        pipeline::Pipeline,
    };

    #[test]
    fn signed_bayer_detail_survives_across_tiles_and_only_changes_luminance() {
        let (w, h) = (269, 43);
        let shot = [2., 1., 1.5];
        let ai = [0.24, 0.35, 0.1];
        for pattern in ["RGGB", "BGGR", "GRBG", "GBRG"] {
            let mut rgb = SensorImage::from_rgb(w, h, ai.repeat(w * h)).unwrap();
            rgb.origin = [3, 1];
            rgb.active = [263, 39];
            rgb.metadata.as_shot = shot;
            rgb.metadata.camera_to_xyz = None;
            rgb.metadata.camera_to_working =
                [[0.85, 0.2, -0.05], [0.05, 0.9, 0.05], [0.1, 0., 0.9]];
            let mut raw = rgb.clone();
            let cfa = rawler::CFA::new(pattern);
            let scene = |x: usize| {
                let level = match x % 5 {
                    0 => -0.15,
                    1 | 2 => 2.,
                    _ => 0.12,
                };
                [level + 0.06, level, level + 0.03]
            };
            raw.data = (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    if !(3..266).contains(&x) || !(1..40).contains(&y) {
                        return 50.;
                    }
                    let c = cfa.color_at(y, x);
                    scene(x)[c] / shot[c]
                })
                .collect();
            raw.cfa = Some(cfa);
            raw.cpp = 1;
            prepare(&raw, &mut rgb, false).unwrap();

            let mut edits = Edits::default();
            edits.tone.mapper = ToneMapper::Linear;
            let working = |balanced| color::apply(rgb.metadata.camera_to_working, balanced);
            let ai = working(std::array::from_fn(|c| ai[c] * shot[c]));
            for percent in [0., 25., 100.] {
                edits.raw.original_luma_percent = percent;
                let pipeline = Pipeline::compile(&rgb, &edits).unwrap();
                for y in [0, 31, 32, 38] {
                    for x in 0..263 {
                        let uv = [(x as f32 + 0.5) / 263., (y as f32 + 0.5) / 39.];
                        let actual = pipeline.sample(uv);
                        let delta = (color::luminance(working(scene(x + 3)))
                            - color::luminance(ai))
                            * percent
                            / 100.;
                        for c in 0..3 {
                            assert!(
                                (actual[c] - (ai[c] + delta)).abs() < 8e-5,
                                "{pattern} at {x},{y}, {percent}%: {actual:?}, expected {}",
                                ai[c] + delta
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hot_pixel_option_removes_the_defect_from_the_luma_plane() {
        let mut clean = SensorImage::from_rgb(17, 19, vec![0.12; 17 * 19 * 3]).unwrap();
        let mut raw = clean.clone();
        raw.data = vec![0.12; 17 * 19];
        raw.cfa = Some(rawler::CFA::new("GRBG"));
        raw.cpp = 1;
        let i = 8 * 17 + 8;
        raw.data[i] = 1.;
        raw.data[i - 2] = 0.21;
        raw.data[i + 2] = 0.21;
        let mut unfiltered = clean.clone();
        prepare(&raw, &mut clean, true).unwrap();
        prepare(&raw, &mut unfiltered, false).unwrap();
        let offset = clean.luma_offset.unwrap();
        assert!(clean.data[offset..].iter().all(|v| v.abs() < 1e-6));
        assert!(unfiltered.data[offset + i] > 0.3);
        assert_eq!(raw.data[i], 1.);
    }
}

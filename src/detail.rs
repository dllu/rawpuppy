//! Final-output lightness filters. The tile border includes the support of both
//! stages, and the multiresolution grids are registered to the output image.
mod bilateral;
mod laplacian;
mod legacy;

use crate::{
    color,
    edits::{DetailEdits, LocalContrastMode},
    input::pixel_count,
    pipeline::Rendered,
};
use anyhow::{Result, ensure};
use rayon::prelude::*;

pub(crate) struct Plan {
    edits: DetailEdits,
    kernel: Vec<f64>,
    alignment: usize,
    apron: usize,
    native: Option<[usize; 2]>,
    legacy_steps: Option<Vec<usize>>,
}

impl Plan {
    pub fn new(
        edits: &DetailEdits,
        region: [f32; 4],
        size: [usize; 2],
        source: [usize; 2],
    ) -> Result<Self> {
        ensure!(
            size.iter().chain(&source).all(|v| *v > 0)
                && region.iter().all(|v| v.is_finite())
                && region[2] > 0.
                && region[3] > 0.,
            "Invalid detail viewport"
        );
        let whole = [size[0] as f32 / region[2], size[1] as f32 / region[3]];
        let density = (whole[0] / source[0] as f32).min(whole[1] / source[1] as f32);
        ensure!(
            whole.iter().all(|v| v.is_finite()) && density < isize::MAX as f32,
            "Detail viewport overflow"
        );
        let mut plan = Self {
            edits: edits.clone(),
            kernel: vec![],
            alignment: 1,
            apron: 0,
            native: None,
            legacy_steps: None,
        };
        let Some(radius) = edits.filter_radius() else {
            let mut steps = Vec::new();
            if edits.local_contrast > 0. {
                let radius = (whole[0].min(whole[1]) * 0.002).max(1.);
                steps.extend([1., 2., 4.].map(|s| (radius * s).round() as usize));
            }
            plan.apron = steps
                .iter()
                .try_fold(1usize, |sum, step| sum.checked_add(*step))
                .ok_or_else(|| anyhow::anyhow!("Detail apron overflow"))?;
            ensure!(plan.apron < isize::MAX as usize, "Detail apron overflow");
            plan.legacy_steps = Some(steps);
            plan.edits.sharpen *= density.min(1.).powi(2);
            return Ok(plan);
        };
        // At magnifications above 1:1, interpolate the filtered photographic pixels.
        // Filtering a magnified preview would sharpen the interpolation itself.
        plan.native = (density > 1.001).then_some(source);
        let density = density.min(1.);
        let sigma = radius * density;
        if edits.sharpen > 0. && sigma > 0. {
            let extent = (2.5 * sigma).ceil() as i32;
            plan.kernel = (-extent..=extent)
                .map(|x| (-0.5 * (f64::from(x) / f64::from(sigma)).powi(2)).exp())
                .collect();
            plan.apron = extent as usize;
        }
        if edits.local_enabled() {
            match edits.local.mode {
                LocalContrastMode::LocalLaplacian => {
                    let scale = (source[0].min(source[1]) as f32 / 8.).clamp(4., 128.) * density;
                    plan.alignment = 1 << (scale.max(1.).log2().round() as u32);
                    // Reduction and expansion each reach one grid step per level.
                    plan.apron += 2 * (plan.alignment - 1);
                }
                LocalContrastMode::BilateralGrid => {
                    plan.alignment = (edits.local.coarseness * density).round().max(1.) as usize;
                    // Splat and slice each touch two cells, with a two-cell blur between.
                    plan.apron += 4 * plan.alignment;
                }
            }
        }
        Ok(plan)
    }

    fn apply(&self, image: &mut Rendered) -> Result<()> {
        if let Some(steps) = &self.legacy_steps {
            return legacy::apply(image, steps, self.edits.sharpen, self.edits.local_contrast);
        }
        let original: Vec<_> = image
            .pixels
            .par_iter()
            .map(|p| {
                if p[3] < 0.999 {
                    f32::NAN
                } else {
                    lightness(color::luminance([p[0], p[1], p[2]]))
                }
            })
            .collect();
        let mut adjusted = original.clone();
        if self.edits.local_enabled() {
            match self.edits.local.mode {
                LocalContrastMode::LocalLaplacian => {
                    laplacian::apply(&mut adjusted, image.width, self.alignment, &self.edits)
                }
                LocalContrastMode::BilateralGrid => {
                    bilateral::apply(&mut adjusted, image.width, self.alignment, &self.edits)
                }
            }
        }
        if !self.kernel.is_empty() {
            unsharp(
                &mut adjusted,
                image.width,
                &self.kernel,
                self.edits.sharpen,
                self.edits.sharpen_threshold,
            );
        }
        image
            .pixels
            .par_iter_mut()
            .zip(original)
            .zip(adjusted)
            .for_each(|((pixel, old), new)| {
                if !old.is_finite() || old == new {
                    return;
                }
                let y = color::luminance([pixel[0], pixel[1], pixel[2]]);
                let target = luminance_from_lightness(new);
                if y > 1e-10 {
                    let gain = target / y;
                    for c in &mut pixel[..3] {
                        *c *= gain;
                    }
                } else {
                    for c in &mut pixel[..3] {
                        *c += target - y;
                    }
                }
            });
        Ok(())
    }
}

fn lightness(y: f32) -> f32 {
    if y > 216. / 24389. {
        116. * y.cbrt() - 16.
    } else {
        (24389. / 27.) * y
    }
}

fn luminance_from_lightness(l: f32) -> f32 {
    if l > 8. {
        ((l + 16.) / 116.).powi(3)
    } else {
        l * (27. / 24389.)
    }
}

fn soft_threshold(value: f32, threshold: f32) -> f32 {
    value.signum() * (value.abs() - threshold).max(0.)
}

fn unsharp(values: &mut [f32], width: usize, kernel: &[f64], amount: f32, threshold: f32) {
    let height = values.len() / width;
    let radius = kernel.len() / 2;
    // Carry both the numerator and the valid weight through the Gaussian so
    // transparent pixels contribute to neither axis. Opaque black is valid.
    let rows: Vec<[f64; 2]> = (0..values.len())
        .into_par_iter()
        .map(|i| {
            let x = i % width;
            let row = &values[i - x..i - x + width];
            let mut sum = [0.; 2];
            for (k, &weight) in kernel.iter().enumerate() {
                let l = row[(x + k).saturating_sub(radius).min(width - 1)];
                if l.is_finite() {
                    sum[0] += weight * f64::from(l);
                    sum[1] += weight;
                }
            }
            sum
        })
        .collect();
    values
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, l) in row.iter_mut().enumerate() {
                if !l.is_finite() {
                    continue;
                }
                let mut sum = [0.; 2];
                for (k, &weight) in kernel.iter().enumerate() {
                    let t = rows[(y + k).saturating_sub(radius).min(height - 1) * width + x];
                    sum[0] += weight * t[0];
                    sum[1] += weight * t[1];
                }
                *l += amount * soft_threshold(*l - (sum[0] / sum[1]) as f32, threshold);
            }
        });
}

pub(crate) fn render(
    plan: &Plan,
    region: [f32; 4],
    width: usize,
    height: usize,
    mut sample: impl FnMut([f32; 4], usize, usize) -> Result<Rendered>,
) -> Result<Rendered> {
    let Some(source) = plan.native else {
        return render_tiles(plan, region, width, height, sample);
    };
    let size = [width, height];
    let mut native_region = [0.; 4];
    let mut native_size = [0; 2];
    let mut offset = [0.; 2];
    let mut step = [0.; 2];
    for axis in 0..2 {
        let full = source[axis] as f64;
        step[axis] = f64::from(region[axis + 2]) * full / size[axis] as f64;
        let first = f64::from(region[axis]) * full + 0.5 * step[axis] - 0.5;
        offset[axis] = first - first.floor() + 0.5;
        native_size[axis] =
            ((offset[axis] - 0.5) + (size[axis] - 1) as f64 * step[axis]).floor() as usize + 2;
        native_region[axis] = (first.floor() / full) as f32;
        native_region[axis + 2] = (native_size[axis] as f64 / full) as f32;
    }
    let native = render_tiles(
        plan,
        native_region,
        native_size[0],
        native_size[1],
        &mut sample,
    )?;
    let pixels = (0..pixel_count(width, height, 1)?)
        .into_par_iter()
        .map(|i| {
            let uv = [i % width, i / width].map(|v| v as f64);
            native.sample_bilinear(
                ((offset[0] + uv[0] * step[0]) / native.width as f64) as f32,
                ((offset[1] + uv[1] * step[1]) / native.height as f64) as f32,
            )
        })
        .collect();
    Ok(Rendered {
        width,
        height,
        pixels,
    })
}

/// Render overlapping bounded tiles, discard their aprons, and copy only the
/// requested interior. Coordinates use the caller's original pixel lattice.
fn render_tiles(
    plan: &Plan,
    region: [f32; 4],
    width: usize,
    height: usize,
    mut sample: impl FnMut([f32; 4], usize, usize) -> Result<Rendered>,
) -> Result<Rendered> {
    ensure!(
        width > 0
            && height > 0
            && region.iter().all(|v| v.is_finite())
            && region[2] > 0.
            && region[3] > 0.,
        "Invalid detail viewport"
    );
    let count = pixel_count(width, height, 1)?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(count)?;
    pixels.resize(count, [0.; 4]);
    // Amortize the overlapping borders when a broad filter is active.
    let interior = plan.apron.min(256) * 4;
    let tile_width = 512.max(interior);
    let tile_height = 256.max(interior);
    for y in (0..height).step_by(tile_height) {
        for x in (0..width).step_by(tile_width) {
            let tw = (width - x).min(tile_width);
            let th = (height - y).min(tile_height);
            let pad = plan.apron;
            let aligned_pad = |axis: usize, start: usize, length: usize| {
                let origin =
                    (f64::from(region[axis]) * length as f64 / f64::from(region[axis + 2])).round();
                let phase = (origin + start as f64 - pad as f64).rem_euclid(plan.alignment as f64);
                pad.checked_add(phase as usize)
                    .ok_or_else(|| anyhow::anyhow!("Detail apron overflow"))
            };
            let left = aligned_pad(0, x, width)?;
            let top = aligned_pad(1, y, height)?;
            let w = tw
                .checked_add(left)
                .and_then(|v| v.checked_add(pad))
                .ok_or_else(|| anyhow::anyhow!("Detail width overflow"))?;
            let h = th
                .checked_add(top)
                .and_then(|v| v.checked_add(pad))
                .ok_or_else(|| anyhow::anyhow!("Detail height overflow"))?;
            let tile_region = [
                region[0] + (x as f64 - left as f64) as f32 * region[2] / width as f32,
                region[1] + (y as f64 - top as f64) as f32 * region[3] / height as f32,
                w as f32 * region[2] / width as f32,
                h as f32 * region[3] / height as f32,
            ];
            let mut tile = sample(tile_region, w, h)?;
            plan.apply(&mut tile)?;
            for row in 0..th {
                pixels[(y + row) * width + x..(y + row) * width + x + tw].copy_from_slice(
                    &tile.pixels[(row + top) * w + left..(row + top) * w + left + tw],
                );
            }
        }
    }
    Ok(Rendered {
        width,
        height,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(region: [f32; 4], w: usize, h: usize) -> Result<Rendered> {
        let mut pixels = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let u = region[0] + (x as f32 + 0.5) * region[2] / w as f32;
                let v = region[1] + (y as f32 + 0.5) * region[3] / h as f32;
                let l = 0.1
                    + 0.03 * (u * 74.).sin()
                    + 0.04 * (v * 92.).sin()
                    + if u > 0.47 { 0.2 } else { 0. };
                pixels.push([l, l * 0.5, l * 0.25, if u < 0.02 { 0. } else { 1. }]);
            }
        }
        Ok(Rendered {
            width: w,
            height: h,
            pixels,
        })
    }
    #[test]
    fn neighbouring_export_strips_and_viewports_have_no_detail_seams() {
        // Dyadic coordinates give every render exactly the same input samples.
        // The viewport starts off both grids and crosses an internal tile boundary.
        for mode in [
            LocalContrastMode::LocalLaplacian,
            LocalContrastMode::BilateralGrid,
        ] {
            let mut detail = DetailEdits {
                sharpen: 2.,
                local_contrast: 1.,
                sharpen_radius: Some(3.),
                ..Default::default()
            };
            detail.local.mode = mode;
            detail.local.coarseness = 13.;
            let full_region = [0., 0., 1., 1.];
            let plan = Plan::new(&detail, full_region, [1024, 512], [1024, 512]).unwrap();
            let full = render(&plan, full_region, 1024, 512, sample).unwrap();
            let sub = [253. / 1024., 127. / 512., 384. / 1024., 192. / 512.];
            let plan = Plan::new(&detail, sub, [384, 192], [1024, 512]).unwrap();
            let strip = render(&plan, sub, 384, 192, sample).unwrap();
            for y in 0..192 {
                for x in 0..384 {
                    let a = full.pixels[(y + 127) * 1024 + x + 253];
                    let b = strip.pixels[y * 384 + x];
                    for c in 0..4 {
                        assert!(
                            (a[c] - b[c]).abs() < 2e-6,
                            "{mode:?} ({x},{y}): {a:?} vs {b:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn radius_resolves_different_frequencies_and_local_contrast_boosts_broad_texture() {
        let response = |period: f32, detail: DetailEdits| {
            // Evaluate at the crest of a gentle sinusoid, where a clamp to the
            // immediate pixel range would prevent any local contrast increase.
            let mut image = Rendered {
                width: 128,
                height: 32,
                pixels: (0..128 * 32)
                    .map(|i| {
                        let phase = ((i % 128) as f32 - 64.) * std::f32::consts::TAU / period;
                        let v = 0.3 * (0.3 * phase.cos()).exp2();
                        [v, v, v, 1.]
                    })
                    .collect(),
            };
            let center = 16 * 128 + 64;
            let before = image.pixels[center][0];
            Plan::new(&detail, [0., 0., 0.03125, 0.03125], [128, 32], [4096, 1024])
                .unwrap()
                .apply(&mut image)
                .unwrap();
            (image.pixels[center][0] / before).log2()
        };
        let sharpen = |radius| DetailEdits {
            sharpen: 2.,
            sharpen_radius: Some(radius),
            local_contrast: 0.,
            ..Default::default()
        };
        assert!(response(12., sharpen(2.)) > response(12., sharpen(0.5)) + 0.01);
        let local = DetailEdits {
            local_contrast: 1.5,
            ..Default::default()
        };
        assert!(response(32., local) > 0.06);
    }

    #[test]
    fn gaussian_step_response_grows_with_amount_and_respects_threshold_and_transparency() {
        let radius = 3.05;
        // A one-dimensional step has an analytic unsharp response. At the
        // boundary the blur includes exactly half of the off-center weights.
        let tail: f64 = (1..=8)
            .map(|x| (-0.5 * (f64::from(x) / radius).powi(2)).exp())
            .sum();
        let edge = 50. * tail / (1. + 2. * tail);
        for (amount, threshold) in [(1., 0.), (4., 0.5), (4., 30.)] {
            let mut image = Rendered {
                width: 65,
                height: 33,
                pixels: (0..65 * 33)
                    .map(|i| {
                        let l = if i % 65 < 3 {
                            150.
                        } else if i % 65 < 32 {
                            65.
                        } else {
                            115.
                        };
                        let v = luminance_from_lightness(l);
                        [v, v, v, if i % 65 < 3 { 0. } else { 1. }]
                    })
                    .collect(),
            };
            let before = image.pixels.clone();
            let edits = DetailEdits {
                sharpen: amount,
                sharpen_threshold: threshold,
                sharpen_radius: Some(radius as f32),
                ..Default::default()
            };
            Plan::new(&edits, [0., 0., 1., 1.], [65, 33], [65, 33])
                .unwrap()
                .apply(&mut image)
                .unwrap();
            let response = amount * (edge as f32 - threshold).max(0.);
            for (x, expected) in [
                (3, 65.),
                (31, 65. - response),
                (32, 115. + response),
                (54, 115.),
            ] {
                let actual = lightness(image.pixels[16 * 65 + x][0]);
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "{x}: {actual} vs {expected}"
                );
            }
            for (p, old) in image.pixels.iter().zip(before) {
                assert_eq!(p[3], old[3]);
                if old[3] == 0. {
                    assert_eq!(*p, old);
                }
            }
        }
    }

    #[test]
    fn local_controls_select_tones_and_spatial_scales() {
        let width = 128;
        let original: Vec<_> = (0..width * 32)
            .map(|i| match i % width {
                35..=45 => 20.,
                80..=90 => 80.,
                _ => 50.,
            })
            .collect();
        let responses = |edits: &DetailEdits| {
            let mut values = original.clone();
            match edits.local.mode {
                LocalContrastMode::LocalLaplacian => {
                    laplacian::apply(&mut values, width, 32, edits)
                }
                LocalContrastMode::BilateralGrid => {
                    bilateral::apply(&mut values, width, edits.local.coarseness as usize, edits)
                }
            }
            [40, 85].map(|x| values[16 * width + x] - original[16 * width + x])
        };
        let mut e = DetailEdits::default();
        e.local.midtone_range = 0.1;
        e.local.shadows = 0.;
        assert!(e.enabled());
        let lift = responses(&e);
        assert!(lift[0] > 5. && lift[0] > lift[1].abs(), "{lift:?}");
        e.local.shadows = 1.;
        e.local.highlights = 0.;
        let compress = responses(&e);
        assert!(
            compress[1] < -5. && compress[1].abs() > compress[0].abs(),
            "{compress:?}"
        );
        e.local.highlights = 1.;
        e.local_contrast = 1.;
        let narrow = responses(&e);
        e.local.midtone_range = 1.;
        let wide = responses(&e);
        assert!(wide[0] < narrow[0] - 5. && wide[1] > narrow[1] + 5.);
        for mode in [
            LocalContrastMode::LocalLaplacian,
            LocalContrastMode::BilateralGrid,
        ] {
            e.local.mode = mode;
            e.local_contrast = -1.;
            assert!(e.enabled());
            let smooth = responses(&e);
            e.local_contrast = 1.;
            let boost = responses(&e);
            assert!(smooth[0] > 1. && smooth[1] < -1. && boost[0] < -1. && boost[1] > 1.);
        }
        e.local.contrast = 1.;
        let protected = responses(&e);
        e.local.contrast = 100.;
        let broad = responses(&e);
        e.local.coarseness = 3.;
        let fine = responses(&e);
        assert!(broad[1] > protected[1] + 5. && broad[1] > fine[1] + 5.);
        e.local_contrast = 0.;
        e.local.highlights = 0.;
        assert!(!e.enabled());
    }

    #[test]
    fn magnification_interpolates_the_filtered_native_image() {
        let detail = DetailEdits {
            sharpen: 4.,
            sharpen_radius: Some(3.05),
            ..Default::default()
        };
        let region = [0., 0., 1., 1.];
        let plan = Plan::new(&detail, region, [128, 64], [128, 64]).unwrap();
        let full = render(&plan, region, 128, 64, sample).unwrap();
        let crop = [0.25, 0.25, 0.25, 0.25];
        let zoom = Plan::new(&detail, crop, [192, 96], [128, 64]).unwrap();
        let actual = render(&zoom, crop, 192, 96, sample).unwrap();
        for (i, pixel) in actual.pixels.iter().enumerate() {
            let u = (0.25 + ((i % 192) as f64 + 0.5) / 768.) as f32;
            let v = (0.25 + ((i / 192) as f64 + 0.5) / 384.) as f32;
            let expected = full.sample_bilinear(u, v);
            assert!(
                (pixel[0] - expected[0]).abs() < 3e-6,
                "{i}: {pixel:?} vs {expected:?}"
            );
        }
    }

    #[test]
    fn detail_boosts_texture_preserves_rgb_ratios_and_suppresses_tiny_noise() {
        let mut image = sample([0., 0., 1., 1.], 128, 64).unwrap();
        let before = image.pixels.clone();
        let plan = Plan::new(
            &DetailEdits {
                sharpen: 0.2,
                local_contrast: 0.5,
                ..Default::default()
            },
            [0., 0., 1., 1.],
            [128, 64],
            [128, 64],
        )
        .unwrap();
        plan.apply(&mut image).unwrap();
        assert!(
            image
                .pixels
                .iter()
                .zip(&before)
                .any(|(a, b)| (a[0] - b[0]).abs() > 0.001)
        );
        for p in &image.pixels {
            assert!((p[0] - p[1] * 2.).abs() < 1e-6 && (p[0] - p[2] * 4.).abs() < 1e-6);
        }
        let mut flat = Rendered {
            width: 31,
            height: 31,
            pixels: (0..31 * 31)
                .map(|i| [0.2 + if i % 2 == 0 { 0.0001 } else { -0.0001 }; 4])
                .collect(),
        };
        for p in &mut flat.pixels {
            p[3] = 1.;
        }
        let original = flat.pixels.clone();
        Plan::new(
            &DetailEdits {
                sharpen: 0.2,
                local_contrast: 0.,
                ..Default::default()
            },
            [0., 0., 1., 1.],
            [31, 31],
            [31, 31],
        )
        .unwrap()
        .apply(&mut flat)
        .unwrap();
        assert_eq!(flat.pixels, original);
    }
}

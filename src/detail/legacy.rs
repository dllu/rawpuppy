//! Original fixed-radius response for sidecars predating adjustable sharpening.
use super::*;

pub(super) fn apply(
    image: &mut Rendered,
    steps: &[usize],
    sharp: f32,
    contrast: f32,
) -> Result<()> {
    let w = image.width;
    let count = pixel_count(w, image.height, 1)?;
    let mut original = Vec::new();
    original.try_reserve_exact(count)?;
    original.extend(image.pixels.iter().map(|p| {
        let y = color::luminance([p[0], p[1], p[2]]);
        if p[3] < 0.999 || y <= 1e-6 {
            f32::NAN
        } else {
            y.log2()
        }
    }));
    let mut work = Vec::new();
    work.try_reserve_exact(count)?;
    work.resize(count, 0.);
    let mut blur = original.clone();
    for &step in steps {
        guided_blur(&original, &mut blur, &mut work, w, step, &[1., 2., 1.], 0.5);
    }

    let h = image.height;
    image.pixels.par_iter_mut().enumerate().for_each(|(i, p)| {
        let center = original[i];
        if !center.is_finite() {
            return;
        }
        let x = i % w;
        let y = i / w;
        let mut sum = 0.;
        let mut weights = 0.;
        let mut low = center;
        let mut high = center;
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                let v = original[y.saturating_add_signed(dy).min(h - 1) * w
                    + x.saturating_add_signed(dx).min(w - 1)];
                if !v.is_finite() {
                    continue;
                }
                let weight = (if dx == 0 { 2. } else { 1. }) * (if dy == 0 { 2. } else { 1. });
                sum += v * weight;
                weights += weight;
                low = low.min(v);
                high = high.max(v);
            }
        }
        let difference = center - sum / weights;
        // Suppress tiny differences and high-contrast discontinuities. Clamp
        // to observed extrema to prevent bright/dark overshoot halos.
        let fine = soft_threshold(difference, 0.015);
        let edge = (1. - (high - low) / 2.).clamp(0., 1.);
        let sharpened = (center + sharp * edge * fine).clamp(low, high);
        let local = if steps.is_empty() {
            0.
        } else {
            (center - blur[i]).clamp(-0.25, 0.25) * contrast
        };
        let target = (sharpened + local).clamp(low, high);
        let gain = (target - center).exp2();
        for value in &mut p[..3] {
            *value *= gain;
        }
    });
    Ok(())
}

// Separable, range-weighted diffusion guided by the original log luminance.
// Each axis reads only the previous pass. A finite center always contributes.
fn guided_blur(
    guide: &[f32],
    values: &mut [f32],
    work: &mut [f32],
    width: usize,
    step: usize,
    spatial: &[f32],
    range_ev: f32,
) {
    let height = guide.len() / width;
    let extent = spatial.len() as isize / 2;
    let pass = |input: &[f32], output: &mut [f32], vertical: bool| {
        output
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, out) in row.iter_mut().enumerate() {
                    let i = y * width + x;
                    let center = guide[i];
                    if !center.is_finite() {
                        *out = center;
                        continue;
                    }
                    let mut sum = 0.;
                    let mut weights = 0.;
                    for (k, space) in spatial.iter().enumerate() {
                        let offset = (k as isize - extent) * step as isize;
                        let j = if vertical {
                            y.saturating_add_signed(offset).min(height - 1) * width + x
                        } else {
                            y * width + x.saturating_add_signed(offset).min(width - 1)
                        };
                        if guide[j].is_finite() {
                            let delta = (guide[j] - center) / range_ev;
                            let range = (1. - delta * delta).max(0.);
                            let weight = range * range * space;
                            sum += input[j] * weight;
                            weights += weight;
                        }
                    }
                    *out = sum / weights;
                }
            });
    };
    pass(values, work, false);
    pass(work, values, true);
}

//! Fast local Laplacian filtering. For each reference lightness, build a
//! pyramid of the remapping *change*. Interpolate its Laplacian coefficients
//! at the guide lightness of each scale, then reconstruct the correction.
use super::*;

struct Level {
    width: usize,
    pixels: Vec<f32>,
}

impl Level {
    fn reduce(&self) -> Self {
        let h = self.pixels.len() / self.width;
        let width = self.width.div_ceil(2);
        let pixels = (0..width * h.div_ceil(2))
            .into_par_iter()
            .map(|i| {
                let x = 2 * (i % width);
                let y = 2 * (i / width);
                let xs = [x.saturating_sub(1), x, (x + 1).min(self.width - 1)];
                let ys = [y.saturating_sub(1), y, (y + 1).min(h - 1)];
                let mut sum = 0.;
                let mut mass = 0.;
                for (yy, wy) in ys.into_iter().zip([1., 2., 1.]) {
                    for (xx, wx) in xs.into_iter().zip([1., 2., 1.]) {
                        let v = self.pixels[yy * self.width + xx];
                        if v.is_finite() {
                            sum += v * (wx * wy);
                            mass += wx * wy;
                        }
                    }
                }
                sum / mass
            })
            .collect();
        Self { width, pixels }
    }

    // Coarse pixels lie at even coordinates of the next finer level.
    fn expand_at(&self, x: usize, y: usize) -> f32 {
        let h = self.pixels.len() / self.width;
        let x0 = x / 2;
        let y0 = y / 2;
        let x1 = x.div_ceil(2).min(self.width - 1);
        let y1 = y.div_ceil(2).min(h - 1);
        let a = self.pixels[y0 * self.width + x0];
        let b = self.pixels[y0 * self.width + x1];
        let c = self.pixels[y1 * self.width + x0];
        let d = self.pixels[y1 * self.width + x1];
        let sum = a + b + c + d;
        if sum.is_finite() {
            return 0.25 * sum;
        }
        let mut sum = 0.;
        let mut count = 0.;
        for v in [a, b, c, d] {
            if v.is_finite() {
                sum += v;
                count += 1.;
            }
        }
        sum / count
    }
}

fn pyramid(base: Level, depth: u32) -> Vec<Level> {
    let mut levels = vec![base];
    for _ in 0..depth {
        levels.push(levels.last().unwrap().reduce());
    }
    levels
}

// Uniform lightness knots through display white, then logarithmic spacing
// for HDR highlights. Knots are absolute so neighboring tiles agree.
fn tone_index(l: f32) -> f32 {
    let v = l.abs() / 100.;
    l.signum() * 12. * if v <= 1. { v } else { 1. + v.ln() }
}
fn reference(index: i32) -> f32 {
    let v = (index as f32).abs() / 12.;
    (index as f32).signum() * 100. * if v <= 1. { v } else { (v - 1.).exp() }
}

pub(super) fn apply(values: &mut [f32], width: usize, spacing: usize, edits: &DetailEdits) {
    let depth = spacing.ilog2();
    if depth == 0 {
        return;
    }
    let guides = pyramid(
        Level {
            width,
            pixels: values.to_vec(),
        },
        depth,
    );
    let mut bands: Vec<_> = guides[..depth as usize]
        .iter()
        .map(|l| Level {
            width: l.width,
            pixels: l
                .pixels
                .iter()
                .map(|v| if v.is_finite() { 0. } else { f32::NAN })
                .collect(),
        })
        .collect();
    let indices: Vec<Vec<_>> = guides[..depth as usize]
        .iter()
        .map(|l| l.pixels.iter().copied().map(tone_index).collect())
        .collect();
    let (lo, hi) = indices[0]
        .iter()
        .copied()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    if !lo.is_finite() || lo == hi {
        return;
    }
    let width_l = 100. * edits.local.midtone_range;
    for knot in lo.floor() as i32..=hi.ceil() as i32 {
        let g = reference(knot);
        let remapped = values
            .par_iter()
            .map(|&l| {
                let d = l - g;
                // A brighter neighbor contributes to the dark side of the local
                // edge when the coarse remapping is subtracted from the fine.
                let edge = if d > 0. {
                    edits.local.shadows
                } else {
                    edits.local.highlights
                } - 1.;
                // Integrate a smooth transition in slope from 1 near the
                // reference to the shadow/highlight slope outside the midtones.
                let distance = d.abs();
                let shoulder = if distance < 2. * width_l {
                    let t = distance / (2. * width_l);
                    distance * t * t * (1. - 0.5 * t)
                } else {
                    distance - width_l
                };
                let detail = d * (-1.5 * (d / width_l).powi(2)).exp();
                edge * shoulder.copysign(d) + edits.local_contrast * detail
            })
            .collect();
        let levels = pyramid(
            Level {
                width,
                pixels: remapped,
            },
            depth,
        );
        for ((band, index), pair) in bands.iter_mut().zip(&indices).zip(levels.windows(2)) {
            let w = band.width;
            band.pixels.par_iter_mut().enumerate().for_each(|(i, v)| {
                let weight = 1. - (index[i] - knot as f32).abs();
                if weight > 0. {
                    *v += weight * (pair[0].pixels[i] - pair[1].expand_at(i % w, i / w));
                }
            });
        }
    }
    let mut coarse = bands.pop().unwrap();
    while let Some(mut fine) = bands.pop() {
        fine.pixels.par_iter_mut().enumerate().for_each(|(i, v)| {
            *v += coarse.expand_at(i % fine.width, i / fine.width);
        });
        coarse = fine;
    }
    values
        .par_iter_mut()
        .zip(coarse.pixels)
        .for_each(|(v, d)| *v += d);
}

//! Separable, linear-light export reduction. A raised cosine reaches zero
//! one output pixel from its centre. Its positive weights avoid ringing around
//! HDR highlights and keep alpha bounded at the edges of geometric gaps.
use crate::{input::pixel_count, pipeline::Rendered};
use anyhow::Result;
use rayon::prelude::*;

fn weight(distance: f64) -> f64 {
    0.5 + 0.5 * (std::f64::consts::PI * distance).cos()
}

struct Filter {
    start: usize,
    weights: Vec<f64>,
}

impl Filter {
    fn new(x: usize, source: usize, target: usize) -> Self {
        let scale = source as f64 / target as f64;
        let center = (x as f64 + 0.5) * scale - 0.5;
        let start = (center - scale).ceil() as usize;
        let end = ((center + scale).ceil() as usize).min(source);
        let mut weights: Vec<_> = (start..end)
            .map(|i| weight((i as f64 - center) / scale))
            .collect();
        let total = weights.iter().sum::<f64>();
        for w in &mut weights {
            *w /= total;
        }
        Self { start, weights }
    }

    fn horizontal(&self, row: &[[f32; 4]]) -> [f32; 4] {
        let mut sum = [0.; 4];
        for (&[r, g, b, a], &w) in row[self.start..].iter().zip(&self.weights) {
            let coverage = w * f64::from(a);
            sum[0] += coverage * f64::from(r);
            sum[1] += coverage * f64::from(g);
            sum[2] += coverage * f64::from(b);
            sum[3] += coverage;
        }
        sum.map(|v| v as f32)
    }
}

struct Row {
    sums: Vec<[f64; 4]>,
    weight: f64,
}

impl Row {
    fn add(&mut self, pixels: &[[f32; 4]], weight: f64) {
        self.weight += weight;
        for (sum, pixel) in self.sums.iter_mut().zip(pixels) {
            for c in 0..4 {
                sum[c] += weight * f64::from(pixel[c]);
            }
        }
    }

    fn flush(&mut self, output: &mut Vec<[f32; 4]>) {
        for sum in &mut self.sums {
            let [r, g, b, a] = *sum;
            // Return to straight alpha only after filtering both axes.
            output.push(if a > 0. {
                [r / a, g / a, b / a, a / self.weight].map(|v| v as f32)
            } else {
                [0.; 4]
            });
            *sum = [0.; 4];
        }
        self.weight = 0.;
    }
}

pub(super) fn render(
    [sw, sh]: [usize; 2],
    [width, height]: [usize; 2],
    mut sample: impl FnMut([f32; 4], usize, usize) -> Result<Rendered>,
    mut progress: impl FnMut(f32),
) -> Result<Rendered> {
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(pixel_count(width, height, 1)?)?;
    let filters: Vec<_> = (0..width).map(|x| Filter::new(x, sw, width)).collect();
    // Each source row contributes to at most two neighbouring output rows.
    // Carry both across strip boundaries, even for a reduction to a single pixel.
    let mut rows = [(); 2].map(|_| Row {
        sums: vec![[0.; 4]; width],
        weight: 0.,
    });
    let mut next = 0;
    // Keep the full-resolution staging raster within 64 MiB or one very wide row.
    let strip_height = (64 * 1024 * 1024 / size_of::<[f32; 4]>() / sw).max(1);
    for top in (0..sh).step_by(strip_height) {
        let n = strip_height.min(sh - top);
        let region = [
            0.,
            (top as f64 / sh as f64) as f32,
            1.,
            (n as f64 / sh as f64) as f32,
        ];
        let mut strip = sample(region, sw, n)?;
        strip.pixels.par_chunks_mut(sw).for_each_init(
            || vec![[0.; 4]; width],
            |scratch, row| {
                for (out, filter) in scratch.iter_mut().zip(&filters) {
                    *out = filter.horizontal(row);
                }
                row[..width].copy_from_slice(scratch);
            },
        );
        for (i, row) in strip.pixels.chunks_exact(sw).enumerate() {
            let center = ((top + i) as f64 + 0.5) * height as f64 / sh as f64 - 0.5;
            let first = center.floor();
            let second = (first + 1.) as usize;
            if first > next as f64 {
                rows[next % 2].flush(&mut pixels);
                next += 1;
            }
            let w = weight(center - first);
            if first >= 0. {
                rows[next % 2].add(&row[..width], w);
            }
            if second < height {
                rows[second % 2].add(&row[..width], 1. - w);
            }
        }
        progress((top + n) as f32 / sh as f32);
    }
    rows[next % 2].flush(&mut pixels);
    debug_assert_eq!(pixels.len(), width * height);
    Ok(Rendered {
        width,
        height,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_reductions_preserve_hdr_and_filter_coverage_without_color_bleed() {
        for [w, h] in [[7, 5], [5, 3], [1, 1], [1, 4], [6, 1]] {
            let image = render(
                [7, 5],
                [w, h],
                |_, width, height| {
                    Ok(Rendered {
                        width,
                        height,
                        pixels: (0..width * height)
                            .map(|i| {
                                if i % width + i / width < 4 {
                                    [100., 80., 200., 0.]
                                } else {
                                    [-0.25, 0.5, 4., 0.75]
                                }
                            })
                            .collect(),
                    })
                },
                |_| {},
            )
            .unwrap();
            for (i, &p) in image.pixels.iter().enumerate() {
                let [x, y] = [i % w, i / w];
                // Independent, direct 2-D convolution including truncated edge footprints.
                let mut total = 0.;
                let mut covered = 0.;
                for v in 0..5 {
                    for u in 0..7 {
                        let dx = (u as f64 + 0.5) * w as f64 / 7. - (x as f64 + 0.5);
                        let dy = (v as f64 + 0.5) * h as f64 / 5. - (y as f64 + 0.5);
                        if dx.abs() < 1. && dy.abs() < 1. {
                            let k = weight(dx) * weight(dy);
                            total += k;
                            if u + v >= 4 {
                                covered += k * 0.75;
                            }
                        }
                    }
                }
                assert!((p[3] - (covered / total) as f32).abs() < 1e-6);
                if covered == 0. {
                    assert_eq!(p, [0.; 4]);
                } else {
                    assert_eq!(&p[..3], &[-0.25, 0.5, 4.]);
                }
            }
        }
    }

    #[test]
    fn wide_strip_boundaries_do_not_reset_the_vertical_filter() {
        // A 100,003-pixel row permits 41 rows per strip. Split a sharp edge
        // exactly there, then compare to a narrow image rendered in one pass.
        let mut strips = Vec::new();
        let mut run = |width| {
            render(
                [width, 45],
                [1, 11],
                |region, width, height| {
                    let top = (region[1] * 45.).round() as usize;
                    strips.push((top, height));
                    let mut pixels = vec![[0., 0., 0., 1.]; width * height];
                    pixels[(41 - top).min(height) * width..].fill([1.; 4]);
                    Ok(Rendered {
                        width,
                        height,
                        pixels,
                    })
                },
                |_| {},
            )
            .unwrap()
            .pixels
        };
        let wide = run(100_003);
        let narrow = run(1);
        assert_eq!(strips, [(0, 41), (41, 4), (0, 45)]);
        assert_eq!(wide, narrow);
        assert!(wide.iter().all(|p| p[3] == 1.));
        assert!(wide.iter().any(|p| p[0] > 0. && p[0] < 1.));
    }
}

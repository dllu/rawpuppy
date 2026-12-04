//! An unnormalized bilateral high-pass on a trilinear spatial/lightness grid.
//! The range weights attenuate detail across edges. Only spatial coverage is
//! normalized, including next to transparent pixels.
use super::*;
use std::collections::BTreeMap;

struct Grid {
    width: usize,
    height: usize,
    image_width: usize,
    step: usize,
}

impl Grid {
    fn corners(&self, i: usize) -> [(usize, f32); 4] {
        let x = i % self.image_width;
        let y = i / self.image_width;
        let j = (y / self.step) * self.width + x / self.step;
        let fx = (x % self.step) as f32 / self.step as f32;
        let fy = (y % self.step) as f32 / self.step as f32;
        [
            (j, (1. - fx) * (1. - fy)),
            (j + 1, fx * (1. - fy)),
            (j + self.width, (1. - fx) * fy),
            (j + self.width + 1, fx * fy),
        ]
    }

    fn plane<const N: usize>(&self) -> Vec<[f32; N]> {
        vec![[0.; N]; self.width * self.height]
    }

    fn blur<const N: usize>(&self, input: Vec<[f32; N]>) -> Vec<[f32; N]> {
        let pass = |src: &[[f32; N]], vertical| {
            (0..src.len())
                .map(|i| {
                    let x = i % self.width;
                    let y = i / self.width;
                    let mut sum = [0.; N];
                    for (k, weight) in [1., 4., 6., 4., 1.].into_iter().enumerate() {
                        let j = if vertical {
                            (y + k).saturating_sub(2).min(self.height - 1) * self.width + x
                        } else {
                            y * self.width + (x + k).saturating_sub(2).min(self.width - 1)
                        };
                        for (s, v) in sum.iter_mut().zip(src[j]) {
                            *s += weight * v;
                        }
                    }
                    sum
                })
                .collect::<Vec<_>>()
        };
        pass(&pass(&input, false), true)
    }
}

pub(super) fn apply(values: &mut [f32], width: usize, step: usize, edits: &DetailEdits) {
    let grid = Grid {
        image_width: width,
        step,
        width: (width - 1) / step + 2,
        height: (values.len() / width - 1) / step + 2,
    };
    let range = edits.local.contrast;
    let mut groups: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    let mut coverage = grid.plane::<1>();
    for (i, &v) in values.iter().enumerate().filter(|(_, v)| v.is_finite()) {
        groups
            .entry((v / range).floor() as i64)
            .or_default()
            .push(i);
        for (j, w) in grid.corners(i) {
            coverage[j][0] += w;
        }
    }
    let coverage = grid.blur(coverage);
    let mut result = values.to_vec();
    // Sweep occupied lightness bins. Even a tile spanning extreme HDR values
    // needs at most six moment planes to evaluate a slab of the grid.
    let mut planes = BTreeMap::new();
    for (&bin, pixels) in &groups {
        let start = bin.saturating_sub(2);
        let end = bin.saturating_add(3);
        planes.retain(|&k, _| (start..=end).contains(&k));
        for k in start..=end {
            planes.entry(k).or_insert_with(|| {
                let mut moments = grid.plane::<2>();
                for b in k.saturating_sub(1)..=k {
                    if let Some(indices) = groups.get(&b) {
                        for &i in indices {
                            let l = values[i];
                            let z = l / range;
                            let frac = z - z.floor();
                            let wz = if b == k { 1. - frac } else { frac };
                            for (j, w) in grid.corners(i) {
                                moments[j][0] += w * wz;
                                moments[j][1] += w * wz * (l - k as f32 * range);
                            }
                        }
                    }
                }
                grid.blur(moments)
            });
        }
        // Two neighboring range slices, each filtered by [1,4,6,4,1].
        const TAPS: [f32; 7] = [0., 1., 4., 6., 4., 1., 0.];
        for &i in pixels {
            let l = values[i];
            let z = l / range;
            let frac = z - z.floor();
            let corners = grid.corners(i);
            let area: f32 = corners.iter().map(|&(j, w)| w * coverage[j][0]).sum();
            let mut residual = 0.;
            for (k, (&z_bin, plane)) in planes.iter().enumerate() {
                let weight = TAPS[k + 1] + frac * (TAPS[k] - TAPS[k + 1]);
                for (j, w) in corners {
                    let [mass, sum] = plane[j];
                    residual += w * weight * ((l - z_bin as f32 * range) * mass - sum);
                }
            }
            result[i] += edits.local_contrast * residual / (6. * area);
        }
    }
    values.copy_from_slice(&result);
}

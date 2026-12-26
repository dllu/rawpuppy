//! Repair bright Bayer outliers from the immutable sensor, before any interpolation.
use crate::input::SensorImage;

// Nominal shot and read noise in normalized sensor units, as in the reconstruction
// model. Keep a floor for quantization and black-level error in deep shadows.
fn variance(signal: f32, iso: f32) -> f32 {
    let read = (4e-7 * iso).max(1. / 4096.);
    2e-7 * iso * signal.max(0.) + read * read
}

const SIGMA: f32 = 6.;

struct Peak {
    median: f32,
    bright_neighbor: Option<(usize, usize)>,
}

impl SensorImage {
    pub fn hot_raw(&self, x: isize, y: isize, enabled: bool) -> f32 {
        if !enabled || self.cfa.is_none() {
            return self.raw_at(x, y, 0);
        }
        self.corrected_bayer(
            Self::reflect(x, self.metadata.sensor_width),
            Self::reflect(y, self.metadata.sensor_height),
        )
    }

    pub(crate) fn corrected_bayer(&self, x: usize, y: usize) -> f32 {
        if let Some(peak) = self.isolated_peak(x, y) {
            // Two adjacent defects can look like a point light. Repair the pair
            // only if each is isolated in its own phase and the other is its
            // sole bright neighbor. Both tests see the original observations.
            if peak.bright_neighbor.is_none_or(|(nx, ny)| {
                self.isolated_peak(nx, ny)
                    .is_some_and(|other| other.bright_neighbor == Some((x, y)))
            }) {
                return peak.median;
            }
        }
        self.data[y * self.metadata.sensor_width + x]
    }

    fn isolated_peak(&self, x: usize, y: usize) -> Option<Peak> {
        let w = self.metadata.sensor_width;
        let i = y * w + x;
        let center = self.data[i];
        let [left, top] = self.origin;
        let [width, height] = self.active;
        let right = left + width;
        let bottom = top + height;
        if center <= 0. || x < left || x >= right || y < top || y >= bottom {
            return None;
        }
        // Use capture ISO even when the user overrides denoising strength.
        let iso = self.metadata.iso.unwrap_or(100) as f32;
        // Most sites cannot clear the noise threshold even against the darkest
        // axial neighbor. Reserve sorting and wider reads for the few candidates.
        if x >= left + 2 && x + 2 < right && y >= top + 2 && y + 2 < bottom {
            let low = self.data[i - 2]
                .min(self.data[i + 2])
                .min(self.data[i - 2 * w])
                .min(self.data[i + 2 * w]);
            let excess = center - low;
            if excess <= 0. || excess * excess <= SIGMA * SIGMA * variance(low, iso) {
                return None;
            }
        }

        // At the active boundary neither masked pixels nor a reflection of the
        // suspect site itself should count as evidence.
        let at = |dx, dy| {
            let x = x.checked_add_signed(dx)?;
            let y = y.checked_add_signed(dy)?;
            (x >= left && x < right && y >= top && y < bottom).then(|| self.data[y * w + x])
        };
        let mut neighbors = [0.; 24];
        let mut n = 0;
        for dy in [-2, 0, 2] {
            for dx in [-2, 0, 2] {
                if (dx != 0 || dy != 0)
                    && let Some(v) = at(dx, dy)
                {
                    neighbors[n] = v;
                    n += 1;
                }
            }
        }
        if n < 3 {
            return None;
        }
        let ring = &mut neighbors[..n];
        ring.sort_unstable_by(f32::total_cmp);
        let median = (ring[(n - 1) / 2] + ring[n / 2]) * 0.5;
        let excess = center - median;
        if excess <= SIGMA * variance(median, iso).sqrt() {
            return None;
        }

        // Real point highlights also raise nearby samples of another color.
        // Compare each of those samples to its own phase farther out.
        let mut bright_neighbor = None;
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            if let (Some(near), Some(far)) = (at(dx, dy), at(3 * dx, 3 * dy))
                && near - far > SIGMA * variance(far, iso).sqrt()
            {
                if bright_neighbor.is_some() {
                    return None;
                }
                bright_neighbor = Some((x.checked_add_signed(dx)?, y.checked_add_signed(dy)?));
            }
        }

        // Estimate texture over a wider 5x5 same-phase window. Trim the two
        // largest deviations so a three-site defect can be repaired, while
        // continuous lines and edges contribute to the local variance.
        for dy in [-4isize, -2, 0, 2, 4] {
            for dx in [-4isize, -2, 0, 2, 4] {
                if dx.abs().max(dy.abs()) == 4
                    && let Some(v) = at(dx, dy)
                {
                    neighbors[n] = v;
                    n += 1;
                }
            }
        }
        let deviations = &mut neighbors[..n];
        for v in &mut *deviations {
            *v = (*v - median).powi(2);
        }
        deviations.sort_unstable_by(f32::total_cmp);
        let texture = deviations[..n - 2].iter().sum::<f32>() / (n - 2) as f32;
        (excess * excess > SIGMA * SIGMA * texture).then_some(Peak {
            median,
            bright_neighbor,
        })
    }
}

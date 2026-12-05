//! Inspect the same source coordinates and final float pixels as the displayed preview.
use super::*;
use crate::{edits::RawEdits, geometry::Geometry, pipeline::Rendered};
use rayon::prelude::*;
use std::sync::Weak;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Warnings {
    pub sensor: bool,
    pub clipping: bool,
    pub gamut: bool,
}

impl Warnings {
    pub fn enabled(self) -> bool {
        self != Self::default()
    }
}

impl Editor {
    pub(super) fn warning_menu(&mut self, ui: &mut egui::Ui) {
        let before = self.warnings;
        let label = if before.enabled() {
            "Warnings · on"
        } else {
            "Warnings"
        };
        ui.menu_button(label, |ui| {
            let has_sensor = self.image.as_ref().is_some_and(|i| i.raw_integer);
            ui.add_enabled_ui(has_sensor, |ui| {
                ui.checkbox(&mut self.warnings.sensor, "Sensor clipping")
                    .on_hover_text("Orange marks saturated camera channels in the original RAW capture.");
            });
            ui.checkbox(&mut self.warnings.clipping, "Output clipping")
                .on_hover_text("Red marks a channel at white. Blue marks a channel at black in the selected SDR export space.");
            ui.checkbox(&mut self.warnings.gamut, "Out of gamut")
                .on_hover_text("Magenta marks colors outside the selected SDR export space before clamping.");
        });
        if before != self.warnings {
            self.changed();
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Sampling {
    #[default]
    Smooth,
    OutputPixels,
    CanvasPixels,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ViewOptions {
    pub sampling: Sampling,
    pub warnings: Warnings,
    pub space: OutputSpace,
}

/// Expand a zoomed viewport to whole pixels on the final cropped output grid.
/// Crop and perspective tools can extend the viewport beyond the output edges.
pub(super) fn native_grid(region: [f32; 4], dimensions: [usize; 2]) -> ([f32; 4], [usize; 2]) {
    let mut aligned = region;
    let mut size = [0; 2];
    for axis in 0..2 {
        let n = dimensions[axis] as f64;
        let start = (region[axis] as f64 * n).floor();
        let end = ((region[axis] as f64 + region[axis + 2] as f64) * n).ceil();
        size[axis] = ((end - start) as usize).max(1);
        aligned[axis] = (start / n) as f32;
        aligned[axis + 2] = (size[axis] as f64 / n) as f32;
    }
    (aligned, size)
}

pub(super) struct Inspection {
    source: Weak<SensorImage>,
    raw: RawEdits,
    geometry: Geometry,
    region: [f32; 4],
    rendered: Rendered,
    pub scopes: Scopes,
    pub options: ViewOptions,
}

pub(super) struct Readout {
    pub raw: Option<[f32; 3]>,
    pub post: [f32; 3],
}

impl Inspection {
    pub fn new(
        source: &Arc<SensorImage>,
        raw: &RawEdits,
        geometry: Geometry,
        region: [f32; 4],
        rendered: Rendered,
        options: ViewOptions,
    ) -> Self {
        Self {
            source: Arc::downgrade(source),
            raw: raw.clone(),
            geometry,
            region,
            scopes: Scopes::from_pixels(&rendered.pixels),
            rendered,
            options,
        }
    }

    fn output_uv(&self, x: usize, y: usize) -> [f32; 2] {
        let [u, v, w, h] = self.region;
        [
            (w / self.rendered.width as f32).mul_add(x as f32 + 0.5, u),
            (h / self.rendered.height as f32).mul_add(y as f32 + 0.5, v),
        ]
    }

    pub fn readout(&self, texture_uv: Pos2) -> Option<Readout> {
        let image = &self.rendered;
        let x = ((texture_uv.x * image.width as f32) as usize).min(image.width - 1);
        let y = ((texture_uv.y * image.height as f32) as usize).min(image.height - 1);
        let [r, g, b, a] = image.pixels[y * image.width + x];
        if a <= 0. {
            return None;
        }
        let raw = self.source.upgrade().and_then(|source| {
            let points = self.geometry.channel_positions(self.output_uv(x, y))?;
            source.sample_channels(points, &self.raw)
        });
        Some(Readout {
            raw,
            post: [r, g, b],
        })
    }

    fn sensor_clipped(&self, source: &SensorImage, uv: [f32; 2]) -> bool {
        let Some(points) = self.geometry.channel_positions(uv) else {
            return false;
        };
        let mask = |p| {
            source.sensor_position(p).map_or(0, |[x, y]| {
                source.clipping_at_sensor(x.round() as isize, y.round() as isize, &self.raw)
            })
        };
        let green = mask(points[1]);
        (0..3).any(|c| {
            let bits = if points[c] == points[1] {
                green
            } else {
                mask(points[c])
            };
            bits & (1 << c) != 0
        })
    }

    pub fn overlay(&self, source: &SensorImage) -> Option<egui::ColorImage> {
        let warnings = self.options.warnings;
        if !warnings.enabled() {
            return None;
        }
        let matrix = self.options.space.matrix();
        let image = &self.rendered;
        let pixels = image
            .pixels
            .par_iter()
            .enumerate()
            .map(|(i, &[r, g, b, a])| {
                if a <= 0. {
                    return Color32::TRANSPARENT;
                }
                let color = if warnings.sensor
                    && source.raw_integer
                    && self.sensor_clipped(source, self.output_uv(i % image.width, i / image.width))
                {
                    SENSOR
                } else {
                    output_warning(color::apply(matrix, [r, g, b]), warnings)
                };
                color.gamma_multiply(a)
            })
            .collect();
        Some(egui::ColorImage::new([image.width, image.height], pixels))
    }
}

const SENSOR: Color32 = Color32::from_rgb(255, 166, 35);
const GAMUT: Color32 = Color32::from_rgb(238, 55, 218);
const WHITE_CLIP: Color32 = Color32::from_rgb(255, 64, 56);
const BLACK_CLIP: Color32 = Color32::from_rgb(52, 148, 255);

fn output_warning(rgb: [f32; 3], warnings: Warnings) -> Color32 {
    // Allow for roundoff in the output primary matrix at the cube faces.
    const EPS: f32 = 0.000001;
    if warnings.gamut && rgb.iter().any(|v| *v < -EPS || *v > 1. + EPS) {
        GAMUT
    } else if warnings.clipping && rgb.iter().any(|v| *v >= 1. - EPS) {
        WHITE_CLIP
    } else if warnings.clipping && rgb.iter().any(|v| *v <= EPS) {
        BLACK_CLIP
    } else {
        Color32::TRANSPARENT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping_provenance_and_export_gamut_are_independent_of_preview_encoding() {
        let mut camera = SensorImage::from_rgb(5, 1, vec![0.3; 15]).unwrap();
        camera.raw_integer = true;
        camera.clipping_offset = Some(15);
        camera.data.extend([f32::from_bits(2), 0.]);
        let source = Arc::new(camera);
        let edits = Edits::default();
        let geometry = Geometry::for_image(&source, &edits).unwrap();
        // The second pixel is outside sRGB and inside Display P3.
        let pixels = vec![
            [0.3, 0.3, 0.3, 1.],
            [1.05, 0.1, 0.1, 1.],
            [0., 0.2, 0.4, 1.],
            [1., 0.9, 0.8, 1.],
            [0., 0., 0., 0.],
        ];
        let mut info = Inspection::new(
            &source,
            &edits.raw,
            geometry,
            crate::geometry::FULL_FRAME,
            Rendered {
                width: 5,
                height: 1,
                pixels,
            },
            ViewOptions::default(),
        );
        assert!(info.overlay(&source).is_none());
        info.options.warnings = Warnings {
            sensor: true,
            clipping: true,
            gamut: true,
        };
        assert_eq!(
            info.overlay(&source).unwrap().pixels,
            [SENSOR, GAMUT, BLACK_CLIP, WHITE_CLIP, Color32::TRANSPARENT]
        );
        info.options.space = OutputSpace::DisplayP3;
        let p3 = info.overlay(&source).unwrap();
        assert_eq!(p3.pixels[1], Color32::TRANSPARENT);
        info.options.warnings.sensor = false;
        assert_eq!(
            info.overlay(&source).unwrap().pixels[0],
            Color32::TRANSPARENT
        );
        assert!(info.readout(egui::pos2(0.9, 0.5)).is_none());
        let sample = info.readout(egui::pos2(0.3, 0.5)).unwrap();
        assert_eq!(sample.raw, Some([0.3; 3]));
        assert_eq!(sample.post, [1.05, 0.1, 0.1]);
    }
}

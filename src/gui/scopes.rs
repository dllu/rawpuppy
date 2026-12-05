//! RGB histogram and Cb/Cr density of the visible preview in sRGB coordinates.
use super::*;

const BINS: usize = 128;
const CHANNEL_COLORS: [[u8; 3]; 3] = [[214, 39, 41], [40, 180, 65], [35, 72, 224]];

const SIDE: usize = 97;

#[derive(Default, PartialEq)]
pub(super) enum Scope {
    #[default]
    Histogram,
    Vectorscope,
}

pub(super) struct Scopes {
    histogram: Box<[[f32; BINS]; 3]>,
    density: Vec<u32>,
    texture: Option<egui::TextureHandle>,
}

// Full-range BT.709 chroma of gamma-encoded sRGB. Positive Cr points up.
fn chroma([r, g, b]: [f32; 3]) -> Vec2 {
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    Vec2::new((b - y) / 1.8556, (y - r) / 1.5748)
}

fn bin(point: f32) -> usize {
    ((point + 0.5) * (SIDE - 1) as f32)
        .round()
        .clamp(0., (SIDE - 1) as f32) as usize
}

impl Scopes {
    pub(super) fn from_pixels(pixels: &[[f32; 4]]) -> Self {
        let mut density = vec![0u32; SIDE * SIDE];
        let mut bins = Box::new([[0_f32; BINS]; 3]);
        // Keep exact sampling on smaller rasters while bounding CPU time on 4K+ previews.
        let stride = pixels.len().div_ceil(262_144).max(1);
        for &[r, g, b, alpha] in pixels.iter().step_by(stride) {
            if alpha < 0.5 || ![r, g, b].into_iter().all(f32::is_finite) {
                continue;
            }
            let encoded = [r, g, b].map(|v| color::srgb_encode(v.clamp(0., 1.)));
            let point = chroma(encoded);
            density[bin(point.y) * SIDE + bin(point.x)] += 1;
            for (channel, value) in bins.iter_mut().zip(encoded) {
                let bin = (value * BINS as f32) as usize;
                channel[bin.min(BINS - 1)] += 1.;
            }
        }

        // A shared scale keeps a peak of the same area equally tall in every channel.
        let peak = bins.iter().flatten().copied().fold(1., f32::max);
        for count in bins.iter_mut().flatten() {
            *count = (*count / peak).sqrt();
        }
        Self {
            histogram: bins,
            density,
            texture: None,
        }
    }

    pub(super) fn show(&mut self, ui: &mut egui::Ui, scope: &mut Scope) {
        ui.horizontal(|ui| {
            ui.selectable_value(scope, Scope::Histogram, "Histogram");
            ui.selectable_value(scope, Scope::Vectorscope, "Vectorscope");
        });
        match scope {
            Scope::Histogram => self.histogram(ui),
            Scope::Vectorscope => self.vectorscope(ui),
        }
    }

    fn vectorscope(&mut self, ui: &mut egui::Ui) {
        let texture = self.texture.get_or_insert_with(|| {
            let peak = self.density.iter().copied().max().unwrap_or(1).max(1);
            let scale = 190. / (peak as f32).ln_1p();
            let pixels = self
                .density
                .iter()
                .map(|&n| {
                    if n == 0 {
                        Color32::TRANSPARENT
                    } else {
                        Color32::from_white_alpha((65. + (n as f32).ln_1p() * scale) as u8)
                    }
                })
                .collect();
            ui.ctx().load_texture(
                "vectorscope",
                egui::ColorImage::new([SIDE; 2], pixels),
                egui::TextureOptions::NEAREST,
            )
        });
        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 132.), egui::Sense::hover());
        response.on_hover_text("Visible preview in sRGB · hue around the center, saturation outward, brightness of the trace shows pixel density");
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4., ui.visuals().extreme_bg_color);
        let center = rect.center();
        let span = rect.height().min(rect.width()) - 24.;
        let trace =
            Rect::from_center_size(center, Vec2::splat(span * SIDE as f32 / (SIDE - 1) as f32));
        let guide = egui::Stroke::new(1., Color32::from_gray(62));
        painter.circle_stroke(center, span * 0.5, guide);
        painter.hline(trace.x_range(), center.y, guide);
        painter.vline(center.x, trace.y_range(), guide);
        painter.image(
            texture.id(),
            trace,
            Rect::from_min_max(Pos2::ZERO, egui::pos2(1., 1.)),
            Color32::WHITE,
        );
        for (label, rgb, ink) in [
            ("R", [1., 0., 0.], [240, 113, 108]),
            ("Y", [1., 1., 0.], [227, 209, 120]),
            ("G", [0., 1., 0.], [121, 207, 132]),
            ("C", [0., 1., 1.], [110, 211, 214]),
            ("B", [0., 0., 1.], [121, 159, 240]),
            ("M", [1., 0., 1.], [215, 140, 211]),
        ] {
            let dir = chroma(rgb);
            let target = center + dir * span;
            let color = Color32::from_rgb(ink[0], ink[1], ink[2]);
            painter.circle_stroke(target, 2.5, egui::Stroke::new(1., color));
            painter.text(
                target + dir.normalized() * 8.,
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::monospace(10.),
                color,
            );
        }
    }

    fn histogram(&self, ui: &mut egui::Ui) {
        let (outer, response) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 64.), egui::Sense::hover());
        response.on_hover_text("Red, green, and blue · preview in sRGB");
        let painter = ui.painter().with_clip_rect(outer);
        painter.rect_filled(outer, 4., ui.visuals().extreme_bg_color);
        let rect = outer.shrink(2.);

        for (bins, [r, g, b]) in self.histogram.iter().zip(CHANNEL_COLORS) {
            let fill = Color32::from_rgb_additive(r / 5, g / 5, b / 5);
            let outline = Color32::from_rgb_additive(r, g, b);
            let mut mesh = egui::Mesh::default();
            let mut edge = Vec::with_capacity(BINS);
            for (i, &height) in bins.iter().enumerate() {
                let x = rect.left() + rect.width() * i as f32 / (BINS - 1) as f32;
                let y = rect.bottom() - height * rect.height();
                let point = Pos2::new(x, y);
                edge.push(point);
                mesh.colored_vertex(point, fill);
                mesh.colored_vertex(Pos2::new(x, rect.bottom()), fill);
                if i > 0 {
                    let i = (2 * i) as u32;
                    mesh.add_triangle(i - 2, i - 1, i);
                    mesh.add_triangle(i, i - 1, i + 1);
                }
            }
            painter.add(egui::Shape::mesh(mesh));
            painter.add(egui::Shape::line(edge, egui::Stroke::new(1., outline)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectorscope_centers_neutrals_and_places_primaries_on_the_chroma_axes() {
        let scopes = Scopes::from_pixels(&[
            [0.1, 0.1, 0.1, 1.],
            [0.7, 0.7, 0.7, 1.],
            [1., 0., 0., 1.],
            [0., 0., 1., 1.],
            [0., 1., 0., 0.],
            [f32::NAN, 1., 0., 1.],
        ]);
        assert_eq!(scopes.density.iter().sum::<u32>(), 4);
        assert_eq!(scopes.density[(SIDE / 2) * SIDE + SIDE / 2], 2);
        assert_eq!(scopes.density[bin(-0.11457)], 1); // red at full positive Cr
        assert_eq!(scopes.density[bin(0.04585) * SIDE + SIDE - 1], 1); // blue at full positive Cb
    }

    #[test]
    fn channel_peaks_share_a_scale_and_ignore_geometric_gaps() {
        let pixels = [
            [1., 0.25, -0.1, 1.],
            [1., 0.25, 1.5, 1.],
            [1., 0.75, 1.5, 0.8],
            [1., 0.25, 0., 1.],
            [0., 0., 0., 0.3],
        ];
        let bins = Scopes::from_pixels(&pixels).histogram;
        let sample = |v| (color::srgb_encode(v) * BINS as f32) as usize;
        assert_eq!(bins[0][BINS - 1], 1.);
        assert_eq!(bins[0][0], 0.);
        assert_eq!(bins[1][sample(0.25)], 0.75_f32.sqrt());
        assert_eq!(bins[1][sample(0.75)], 0.5);
        assert_eq!(bins[2][0], 0.5_f32.sqrt());
        assert_eq!(bins[2][BINS - 1], 0.5_f32.sqrt());
    }
}

use super::sliders::{TrackScale, parameter_slider_with_reset, slider};
use crate::edits::{DetailEdits, LocalContrastMode};
use eframe::egui;

pub(super) fn controls(ui: &mut egui::Ui, detail: &mut DetailEdits) {
    if detail.filter_radius().is_none() && detail.enabled() {
        ui.label("Editing a detail control switches this photo from fixed-radius processing to the current filters.");
    }
    let previous = detail.clone();
    let old_radius = detail.sharpen_radius.unwrap_or(DetailEdits::DEFAULT_RADIUS);
    let mut radius = old_radius;
    egui::CollapsingHeader::new("Sharpening")
        .default_open(true)
        .show_unindented(ui, |ui| {
            parameter_slider_with_reset(
                ui,
                &mut radius,
                0. ..=8.,
                DetailEdits::RADIUS,
                "Radius",
                " px",
                TrackScale::Linear,
                Some(DetailEdits::DEFAULT_RADIUS),
            )
            .on_hover_text("Gaussian radius in full-resolution pixels.");
            slider(ui, &mut detail.sharpen, DetailEdits::SHARPEN, "Amount", "")
                .on_hover_text("Strength of the lightness difference added back at edges.");
            parameter_slider_with_reset(
                ui,
                &mut detail.sharpen_threshold,
                0. ..=10.,
                DetailEdits::THRESHOLD,
                "Threshold",
                " L*",
                TrackScale::Linear,
                Some(DetailEdits::DEFAULT_THRESHOLD),
            )
            .on_hover_text("Exclude lightness differences below this value from sharpening.");
        });
    egui::CollapsingHeader::new("Local contrast").show_unindented(ui, |ui| {
        egui::ComboBox::from_label("Mode")
            .selected_text(match detail.local.mode {
                LocalContrastMode::LocalLaplacian => "Local Laplacian",
                LocalContrastMode::BilateralGrid => "Bilateral grid",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut detail.local.mode,
                    LocalContrastMode::LocalLaplacian,
                    "Local Laplacian",
                );
                ui.selectable_value(
                    &mut detail.local.mode,
                    LocalContrastMode::BilateralGrid,
                    "Bilateral grid",
                );
            });
        let old_percent = 100. * (1. + detail.local_contrast);
        let mut percent = old_percent;
        parameter_slider_with_reset(
            ui,
            &mut percent,
            0. ..=500.,
            0. ..=500.,
            "Detail",
            "%",
            TrackScale::Linear,
            Some(100.),
        )
        .on_hover_text(
            "100% keeps detail unchanged. Lower values soften texture, higher values enhance it.",
        );
        if percent != old_percent {
            detail.local_contrast = percent / 100. - 1.;
        }
        let settings = &mut detail.local;
        match settings.mode {
            LocalContrastMode::LocalLaplacian => {
                slider(ui, &mut settings.highlights, 0. ..=2., "Highlights", "×").on_hover_text(
                    "Lower values compress bright features relative to their surroundings.",
                );
                slider(ui, &mut settings.shadows, 0. ..=2., "Shadows", "×").on_hover_text(
                    "Lower values lift dark features relative to their surroundings.",
                );
                parameter_slider_with_reset(
                    ui,
                    &mut settings.midtone_range,
                    0.001..=1.,
                    0.001..=1.,
                    "Mid-tone range",
                    "",
                    TrackScale::Linear,
                    Some(0.5),
                )
                .on_hover_text("Width of the local lightness range controlled by Detail.");
            }
            LocalContrastMode::BilateralGrid => {
                parameter_slider_with_reset(
                    ui,
                    &mut settings.coarseness,
                    3. ..=100.,
                    3. ..=100.,
                    "Coarseness",
                    " px",
                    TrackScale::Linear,
                    Some(50.),
                )
                .on_hover_text("Size of the structures affected, in full-resolution pixels.");
                parameter_slider_with_reset(
                    ui,
                    &mut settings.contrast,
                    1. ..=100.,
                    1. ..=100.,
                    "Contrast",
                    " L*",
                    TrackScale::Linear,
                    Some(20.),
                )
                .on_hover_text(
                    "Lightness range over which neighboring tones influence one another.",
                );
            }
        }
    });
    if radius != old_radius || *detail != previous {
        detail.sharpen_radius = Some(radius);
    }
}

//! Session settings captured when opening the export dialog, independent of photo history.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct ExportOptions {
    pub space: OutputSpace,
    pub limit: bool,
    pub long_edge: usize,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            space: OutputSpace::Srgb,
            limit: false,
            long_edge: 1800,
        }
    }
}

impl ExportOptions {
    pub fn max_edge(self) -> Option<usize> {
        self.limit.then_some(self.long_edge)
    }

    pub fn dimensions(self, image: &SensorImage, edits: &Edits) -> [usize; 2] {
        let m = &image.metadata;
        let native = crate::geometry::cropped_size(m.width, m.height, edits.geometry.crop);
        crate::geometry::fit_size(native, self.max_edge())
    }
}

fn color_name(space: OutputSpace) -> &'static str {
    match space {
        OutputSpace::Srgb => "sRGB",
        OutputSpace::DisplayP3 => "Display P3",
        OutputSpace::AdobeRgb => "Adobe RGB",
        OutputSpace::Rec2020 => "Rec. 2020",
        OutputSpace::LinearSrgb => "Linear sRGB",
    }
}

impl Editor {
    pub(super) fn export_controls(&mut self, ui: &mut egui::Ui) {
        let opts = &mut self.export_options;
        let previous = opts.space;
        egui::ComboBox::from_label("Export color")
            .selected_text(color_name(opts.space))
            .show_ui(ui, |ui| {
                for space in [
                    OutputSpace::Srgb,
                    OutputSpace::DisplayP3,
                    OutputSpace::AdobeRgb,
                    OutputSpace::Rec2020,
                    OutputSpace::LinearSrgb,
                ] {
                    ui.selectable_value(&mut opts.space, space, color_name(space));
                }
            });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut opts.limit, "Limit long edge")
                .on_hover_text("Keep the crop’s aspect ratio. Smaller photos stay at full size.");
            ui.add_enabled(
                opts.limit,
                egui::DragValue::new(&mut opts.long_edge)
                    .range(1..=usize::MAX)
                    .speed(10.)
                    .suffix(" px"),
            );
        });
        if let Some(image) = &self.image {
            let [w, h] = opts.dimensions(image, &self.edits);
            ui.label(egui::RichText::new(format!("Export size  {w} × {h} px")).color(ACCENT));
        }
        if previous != opts.space && self.warnings.enabled() {
            self.changed();
        }
    }

    pub(super) fn export_button(&mut self, ui: &mut egui::Ui) {
        let opts = self.export_options;
        let dimensions = self
            .image
            .as_ref()
            .map(|image| opts.dimensions(image, &self.edits));
        let label = match dimensions {
            Some([w, h]) if opts.limit => format!("Export {} px…", w.max(h)),
            _ => "Export…".into(),
        };
        let hint = dimensions.map_or_else(String::new, |[w, h]| {
            format!(
                "{w} × {h} px · {}\nExport in background · Ctrl/Cmd+E",
                color_name(opts.space)
            )
        });
        let (action, settings) = ui
            .add_enabled_ui(self.export_activity.is_none() && !self.dialog_open, |ui| {
                toolbar::split_button(ui, &label, &hint, "Export size and color")
            })
            .inner;
        if action.clicked() {
            self.export(ui.ctx());
        }
        // The color combo uses egui's shared popup state. Track its parent
        // independently so opening the color list keeps these controls alive.
        let mut open = settings.enabled() && (self.export_options_open ^ settings.clicked());
        egui::Popup::from_response(&action)
            .open_bool(&mut open)
            .gap(5.)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| {
                ui.set_min_width(250.);
                self.export_controls(ui);
            });
        self.export_options_open = open;
    }
}

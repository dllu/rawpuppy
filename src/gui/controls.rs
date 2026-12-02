//! Photo controls and coalesced parameter gestures.
use super::sliders::exposure_slider;
pub(super) use super::sliders::{TrackScale, angle_slider, parameter_slider, slider};
use super::*;
use crate::{
    config::Module,
    edits::{DetailEdits, ReconstructionPreset},
};

#[derive(Default)]
pub(super) struct Sidebar {
    pub(super) ai_open: bool,
    last_width: Option<f32>,
    resizing: bool,
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub(super) enum Section {
    Sensor,
    Framing,
    Light,
    Color,
    Tone,
    Retouch,
    Curve,
    Split,
    #[serde(skip)]
    Ai,
    Detail,
    #[serde(skip)]
    Output,
}
impl Section {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Framing => "Crop & geometry",
            Self::Light => "Light",
            Self::Color => "Color calibration",
            Self::Detail => "Detail",
            Self::Sensor => "Sensor",
            Self::Tone => "Tone mapping",
            Self::Curve => "Display curve",
            Self::Split => "Split toning",
            Self::Retouch => "Retouch",
            Self::Ai => "AI removal & corner fill",
            Self::Output => "Output & display",
        }
    }

    fn show(
        self,
        ui: &mut egui::Ui,
        edits: &Edits,
        body: impl FnOnce(&mut egui::Ui, bool),
    ) -> bool {
        let active = section_active(self, edits);
        egui::Frame::new()
            .fill(Color32::from_rgb(35, 38, 42))
            .stroke(egui::Stroke::new(1., Color32::from_rgb(49, 53, 59)))
            .corner_radius(PANEL_RADIUS)
            .inner_margin(egui::Margin::symmetric(12, 6))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                // Leave room for the disclosure arrow and the edit indicator even at large text sizes.
                let width = ui.available_width()
                    - ui.spacing().indent
                    - ui.spacing().button_padding.x
                    - 12.;
                let title = egui::WidgetText::from(egui::RichText::new(self.label()).strong())
                    .into_galley(
                        ui,
                        Some(egui::TextWrapMode::Wrap),
                        width.max(1.),
                        egui::TextStyle::Button,
                    );
                let response = egui::CollapsingHeader::new(title)
                    .default_open(matches!(self, Self::Light))
                    .show_unindented(ui, |ui| {
                        body(ui, active);
                        ui.add_space(4.);
                    });
                if active {
                    let center = Pos2::new(
                        ui.max_rect().right() - 4.,
                        response.header_response.rect.center().y,
                    );
                    ui.painter().circle_filled(center, 3., ACCENT);
                }
                response.body_returned.is_some()
            })
            .inner
    }
}

fn section_active(section: Section, edits: &Edits) -> bool {
    match section {
        Section::Light => {
            edits.scene.exposure != 0.
                || edits.scene.vignette != [0.; 2]
                || edits.scene.graduated.exposure != 0.
        }
        Section::Tone => edits.tone != Default::default(),
        Section::Curve => edits.display.curve != [[0., 0.], [1., 1.]],
        Section::Color => {
            !matches!(
                edits.scene.illuminant,
                crate::calibration::Illuminant::Camera | crate::calibration::Illuminant::Legacy
            ) || edits.scene.calibration != [1.; 3]
                || edits.scene.mixer != color::IDENTITY
        }
        Section::Framing => {
            edits.geometry != Default::default() || edits.lens.mode != LensMode::Off
        }
        Section::Detail => !edits.detail.is_default(),
        Section::Sensor => {
            edits.raw.hot_pixels
                || edits.raw.original_luma_percent > 0.
                || edits.raw.denoise_iso.is_some()
                || !edits.raw.reconstruction_preset.is_fast()
        }
        Section::Split => edits.display.split_strength > 0.,
        Section::Retouch => !edits.display.retouch.is_empty(),
        Section::Ai => !edits.display.synthesis.is_empty(),
        Section::Output => false,
    }
}

fn detail_sliders(ui: &mut egui::Ui, detail: &mut DetailEdits) {
    let previous = (detail.sharpen, detail.local_contrast);
    let old_radius = detail.sharpen_radius.unwrap_or(DetailEdits::DEFAULT_RADIUS);
    let mut radius = old_radius;
    slider(
        ui,
        &mut detail.sharpen,
        DetailEdits::SHARPEN,
        "Sharpen amount",
        "",
    );
    let radius_hint = if detail.filter_radius().is_none() {
        "Changing a detail setting upgrades this photo from the original fixed-radius filter."
    } else {
        "Gaussian radius in full-resolution pixels"
    };
    super::sliders::parameter_slider_with_reset(
        ui,
        &mut radius,
        DetailEdits::RADIUS,
        DetailEdits::RADIUS,
        "Sharpen radius",
        " px",
        TrackScale::Linear,
        Some(DetailEdits::DEFAULT_RADIUS),
    )
    .on_hover_text(radius_hint);
    slider(
        ui,
        &mut detail.local_contrast,
        DetailEdits::LOCAL_CONTRAST,
        "Local contrast",
        "",
    );
    if radius != old_radius || previous != (detail.sharpen, detail.local_contrast) {
        detail.sharpen_radius = Some(radius);
    }
}

fn shutter_speed(seconds: f64) -> String {
    let reciprocal = seconds.recip();
    if reciprocal >= 2. && (reciprocal - reciprocal.round()).abs() <= reciprocal * 0.005 {
        format!("1/{reciprocal:.0} s")
    } else {
        format!(
            "{} s",
            egui::emath::format_with_decimals_in_range(seconds, 0..=3)
        )
    }
}

fn file_information(ui: &mut egui::Ui, m: &crate::input::Metadata) {
    ui.add(egui::Label::new(egui::RichText::new(&m.model).heading().strong()).wrap())
        .on_hover_text(&m.model);
    let detail = |s: &str| egui::RichText::new(s).small().color(Color32::GRAY);
    ui.label(detail(&format!(
        "{} × {} · {:.1} MP",
        m.width,
        m.height,
        m.width as f64 * m.height as f64 / 1e6
    )));
    if let Some(name) = m.capture.lens_model().or(m.lens_model.as_deref()) {
        ui.add(egui::Label::new(detail(name)).wrap());
    }
    let mut exposure = Vec::new();
    if let Some(f) = m.capture.f_number().or_else(|| m.aperture.map(f64::from)) {
        exposure.push(format!(
            "f/{}",
            egui::emath::format_with_decimals_in_range(f, 0..=2)
        ));
    }
    if let Some(seconds) = m.capture.exposure_seconds() {
        exposure.push(shutter_speed(seconds));
    }
    if let Some(iso) = m.iso.or_else(|| m.capture.iso()) {
        exposure.push(format!("ISO {iso}"));
    }
    if !exposure.is_empty() {
        ui.label(detail(&exposure.join(" · ")));
    }
}

impl Editor {
    fn ai_fills_stale(&mut self) -> bool {
        if self.edits.display.synthesis.is_empty() {
            return false;
        }
        let key = (self.load_generation, self.generation);
        if let Some((load, generation, stale)) = self.ai_stale_cache
            && (load, generation) == key
        {
            return stale;
        }
        let color_revision = self.image.as_ref().map_or(0, |i| i.metadata.color_revision);
        let stale = crate::synthesis::recipe_hash(&self.edits).is_ok_and(|h| {
            self.edits
                .display
                .synthesis
                .iter()
                .any(|f| f.recipe_sha256 != h || f.source_color_revision != color_revision)
        });
        self.ai_stale_cache = Some((key.0, key.1, stale));
        stale
    }

    pub(super) fn controls(&mut self, ui: &mut egui::Ui) {
        let source_image = self.image.clone();
        let panel = egui::Panel::right("edits")
            .default_size(self.preferences.config.ui.sidebar_width)
            .min_size(300.)
            .max_size(720_f32.min(ui.available_width() * 0.6))
            .resizable(true)
            .frame(
                egui::Frame::new()
                    .fill(ui.visuals().panel_fill)
                    .inner_margin(12.),
            )
            .show(ui, |ui| {
                ui.add_space(4.);
                if let Some(image) = &self.image {
                    file_information(ui, &image.metadata);
                } else {
                    ui.label(egui::RichText::new("Develop").heading().strong());
                }
                if let Some(histogram) = &self.histogram {
                    histogram.show(ui);
                }
                if self.image.is_some() {
                    self.navigator_controls(ui);
                }
                ui.add_space(4.);
                let previous = self.edits.clone();
                let ctx_for_dialogs = ui.ctx().clone();
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 6.;
                    if self.image.is_some() {
                        self.edit_clipboard_buttons(ui);
                    }
                    ui.add_enabled_ui(
                        self.image.is_some() && !self.compare && self.busy.is_none(),
                        |ui| {
                            Section::Sensor.show(ui, &previous, |ui, _| {
                                ui.add_enabled_ui(
                                    source_image
                                        .as_ref()
                                        .is_some_and(|image| image.cfa.is_some()),
                                    |ui| {
                                        ui.label("AI joint demosaicing and denoising");
                                        ui.horizontal(|ui| {
                                            let preset = &mut self.edits.raw.reconstruction_preset;
                                            ui.selectable_value(preset, ReconstructionPreset::Fast, "Fast");
                                            ui.selectable_value(preset, ReconstructionPreset::Quality, "Quality")
                                                .on_hover_text("Slower reconstruction for fine detail and large prints.");
                                        });
                                        slider(ui, &mut self.edits.raw.original_luma_percent, 0. ..=100., "Original luma", "%")
                                            .on_hover_text("Blend in fine detail and grain from the original sensor luminance. AI reconstruction supplies the color.");
                                        let camera_iso = source_image
                                            .as_ref()
                                            .and_then(|image| image.metadata.iso);
                                        let mut manual = self.edits.raw.denoise_iso.is_some();
                                        if ui
                                            .checkbox(&mut manual, "Override denoising ISO")
                                            .changed()
                                        {
                                            self.edits.raw.denoise_iso =
                                                manual.then_some(camera_iso.unwrap_or(100));
                                        }
                                        if let Some(iso) = &mut self.edits.raw.denoise_iso {
                                            ui.add(
                                                egui::DragValue::new(iso)
                                                    .range(1..=u32::MAX)
                                                    .prefix("ISO "),
                                            );
                                        } else if let Some(iso) = camera_iso {
                                            ui.label(format!("Camera ISO {iso}"));
                                        } else {
                                            ui.label("ISO 100 (no camera ISO)");
                                        }
                                        ui.checkbox(
                                            &mut self.edits.raw.hot_pixels,
                                            "Correct hot pixels",
                                        );
                                    },
                                );
                                ui.add_enabled_ui(
                                    source_image.as_ref().is_some_and(|image| image.raw_integer),
                                    |ui| {
                                        ui.checkbox(
                                            &mut self.edits.raw.recover_highlights,
                                            "Recover clipped highlights",
                                        );
                                    },
                                );
                                self.module_defaults_button(ui, Module::Sensor);
                            });
                            Section::Framing.show(ui, &previous, |ui, _| self.framing_controls(ui));
                            Section::Light.show(ui, &previous, |ui, active| {
                                exposure_slider(ui, &mut self.edits.scene.exposure);
                                egui::CollapsingHeader::new("Vignetting").show_unindented(
                                    ui,
                                    |ui| {
                                        slider(
                                            ui,
                                            &mut self.edits.scene.vignette[0],
                                            -3.0..=3.0,
                                            "Vignette",
                                            " EV",
                                        );
                                        slider(
                                            ui,
                                            &mut self.edits.scene.vignette[1],
                                            -3.0..=3.0,
                                            "Vignette edge",
                                            " EV",
                                        );
                                    },
                                );
                                egui::CollapsingHeader::new("Graduated filter").show_unindented(
                                    ui,
                                    |ui| {
                                        slider(
                                            ui,
                                            &mut self.edits.scene.graduated.exposure,
                                            -4.0..=4.0,
                                            "Graduated ND",
                                            " EV",
                                        );
                                        if ui
                                            .selectable_label(
                                                self.tool == Tool::Graduated,
                                                "Draw graduated filter",
                                            )
                                            .clicked()
                                        {
                                            self.toggle_tool(Tool::Graduated);
                                        }
                                        if self.edits.scene.graduated.exposure != 0. {
                                            slider(
                                                ui,
                                                &mut self.edits.scene.graduated.angle,
                                                -180.0..=180.0,
                                                "Direction",
                                                "°",
                                            );
                                            slider(
                                                ui,
                                                &mut self.edits.scene.graduated.center[1],
                                                0.0..=1.0,
                                                "Position",
                                                "",
                                            );
                                            slider(
                                                ui,
                                                &mut self.edits.scene.graduated.width,
                                                0.01..=1.0,
                                                "Transition",
                                                "",
                                            );
                                        }
                                    },
                                );
                                ui.horizontal_wrapped(|ui| {
                                    self.module_defaults_button(ui, Module::Light);
                                    if active && ui.button("Reset").clicked() {
                                        let def = &self.preferences.config.defaults.light;
                                        self.edits.scene.exposure = def.exposure;
                                        self.edits.scene.vignette = def.vignette;
                                        self.edits.scene.graduated = Default::default();
                                    }
                                });
                            });
                            Section::Color.show(ui, &previous, |ui, active| {
                                self.calibration_controls(ui);
                                egui::CollapsingHeader::new("Channel mixer").show_unindented(
                                    ui,
                                    |ui| {
                                        for (label, row) in ["R", "G", "B"]
                                            .into_iter()
                                            .zip(&mut self.edits.scene.mixer)
                                        {
                                            ui.horizontal(|ui| {
                                                ui.label(label);
                                                for coefficient in row {
                                                    ui.add(
                                                        egui::DragValue::new(coefficient)
                                                            .speed(0.01)
                                                            .range(-3.0..=3.0),
                                                    );
                                                }
                                            });
                                        }
                                    },
                                );
                                if active && ui.button("Reset colour").clicked() {
                                    let default_scene = source_image
                                        .as_ref()
                                        .map_or_else(Edits::default, |i| Edits::for_image(i))
                                        .scene;
                                    self.edits.scene.illuminant = default_scene.illuminant;
                                    self.edits.scene.calibration = default_scene.calibration;
                                    self.edits.scene.mixer = default_scene.mixer;
                                    self.calibration_status = None;
                                }
                            });
                            Section::Tone.show(ui, &previous, |ui, _| {
                                self.tone_controls(ui);
                            });
                            Section::Retouch.show(ui, &previous, |ui, _| {
                                ui.horizontal(|ui| {
                                    for (tool, label) in
                                        [(Tool::Clone, "Clone"), (Tool::Heal, "Heal")]
                                    {
                                        if ui.selectable_label(self.tool == tool, label).clicked() {
                                            self.toggle_tool(tool);
                                        }
                                    }
                                });
                                slider(ui, &mut self.radius, 0.002..=0.15, "Brush size", "");
                                slider(ui, &mut self.feather, 0.0..=1.0, "Feather", "");
                                ui.label(format!("{} strokes", self.edits.display.retouch.len()));
                                if ui.button("Clear retouch").clicked() {
                                    self.edits.display.retouch.clear();
                                }
                            });
                            Section::Curve.show(ui, &previous, |ui, _| {
                                curve_editor(ui, &mut self.edits.display.curve);
                            });
                            Section::Split.show(ui, &previous, |ui, active| {
                                slider(
                                    ui,
                                    &mut self.edits.display.split_strength,
                                    0.0..=1.0,
                                    "Strength",
                                    "",
                                );
                                ui.horizontal(|ui| {
                                    ui.label("Shadows");
                                    ui.color_edit_button_rgb(&mut self.edits.display.shadows);
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Highlights");
                                    ui.color_edit_button_rgb(&mut self.edits.display.highlights);
                                });
                                if active && ui.button("Reset split toning").clicked() {
                                    let neutral = Edits::default().display;
                                    self.edits.display.split_strength = neutral.split_strength;
                                    self.edits.display.shadows = neutral.shadows;
                                    self.edits.display.highlights = neutral.highlights;
                                }
                            });
                            self.sidebar.ai_open = Section::Ai.show(ui, &previous, |ui, _| {
                                let stale = self.ai_fills_stale();
                                ui.add_enabled_ui(cfg!(feature = "moebius"), |ui| {
                                    if ui
                                        .selectable_label(self.tool == Tool::Mask, "Paint area")
                                        .clicked()
                                    {
                                        self.toggle_tool(Tool::Mask);
                                    }
                                    slider(ui, &mut self.radius, 0.002..=0.15, "Brush size", "");
                                    ui.horizontal(|ui| {
                                        ui.label("Sampling steps");
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.add(
                                                    egui::DragValue::new(&mut self.ai_steps)
                                                        .range(2..=50)
                                                        .speed(1.),
                                                );
                                            },
                                        );
                                    });
                                    ui.spacing_mut().slider_width = ui.available_width();
                                    ui.add(
                                        egui::Slider::new(&mut self.ai_steps, 2..=50)
                                            .show_value(false),
                                    );
                                    ui.horizontal(|ui| {
                                        ui.label("Seed");
                                        ui.add(egui::DragValue::new(&mut self.ai_seed));
                                    });
                                    if ui
                                        .add_enabled(
                                            !self.mask.is_empty(),
                                            egui::Button::new("Generate painted area"),
                                        )
                                        .clicked()
                                    {
                                        self.generate(false, false);
                                    }
                                    if ui.button("Fill geometric corners").clicked() {
                                        self.generate(true, false);
                                    }
                                    if stale {
                                        ui.label("Image processing changed; update the fills.");
                                    }
                                    if !self.edits.display.synthesis.is_empty()
                                        && ui
                                            .button(if stale {
                                                "Update generated fills"
                                            } else {
                                                "Regenerate fills"
                                            })
                                            .clicked()
                                    {
                                        self.generate(false, true);
                                    }
                                });
                                if !cfg!(feature = "moebius") {
                                    ui.label(
                                        egui::RichText::new(
                                            "AI generation is unavailable in this build.",
                                        )
                                        .small(),
                                    );
                                }
                                ui.label(format!(
                                    "{} generated layers",
                                    self.edits.display.synthesis.len()
                                ));
                                if ui.button("Clear selection").clicked() {
                                    self.mask.clear();
                                }
                                if ui.button("Clear generated fills").clicked() {
                                    self.edits.display.synthesis.clear();
                                }
                            });
                            Section::Detail.show(ui, &previous, |ui, active| {
                                detail_sliders(ui, &mut self.edits.detail);
                                ui.label(
                                    egui::RichText::new("View at 100% to judge fine detail.")
                                        .small()
                                        .color(Color32::GRAY),
                                );
                                ui.horizontal_wrapped(|ui| {
                                    self.module_defaults_button(ui, Module::Detail);
                                    if active && ui.button("Reset").clicked() {
                                        self.edits.detail = Default::default();
                                    }
                                });
                            });
                            Section::Output.show(ui, &previous, |ui, _| {
                                egui::ComboBox::from_label("Export color")
                                    .selected_text(format!("{:?}", self.space))
                                    .show_ui(ui, |ui| {
                                        for space in [
                                            OutputSpace::Srgb,
                                            OutputSpace::DisplayP3,
                                            OutputSpace::AdobeRgb,
                                            OutputSpace::Rec2020,
                                            OutputSpace::LinearSrgb,
                                        ] {
                                            ui.selectable_value(
                                                &mut self.space,
                                                space,
                                                format!("{space:?}"),
                                            );
                                        }
                                    });
                                if ui
                                    .add_enabled(
                                        self.hdr_white_scale.is_none() && !self.dialog_open,
                                        egui::Button::new("Choose display profile…"),
                                    )
                                    .clicked()
                                {
                                    self.choose_display_profile(&ctx_for_dialogs);
                                }
                                if self.profile.is_some()
                                    && ui.button("Use automatic display colour").clicked()
                                {
                                    self.profile = None;
                                }
                                let display_label = self.display_resolved.label.as_str();
                                let display_label = if self.hdr_requested
                                    && self.hdr_white_scale.is_none()
                                    && self.profile.is_none()
                                {
                                    "Automatic: SDR surface (HDR unavailable)"
                                } else {
                                    display_label
                                };
                                #[cfg(target_os = "linux")]
                                let display_label = if self
                                    .wayland_surface
                                    .as_ref()
                                    .is_some_and(|surface| surface.tagged())
                                {
                                    if self.hdr_requested {
                                        "Automatic: managed sRGB (HDR unavailable)"
                                    } else {
                                        "Automatic: compositor-managed sRGB surface"
                                    }
                                } else {
                                    display_label
                                };
                                ui.label(
                                    egui::RichText::new(display_label)
                                        .small()
                                        .color(Color32::GRAY),
                                );
                            });
                            ui.add_space(4.);
                            if ui
                                .add(
                                    egui::Button::new("Reset all edits")
                                        .min_size(Vec2::new(ui.available_width(), 0.)),
                                )
                                .on_hover_text("Restore this photo’s default edits")
                                .clicked()
                            {
                                self.edits =
                                    source_image.as_ref().map_or_else(Edits::default, |i| {
                                        self.preferences.config.defaults.for_image(i)
                                    });
                                self.sync_framing_aspect();
                            }
                        },
                    );
                });
                if previous.lens != self.edits.lens
                    && let (Some(camera), Some(image)) = (self.edits.geometry.camera, &source_image)
                {
                    let m = &image.metadata;
                    let frame = crate::lens::Correction::compile(
                        m.lens_profile.as_ref(),
                        &self.edits.lens,
                        m.width,
                        m.height,
                    )
                    .map_or(1., |c| c.frame_scale);
                    if let Some(fov) =
                        crate::perspective::camera_fov(camera, m.width, m.height, frame)
                            .filter(|f| *f < 175.)
                    {
                        self.edits.geometry.field_of_view = fov;
                    }
                }
                if previous != self.edits {
                    if let Some(image) = &source_image {
                        self.framing.follow_full_crop(image, &previous, &mut self.edits);
                    }
                    if ui.input(|i| i.pointer.primary_down()) {
                        self.history.begin_gesture(previous);
                        self.changed();
                    } else {
                        self.remember(previous);
                    }
                }
                if !ui.input(|i| i.pointer.primary_down()) && !self.framing.dragging() {
                    self.finish_edit_gesture();
                }
            });
        let width = panel.response.rect.width();
        if ui.input(|i| i.pointer.primary_down())
            && self
                .sidebar
                .last_width
                .is_some_and(|last| (width - last).abs() > 0.5)
        {
            self.sidebar.resizing = true;
        }
        if self.sidebar.resizing && !ui.input(|i| i.pointer.primary_down()) {
            self.sidebar.resizing = false;
            let mut config = self.preferences.config.clone();
            config.ui.sidebar_width = width.clamp(300., 720.);
            if let Err(error) = self.preferences.save(config) {
                self.error = Some(format!("{error:#}"));
            }
        }
        self.sidebar.last_width = Some(width);
    }
}

//! Photo controls and coalesced parameter gestures.
pub(super) use super::sliders::{TrackScale, angle_slider, parameter_slider, slider};
use super::sliders::{exposure_slider, linear_slider};
use super::*;
use crate::config::Module;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum SidebarTab {
    #[default]
    All,
    Develop,
    Geometry,
    Retouch,
}

impl SidebarTab {
    fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Develop => "Develop",
            Self::Geometry => "Geometry",
            Self::Retouch => "Retouch",
        }
    }

    fn includes(self, section: Section) -> bool {
        match self {
            Self::All => true,
            Self::Develop => matches!(
                section,
                Section::Light | Section::Tone | Section::Color | Section::Detail | Section::Split
            ),
            Self::Geometry => matches!(section, Section::Framing),
            Self::Retouch => matches!(
                section,
                Section::Retouch | Section::Ai | Section::Sensor | Section::Output
            ),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Section {
    Framing,
    Light,
    Color,
    Detail,
    Sensor,
    Tone,
    Split,
    Retouch,
    Ai,
    Output,
}
impl Section {
    fn label(self) -> &'static str {
        match self {
            Self::Framing => "Crop & geometry",
            Self::Light => "Light",
            Self::Color => "Color calibration",
            Self::Detail => "Detail",
            Self::Sensor => "Sensor",
            Self::Tone => "Tone mapping",
            Self::Split => "Split toning",
            Self::Retouch => "Retouch",
            Self::Ai => "AI removal & corner fill",
            Self::Output => "Output & display",
        }
    }
}

#[derive(Default)]
pub(super) struct Sidebar {
    tab: SidebarTab,
    heights: [Option<f32>; 10],
    overrides: [Option<bool>; 10],
    open: [bool; 10],
    last_width: Option<f32>,
    resizing: bool,
}
impl Sidebar {
    pub(super) fn reset_measurements(&mut self) {
        self.heights = [None; 10];
        self.last_width = None;
        self.resizing = false;
    }

    pub(super) fn shows_ai(&self) -> bool {
        self.tab.includes(Section::Ai) && self.open[Section::Ai as usize]
    }

    pub(super) fn ensure_section_visible(&mut self, section: Section) {
        if !self.tab.includes(section) {
            self.tab = match section {
                Section::Framing => SidebarTab::Geometry,
                Section::Retouch | Section::Ai | Section::Sensor | Section::Output => {
                    SidebarTab::Retouch
                }
                _ => SidebarTab::Develop,
            };
        }
    }

    fn plan(&mut self, height: f32, font_size: f32, expand: bool, framing: bool) {
        let scale = font_size / 18.;
        let estimated = [650., 230., 360., 200., 260., 310., 180., 280., 480., 250.];
        // Reserve all headers plus the reset button, including spacing and margins.
        let mut remaining = height - (10. * (font_size + 20.) + font_size + 22.);
        self.open =
            std::array::from_fn(|i| self.overrides[i].unwrap_or(i == Section::Light as usize));
        if framing || self.tab == SidebarTab::Geometry {
            self.open[Section::Framing as usize] = true;
        }
        if self.tab == SidebarTab::Retouch && self.overrides[Section::Retouch as usize].is_none() {
            self.open[Section::Retouch as usize] = true;
        }
        for (i, estimate) in estimated.iter().enumerate() {
            if self.open[i] {
                remaining -= self.heights[i].unwrap_or(estimate * scale);
            }
        }
        if expand {
            for section in [
                Section::Tone,
                Section::Color,
                Section::Detail,
                Section::Sensor,
                Section::Framing,
                Section::Split,
                Section::Retouch,
                Section::Ai,
                Section::Output,
            ] {
                let i = section as usize;
                let height = self.heights[i].unwrap_or(estimated[i] * scale);
                if !self.open[i] && self.overrides[i].is_none() && height + 8. <= remaining {
                    self.open[i] = true;
                    remaining -= height;
                }
            }
        }
    }

    fn show<R>(
        &mut self,
        section: Section,
        active: bool,
        ui: &mut egui::Ui,
        body: impl FnOnce(&mut egui::Ui) -> R,
    ) -> Option<egui::CollapsingResponse<R>> {
        if !self.tab.includes(section) {
            return None;
        }
        let i = section as usize;
        let card = egui::Frame::new()
            .fill(Color32::from_rgb(35, 38, 42))
            .stroke(egui::Stroke::new(
                1.,
                if self.open[i] {
                    Color32::from_rgb(48, 52, 58)
                } else {
                    Color32::from_rgb(40, 43, 48)
                },
            ))
            .corner_radius(6.)
            .inner_margin(egui::Margin::symmetric(10, 7));
        let response = card
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                let title = egui::RichText::new(section.label()).strong();
                let response = egui::CollapsingHeader::new(title)
                    .id_salt(section.label())
                    .open(Some(self.open[i]))
                    .show(ui, |ui| {
                        ui.add_space(4.);
                        body(ui)
                    });
                if active {
                    let dot_pos = Pos2::new(
                        ui.max_rect().right() - 6.,
                        response.header_response.rect.center().y,
                    );
                    ui.painter().circle_filled(dot_pos, 3.5, ACCENT);
                }
                if response.header_response.clicked() {
                    self.overrides[i] = Some(!self.open[i]);
                    ui.ctx().request_repaint();
                }
                if response.fully_open()
                    && let Some(body) = &response.body_response
                {
                    self.heights[i] = Some(body.rect.height() + ui.spacing().item_spacing.y + 16.);
                }
                response
            })
            .inner;
        Some(response)
    }
}

fn section_active(section: Section, edits: &Edits) -> bool {
    let neutral = Edits::default();
    match section {
        Section::Light => {
            edits.scene.exposure != 0.
                || edits.scene.vignette != [0.; 2]
                || edits.scene.graduated.exposure != 0.
        }
        Section::Tone => edits.tone != neutral.tone || edits.display.curve != neutral.display.curve,
        Section::Color => {
            !matches!(
                edits.scene.illuminant,
                crate::calibration::Illuminant::Camera | crate::calibration::Illuminant::Legacy
            ) || edits.scene.calibration != [1.; 3]
                || edits.scene.mixer != neutral.scene.mixer
        }
        Section::Framing => edits.geometry != neutral.geometry || edits.lens.mode != LensMode::Off,
        Section::Detail => !edits.detail.is_default(),
        Section::Sensor => edits.raw.hot_pixels || edits.raw.denoise_iso.is_some(),
        Section::Split => edits.display.split_strength > 0.,
        Section::Retouch => !edits.display.retouch.is_empty(),
        Section::Ai => !edits.display.synthesis.is_empty(),
        Section::Output => false,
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
        let mut sidebar = std::mem::take(&mut self.sidebar);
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
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(&image.metadata.model)
                                .heading()
                                .strong(),
                        )
                        .wrap(),
                    )
                    .on_hover_text(&image.metadata.model);
                    ui.label(
                        egui::RichText::new(format!(
                            "{} × {} · {:.1} MP",
                            image.metadata.width,
                            image.metadata.height,
                            image.metadata.width as f64 * image.metadata.height as f64 / 1e6
                        ))
                        .small()
                        .color(Color32::GRAY),
                    );
                } else {
                    ui.label(egui::RichText::new("Develop").heading().strong());
                }
                if let Some(histogram) = &self.histogram {
                    histogram.show(ui);
                }
                if self.image.is_some() {
                    self.navigator_controls(ui);
                }
                ui.add_space(2.);
                // Streamlined workspace filter tabs to keep the sidebar uncluttered.
                egui::Frame::new()
                    .fill(Color32::from_rgb(23, 25, 28))
                    .corner_radius(6.)
                    .inner_margin(egui::Margin::symmetric(4, 3))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.;
                            for tab in [
                                SidebarTab::All,
                                SidebarTab::Develop,
                                SidebarTab::Geometry,
                                SidebarTab::Retouch,
                            ] {
                                if ui
                                    .selectable_label(sidebar.tab == tab, tab.label())
                                    .clicked()
                                {
                                    sidebar.tab = tab;
                                }
                            }
                        });
                    });
                ui.add_space(4.);
                let previous = self.edits.clone();
                sidebar.plan(
                    ui.available_height(),
                    self.preferences.config.ui.font_size,
                    self.preferences.config.ui.expand_sections,
                    self.framing.panel_open,
                );
                let active_light = section_active(Section::Light, &self.edits);
                let active_tone = section_active(Section::Tone, &self.edits);
                let active_color = section_active(Section::Color, &self.edits);
                let active_framing = section_active(Section::Framing, &self.edits);
                let active_detail = section_active(Section::Detail, &self.edits);
                let active_sensor = section_active(Section::Sensor, &self.edits);
                let active_split = section_active(Section::Split, &self.edits);
                let active_retouch = section_active(Section::Retouch, &self.edits);
                let active_ai = section_active(Section::Ai, &self.edits);
                let ctx_for_dialogs = ui.ctx().clone();
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 8.;
                    ui.add_enabled_ui(
                        self.image.is_some() && !self.compare && self.busy.is_none(),
                        |ui| {
                            sidebar.show(Section::Light, active_light, ui, |ui| {
                                exposure_slider(ui, &mut self.edits.scene.exposure);
                                egui::CollapsingHeader::new("Vignetting").show(ui, |ui| {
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
                                });
                                egui::CollapsingHeader::new("Graduated filter")
                                    .default_open(self.tool == Tool::Graduated)
                                    .show(ui, |ui| {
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
                                    });
                                ui.horizontal_wrapped(|ui| {
                                    self.module_defaults_button(ui, Module::Light);
                                    if active_light && ui.small_button("Reset").clicked() {
                                        let def = &self.preferences.config.defaults.light;
                                        self.edits.scene.exposure = def.exposure;
                                        self.edits.scene.vignette = def.vignette;
                                        self.edits.scene.graduated = Default::default();
                                    }
                                });
                            });
                            sidebar.show(Section::Tone, active_tone, ui, |ui| {
                                self.tone_controls(ui);
                            });
                            sidebar.show(Section::Color, active_color, ui, |ui| {
                                self.calibration_controls(ui);
                                egui::CollapsingHeader::new("Channel mixer").show(ui, |ui| {
                                    for (label, row) in
                                        ["R", "G", "B"].into_iter().zip(&mut self.edits.scene.mixer)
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
                                });
                                if active_color && ui.small_button("Reset colour").clicked() {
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
                            let framing_panel =
                                sidebar.show(Section::Framing, active_framing, ui, |ui| {
                                    self.framing_controls(ui);
                                    egui::CollapsingHeader::new("Camera lens corrections").show(
                                        ui,
                                        |ui| {
                                            if let Some(name) = source_image
                                                .as_ref()
                                                .and_then(|i| i.metadata.lens_model.as_ref())
                                            {
                                                ui.label(
                                                    egui::RichText::new(name)
                                                        .small()
                                                        .color(Color32::GRAY),
                                                );
                                            }
                                            let profile = source_image
                                                .as_ref()
                                                .and_then(|i| i.metadata.lens_profile.as_ref());
                                            let available = profile.is_some_and(|p| {
                                                p.distortion.is_some()
                                                    || p.vignette.is_some()
                                                    || p.has_chromatic_aberration()
                                            });
                                            let mut enabled = self.edits.lens.mode != LensMode::Off;
                                            if ui
                                                .add_enabled(
                                                    available,
                                                    egui::Checkbox::new(
                                                        &mut enabled,
                                                        "Camera lens corrections",
                                                    ),
                                                )
                                                .changed()
                                            {
                                                self.edits.lens = if enabled {
                                                    LensEdits {
                                                        mode: LensMode::EmbeddedV1,
                                                        distortion: profile.is_some_and(|p| {
                                                            p.distortion.is_some()
                                                        }),
                                                        vignette: profile
                                                            .is_some_and(|p| p.vignette.is_some()),
                                                        chromatic_aberration: profile.is_some_and(
                                                            |p| p.has_chromatic_aberration(),
                                                        ),
                                                        auto_frame: true,
                                                    }
                                                } else {
                                                    LensEdits::default()
                                                };
                                            }
                                            if enabled {
                                                ui.horizontal(|ui| {
                                                    ui.add_enabled(
                                                        profile.is_some_and(|p| {
                                                            p.distortion.is_some()
                                                        }),
                                                        egui::Checkbox::new(
                                                            &mut self.edits.lens.distortion,
                                                            "Distortion",
                                                        ),
                                                    );
                                                    ui.add_enabled(
                                                        profile
                                                            .is_some_and(|p| p.vignette.is_some()),
                                                        egui::Checkbox::new(
                                                            &mut self.edits.lens.vignette,
                                                            "Vignetting",
                                                        ),
                                                    );
                                                });
                                                ui.add_enabled(
                                                    profile.is_some_and(|p| {
                                                        p.has_chromatic_aberration()
                                                    }),
                                                    egui::Checkbox::new(
                                                        &mut self.edits.lens.chromatic_aberration,
                                                        "Chromatic aberration",
                                                    ),
                                                );
                                                ui.checkbox(
                                                    &mut self.edits.lens.auto_frame,
                                                    "Avoid camera correction gaps",
                                                );
                                            }
                                            if let Some(error) =
                                                source_image.as_ref().and_then(|i| {
                                                    i.metadata.lens_profile_error.as_ref()
                                                })
                                            {
                                                ui.label(
                                                    egui::RichText::new(
                                                        "Camera correction data unavailable",
                                                    )
                                                    .small(),
                                                )
                                                .on_hover_text(error);
                                            }
                                        },
                                    );
                                    egui::CollapsingHeader::new("Advanced geometry").show(
                                        ui,
                                        |ui| {
                                            linear_slider(
                                                ui,
                                                &mut self.edits.geometry.pitch,
                                                -65.0..=65.0,
                                                -84.99..=84.99,
                                                "Vertical",
                                                "°",
                                            );
                                            linear_slider(
                                                ui,
                                                &mut self.edits.geometry.yaw,
                                                -65.0..=65.0,
                                                -84.99..=84.99,
                                                "Horizontal",
                                                "°",
                                            );
                                            linear_slider(
                                                ui,
                                                &mut self.edits.geometry.field_of_view,
                                                10.0..=120.0,
                                                0.01..=174.99,
                                                "Field of view",
                                                "°",
                                            );
                                            linear_slider(
                                                ui,
                                                &mut self.edits.geometry.scale,
                                                0.5..=3.0,
                                                0.01..=32.,
                                                "Scale",
                                                "×",
                                            );
                                            slider(
                                                ui,
                                                &mut self.edits.geometry.shift[0],
                                                -1.0..=1.0,
                                                "Shift X",
                                                "",
                                            );
                                            slider(
                                                ui,
                                                &mut self.edits.geometry.shift[1],
                                                -1.0..=1.0,
                                                "Shift Y",
                                                "",
                                            );
                                            slider(
                                                ui,
                                                &mut self.edits.geometry.distortion[0],
                                                -0.5..=0.5,
                                                "Distortion",
                                                "",
                                            );
                                            slider(
                                                ui,
                                                &mut self.edits.geometry.distortion[1],
                                                -0.5..=0.5,
                                                "Distortion edge",
                                                "",
                                            );
                                            slider(
                                                ui,
                                                &mut self.edits.geometry.chromatic_aberration[0],
                                                -0.02..=0.02,
                                                "Red fringe",
                                                "",
                                            );
                                            slider(
                                                ui,
                                                &mut self.edits.geometry.chromatic_aberration[1],
                                                -0.02..=0.02,
                                                "Blue fringe",
                                                "",
                                            );
                                            #[cfg(feature = "sam3")]
                                            ui.checkbox(
                                                &mut self.perspective_mask,
                                                "Architecture mask (SAM 3)",
                                            );
                                        },
                                    );
                                });
                            if let Some(framing_panel) = framing_panel
                                && framing_panel.header_response.clicked()
                            {
                                self.framing.panel_open = false;
                            }
                            sidebar.show(Section::Detail, active_detail, ui, |ui| {
                                slider(ui, &mut self.edits.detail.sharpen, 0. ..=1., "Sharpen", "");
                                slider(
                                    ui,
                                    &mut self.edits.detail.local_contrast,
                                    0. ..=1.,
                                    "Local contrast",
                                    "",
                                );
                                ui.label(
                                    egui::RichText::new("View at 100% to judge fine detail.")
                                        .small()
                                        .color(Color32::GRAY),
                                );
                                ui.horizontal_wrapped(|ui| {
                                    self.module_defaults_button(ui, Module::Detail);
                                    if active_detail && ui.small_button("Reset").clicked() {
                                        self.edits.detail = Default::default();
                                    }
                                });
                            });
                            sidebar.show(Section::Sensor, active_sensor, ui, |ui| {
                                ui.add_enabled_ui(
                                    source_image
                                        .as_ref()
                                        .is_some_and(|image| image.cfa.is_some()),
                                    |ui| {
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
                            sidebar.show(Section::Split, active_split, ui, |ui| {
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
                                if active_split && ui.small_button("Reset split toning").clicked() {
                                    let neutral = Edits::default().display;
                                    self.edits.display.split_strength = neutral.split_strength;
                                    self.edits.display.shadows = neutral.shadows;
                                    self.edits.display.highlights = neutral.highlights;
                                }
                            });
                            sidebar.show(Section::Retouch, active_retouch, ui, |ui| {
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
                                if ui.small_button("Clear retouch").clicked() {
                                    self.edits.display.retouch.clear();
                                }
                            });
                            sidebar.show(Section::Ai, active_ai, ui, |ui| {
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
                                if ui.small_button("Clear selection").clicked() {
                                    self.mask.clear();
                                }
                                if ui.small_button("Clear generated fills").clicked() {
                                    self.edits.display.synthesis.clear();
                                }
                            });
                            sidebar.show(Section::Output, false, ui, |ui| {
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
                                    && ui.small_button("Use automatic display colour").clicked()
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
                            if ui.small_button("Reset all edits").clicked() {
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
        if sidebar
            .last_width
            .is_some_and(|last| (width - last).abs() > 0.5)
        {
            sidebar.heights = [None; 10];
        }
        if ui.input(|i| i.pointer.primary_down())
            && sidebar
                .last_width
                .is_some_and(|last| (width - last).abs() > 0.5)
        {
            sidebar.resizing = true;
        }
        if sidebar.resizing && !ui.input(|i| i.pointer.primary_down()) {
            sidebar.resizing = false;
            let mut config = self.preferences.config.clone();
            config.ui.sidebar_width = width.clamp(300., 720.);
            if let Err(error) = self.preferences.save(config) {
                self.error = Some(format!("{error:#}"));
            }
        }
        sidebar.last_width = Some(width);
        self.sidebar = sidebar;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn height_budget_expands_sections_and_keeps_manual_choices() {
        let mut sidebar = Sidebar::default();
        sidebar.plan(600., 18., true, false);
        assert!(sidebar.open[Section::Light as usize]);
        assert!(!sidebar.open[Section::Color as usize]);
        let compact = sidebar.open.iter().filter(|v| **v).count();
        sidebar.plan(1800., 18., true, false);
        assert!(sidebar.open[Section::Color as usize]);
        assert!(sidebar.open[Section::Detail as usize]);
        assert!(sidebar.open.iter().filter(|v| **v).count() > compact);
        sidebar.overrides[Section::Color as usize] = Some(false);
        sidebar.overrides[Section::Sensor as usize] = Some(true);
        sidebar.plan(2400., 18., true, false);
        assert!(!sidebar.open[Section::Color as usize]);
        sidebar.plan(600., 18., true, false);
        assert!(sidebar.open[Section::Sensor as usize]);
        sidebar.plan(2400., 18., false, true);
        assert!(sidebar.open[Section::Framing as usize]);
        assert!(!sidebar.open[Section::Detail as usize]);
    }
}

//! Main document toolbar and status bar.
use super::*;

impl Editor {
    pub(super) fn toolbar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        egui::Panel::top("toolbar")
            .min_size(52.)
            .frame(
                egui::Frame::new()
                    .fill(ui.visuals().panel_fill)
                    .stroke(egui::Stroke::new(1., Color32::from_rgb(42, 45, 50)))
                    .inner_margin(egui::Margin::symmetric(14, 9)),
            )
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        egui::RichText::new("rawpuppy")
                            .size(20.)
                            .strong()
                            .color(ACCENT),
                    );
                    ui.add_space(10.);
                    if ui
                        .add_enabled(!self.dialog_open, egui::Button::new("Open…"))
                        .on_hover_text("Open a photograph · Ctrl/Cmd+O")
                        .clicked()
                    {
                        self.choose_photo(&ctx);
                    }
                    let has_photo = self.image.is_some();
                    let loading = matches!(self.busy, Some(Busy::Load(_)));
                    ui.add_enabled_ui(has_photo && !loading, |ui| {
                        let save_hint = if self.autosave.failed {
                            "Autosave failed — click to retry · Ctrl/Cmd+S"
                        } else if self.dirty() {
                            "Edits save automatically · click to save now (Ctrl/Cmd+S)"
                        } else {
                            "All edits saved · Ctrl/Cmd+S"
                        };
                        if ui
                            .add_enabled(self.busy.is_none(), egui::Button::new("Save edits"))
                            .on_hover_text(save_hint)
                            .clicked()
                        {
                            self.save();
                        }
                        if ui
                            .add_enabled(
                                self.export_activity.is_none() && !self.dialog_open,
                                egui::Button::new("Export…"),
                            )
                            .on_hover_text(
                                "Export in background without blocking editing · Ctrl/Cmd+E",
                            )
                            .clicked()
                        {
                            self.export(&ctx);
                        }
                        ui.separator();
                        ui.add_enabled_ui(self.busy.is_none(), |ui| {
                            if ui
                                .add_enabled(self.history.can_undo(), egui::Button::new("Undo"))
                                .on_hover_text("Undo · Ctrl/Cmd+Z")
                                .clicked()
                            {
                                self.undo();
                            }
                            if ui
                                .add_enabled(self.history.can_redo(), egui::Button::new("Redo"))
                                .on_hover_text("Redo · Ctrl/Cmd+Shift+Z")
                                .clicked()
                            {
                                self.redo();
                            }
                        });
                    });
                    if ui.button("Preferences…").clicked() {
                        self.preferences.draft = self.preferences.config.ui.clone();
                        self.preferences.open = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add_space(8.);
                        if let Some(path) = &self.path {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(
                                        path.file_name().unwrap_or_default().to_string_lossy(),
                                    )
                                    .color(Color32::from_rgb(205, 210, 218)),
                                )
                                .truncate(),
                            );
                        }
                        if has_photo && !loading {
                            let (dot_color, tip) = if self.autosave.failed {
                                (Color32::from_rgb(230, 95, 85), "Autosave failed")
                            } else if self.autosave.in_flight.is_some() {
                                (ACCENT, "Saving sidecar…")
                            } else if self.dirty() {
                                (ACCENT.gamma_multiply(0.75), "Unsaved changes (autosaving)")
                            } else {
                                (Color32::from_rgb(100, 175, 115), "Sidecar saved")
                            };
                            let (dot_rect, dot_resp) =
                                ui.allocate_exact_size(Vec2::splat(10.), egui::Sense::hover());
                            ui.painter()
                                .circle_filled(dot_rect.center(), 3.5, dot_color);
                            dot_resp.on_hover_text(tip);
                        }
                        if let Some(export) = &self.export_activity {
                            ui.add_space(8.);
                            egui::Frame::new()
                                .fill(Color32::from_rgb(44, 38, 34))
                                .stroke(egui::Stroke::new(1., ACCENT.gamma_multiply(0.5)))
                                .corner_radius(5.)
                                .inner_margin(egui::Margin::symmetric(8, 3))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spinner();
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Exporting {}",
                                                export.filename
                                            ))
                                            .small()
                                            .color(ACCENT),
                                        );
                                    });
                                });
                        }
                    });
                });
            });
        egui::Panel::bottom("status")
            .exact_size((self.preferences.config.ui.font_size * 0.85 + 14.).max(32.))
            .frame(
                egui::Frame::new()
                    .fill(ui.visuals().panel_fill)
                    .stroke(egui::Stroke::new(1., Color32::from_rgb(40, 43, 48)))
                    .inner_margin(egui::Margin::symmetric(0, 0)),
            )
            .show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.add_space(14.);
                    if self.has_visible_activity() {
                        let fraction = self
                            .busy_activity
                            .as_ref()
                            .map(|t| t.fraction)
                            .or_else(|| {
                                self.reconstruction_progress.map(|[done, total]| {
                                    (total > 0).then(|| done as f32 / total as f32)
                                })
                            })
                            .or_else(|| self.export_activity.as_ref().map(|e| e.fraction))
                            .unwrap_or(None);
                        let (bar_rect, _) =
                            ui.allocate_exact_size(Vec2::new(72., 6.), egui::Sense::hover());
                        activity::progress_bar(ui, bar_rect, fraction, 3.);
                        ui.add_space(6.);
                    }
                    let shortcuts =
                        "C crop  ·  S straighten  ·  G grid  ·  B compare  ·  F fit  ·  1 100%";
                    let help_width = ui
                        .painter()
                        .layout_no_wrap(
                            shortcuts.into(),
                            egui::TextStyle::Small.resolve(ui.style()),
                            Color32::GRAY,
                        )
                        .size()
                        .x;
                    let show_help = ui.available_width() > help_width + 380.;
                    let status_width =
                        ui.available_width() - if show_help { help_width + 30. } else { 12. };
                    let status_text = if self.busy.is_none()
                        && self.texture.is_none()
                        && self.hdr_texture.is_none()
                        && self.preview_flight.is_some()
                    {
                        "Rendering preview…"
                    } else {
                        self.status.as_str()
                    };
                    let status_color = if self.has_visible_activity() {
                        Color32::from_rgb(215, 220, 226)
                    } else {
                        Color32::GRAY
                    };
                    ui.allocate_ui_with_layout(
                        Vec2::new(status_width.max(1.), ui.available_height()),
                        egui::Layout::left_to_right(egui::Align::Center),
                        |ui| {
                            ui.set_min_width(status_width.max(1.));
                            ui.set_max_width(status_width.max(1.));
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(status_text).small().color(status_color),
                                )
                                .truncate(),
                            );
                        },
                    );
                    if show_help {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.add_space(14.);
                            ui.label(egui::RichText::new(shortcuts).small().color(Color32::GRAY));
                        });
                    }
                });
            });
    }
}

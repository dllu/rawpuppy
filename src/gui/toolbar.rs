//! Main document toolbar and status bar.
use super::*;

impl Editor {
    pub(super) fn workspace(&mut self, ui: &mut egui::Ui) {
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
                        self.export_button(ui);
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
                                .corner_radius(PANEL_RADIUS)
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
        let mut footer = egui::Panel::bottom("status")
            .exact_size((self.preferences.config.ui.font_size * 0.85 + 14.).max(32.))
            .frame(
                egui::Frame::new()
                    .fill(ui.visuals().panel_fill)
                    .stroke(egui::Stroke::new(1., Color32::from_rgb(40, 43, 48)))
                    .inner_margin(egui::Margin::symmetric(14, 0)),
            )
            .show(ui, |ui| {
                ui.new_child(egui::UiBuilder::new().max_rect(ui.max_rect()))
            })
            .inner;
        self.controls(ui);
        self.canvas(ui);
        self.status_bar(&mut footer);
    }

    fn status_bar(&self, ui: &mut egui::Ui) {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if let Some(readout) = &self.readout {
                let triplet = |[r, g, b]: [f32; 3]| format!("{r:.3} {g:.3} {b:.3}");
                let raw = readout.raw.map(triplet).unwrap_or_else(|| "—".into());
                let post = triplet(readout.post);
                let values = format!("Raw RGB  {raw}     Post RGB  {post}");
                ui.label(egui::RichText::new(values).monospace().small());
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                if self.has_visible_activity() {
                    let fraction = self
                        .busy_activity
                        .as_ref()
                        .map(|t| t.fraction)
                        .or_else(|| {
                            self.reconstruction_progress
                                .map(crate::corpus::Progress::fraction)
                        })
                        .or_else(|| self.export_activity.as_ref().map(|e| e.fraction))
                        .unwrap_or(None);
                    let (bar_rect, _) =
                        ui.allocate_exact_size(Vec2::new(72., 6.), egui::Sense::hover());
                    activity::progress_bar(ui, bar_rect, fraction, 3.);
                    ui.add_space(6.);
                }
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
                ui.add(
                    egui::Label::new(egui::RichText::new(status_text).small().color(status_color))
                        .truncate(),
                );
            });
        });
    }
}

/// A primary action with an adjacent button for its options.
pub(super) fn split_button(
    ui: &mut egui::Ui,
    label: &str,
    action_hint: &str,
    select_hint: &str,
) -> (egui::Response, egui::Response) {
    let label = egui::WidgetText::from(label).into_galley(
        ui,
        Some(egui::TextWrapMode::Extend),
        f32::INFINITY,
        egui::TextStyle::Button,
    );
    let height = ui.spacing().interact_size.y;
    let width = label.size().x + 2. * ui.spacing().button_padding.x + 1. + height;
    ui.allocate_ui_with_layout(
        Vec2::new(width, height),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 1.;
            let left = egui::CornerRadius {
                ne: 0,
                se: 0,
                ..egui::CornerRadius::same(CONTROL_RADIUS)
            };
            let right = egui::CornerRadius {
                nw: 0,
                sw: 0,
                ..egui::CornerRadius::same(CONTROL_RADIUS)
            };
            let action = ui
                .add(egui::Button::new(label).corner_radius(left))
                .on_hover_text(action_hint);
            let arrow = ui
                .add(
                    egui::Button::new("")
                        .min_size(Vec2::splat(height))
                        .corner_radius(right),
                )
                .on_hover_text(select_hint);
            arrow.widget_info(|| {
                egui::WidgetInfo::labeled(egui::WidgetType::Button, arrow.enabled(), select_hint)
            });
            let icon = Rect::from_center_size(arrow.rect.center(), Vec2::new(10., 6.));
            ui.painter().add(egui::Shape::convex_polygon(
                vec![icon.left_top(), icon.right_top(), icon.center_bottom()],
                ui.style().interact(&arrow).fg_stroke.color,
                egui::Stroke::NONE,
            ));
            (action, arrow)
        },
    )
    .inner
}

//! Non-blocking progress state and animated loading indicators.
use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// Progress update emitted out-of-band by background workers.
#[derive(Clone, Debug)]
pub(super) struct ProgressUpdate {
    pub scope: ErrorScope,
    pub stage: String,
    pub fraction: Option<f32>,
}

/// Active long-running foreground task (decoding, perspective, AI fill, calibration, etc.).
pub(super) struct TaskActivity {
    pub scope: ErrorScope,
    pub title: String,
    pub stage: String,
    pub fraction: Option<f32>,
    pub started: Instant,
    pub cancel: Option<Arc<AtomicBool>>,
}

impl TaskActivity {
    pub(super) fn new(
        scope: ErrorScope,
        title: impl Into<String>,
        stage: impl Into<String>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Self {
        Self {
            scope,
            title: title.into(),
            stage: stage.into(),
            fraction: None,
            started: Instant::now(),
            cancel,
        }
    }

    pub(super) fn elapsed_secs(&self) -> f32 {
        self.started.elapsed().as_secs_f32()
    }
}

/// Independent non-blocking export task running on the dedicated export lane.
pub(super) struct ExportActivity {
    pub id: u64,
    pub filename: String,
    pub stage: String,
    pub fraction: Option<f32>,
    pub started: Instant,
}

impl ExportActivity {
    pub(super) fn new(id: u64, path: &std::path::Path) -> Self {
        let filename = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        Self {
            id,
            filename,
            stage: "Rendering full resolution…".into(),
            fraction: Some(0.1),
            started: Instant::now(),
        }
    }

    pub(super) fn elapsed_secs(&self) -> f32 {
        self.started.elapsed().as_secs_f32()
    }
}

/// Tracks an in-flight preview render so slow renders display a smooth loading indicator
/// without flickering on fast GPU frames.
pub(super) struct PreviewFlight {
    pub started: Instant,
    pub refining: bool,
}

impl PreviewFlight {
    /// Delay before showing the preview progress indicator, avoiding flicker on fast renders.
    const SHOW_DELAY_MS: u128 = 120;

    pub(super) fn visible(&self) -> bool {
        self.started.elapsed().as_millis() >= Self::SHOW_DELAY_MS
    }

    pub(super) fn remaining_delay(&self) -> Option<std::time::Duration> {
        let elapsed = self.started.elapsed().as_millis();
        if elapsed < Self::SHOW_DELAY_MS {
            Some(std::time::Duration::from_millis(
                (Self::SHOW_DELAY_MS - elapsed) as u64,
            ))
        } else {
            None
        }
    }
}

/// Draw a sleek determinate or animated indeterminate progress bar.
/// Requests continuous repaints while indeterminate.
pub(super) fn progress_bar(
    ui: &mut egui::Ui,
    rect: Rect,
    fraction: Option<f32>,
    corner_radius: f32,
) {
    let painter = ui.painter();
    let track_color = Color32::from_rgba_unmultiplied(255, 255, 255, 22);
    painter.rect_filled(rect, corner_radius, track_color);

    let width = rect.width().max(1.);
    if let Some(fraction) = fraction {
        let clamped = fraction.clamp(0., 1.);
        let fill_w = (width * clamped).max(if clamped > 0. { corner_radius * 2. } else { 0. });
        if fill_w > 0. {
            let fill = Rect::from_min_size(rect.min, Vec2::new(fill_w.min(width), rect.height()));
            painter.rect_filled(fill, corner_radius, ACCENT);
        }
    } else {
        // Smooth sinusoidal glide for indeterminate progress.
        let time = ui.ctx().input(|i| i.time);
        let cycle = (time * 1.15) % 1.0;
        let eased = 0.5 - 0.5 * (cycle * std::f64::consts::TAU).cos();
        let bar_fraction = 0.28_f32;
        let travel = 1.0 - bar_fraction;
        let start = (eased as f32) * travel;
        let fill = Rect::from_min_size(
            Pos2::new(rect.left() + start * width, rect.top()),
            Vec2::new(bar_fraction * width, rect.height()),
        );
        painter.rect_filled(fill, corner_radius, ACCENT);
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(16));
    }
}

/// Format elapsed duration concisely once an operation takes noticeable time.
pub(super) fn format_elapsed(seconds: f32) -> Option<String> {
    if seconds >= 0.8 {
        Some(format!("{seconds:.1} s"))
    } else {
        None
    }
}

/// Lay out actions and metrics first so a long message only uses the space left over.
fn progress_row(
    ui: &mut egui::Ui,
    message: impl FnOnce(&mut egui::Ui),
    trailing: impl FnOnce(&mut egui::Ui),
) {
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            trailing(ui);
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), message);
        });
    });
}

fn progress_detail(ui: &mut egui::Ui, stage: &str, seconds: f32, fraction: Option<f32>) {
    progress_row(
        ui,
        |ui| {
            ui.add(egui::Label::new(egui::RichText::new(stage).small()).truncate());
        },
        |ui| {
            if let Some(elapsed) = format_elapsed(seconds) {
                ui.label(egui::RichText::new(elapsed).small().color(Color32::GRAY));
            }
            if let Some(fraction) = fraction {
                let percent = fraction.clamp(0., 1.) * 100.;
                ui.label(
                    egui::RichText::new(format!("{percent:.0}%"))
                        .small()
                        .color(ACCENT),
                );
            }
        },
    );
}

fn centered_progress_card(
    ui: &mut egui::Ui,
    area: Rect,
    title: &str,
    filename: Option<&str>,
    stage: &str,
    seconds: f32,
    fraction: Option<f32>,
) {
    egui::Area::new(egui::Id::new("canvas-progress-card"))
        .order(egui::Order::Foreground)
        .fixed_pos(area.center())
        .pivot(egui::Align2::CENTER_CENTER)
        .show(ui.ctx(), |ui| {
            let frame = egui::Frame::new()
                .fill(Color32::from_rgb(33, 36, 40))
                .stroke(egui::Stroke::new(1., Color32::from_rgb(60, 64, 70)))
                .corner_radius(PANEL_RADIUS)
                .inner_margin(egui::Margin::symmetric(18, 12))
                .shadow(egui::Shadow {
                    offset: [0, 8],
                    blur: 24,
                    spread: 0,
                    color: Color32::from_black_alpha(120),
                });
            frame.show(ui, |ui| {
                ui.set_width((area.width() - frame.total_margin().sum().x).clamp(1., 420.));
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.add(egui::Label::new(egui::RichText::new(title).strong()).wrap());
                });
                if let Some(filename) = filename {
                    let mut job = egui::text::LayoutJob::simple(
                        filename.to_owned(),
                        egui::TextStyle::Monospace.resolve(ui.style()),
                        Color32::from_rgb(205, 210, 218),
                        ui.available_width(),
                    );
                    job.wrap.break_anywhere = true;
                    ui.add(egui::Label::new(job).wrap());
                }
                progress_detail(ui, stage, seconds, None);
                let (bar, _) = ui
                    .allocate_exact_size(Vec2::new(ui.available_width(), 5.), egui::Sense::hover());
                progress_bar(ui, bar, fraction, 2.5);
            });
        });
}

impl Editor {
    /// Whether any visible background activity should animate in the UI.
    pub(super) fn has_visible_activity(&self) -> bool {
        self.busy.is_some()
            || self.export_activity.is_some()
            || self.reconstruction_progress.is_some()
            || self
                .preview_flight
                .as_ref()
                .is_some_and(PreviewFlight::visible)
    }

    /// Slim animated strip pinned along the top edge of the canvas area.
    pub(super) fn canvas_activity_strip(&self, ui: &mut egui::Ui, area: Rect) {
        let fraction = if let Some(task) = &self.busy_activity {
            Some(task.fraction)
        } else if let Some(progress) = self.reconstruction_progress {
            Some(progress.fraction())
        } else if self
            .preview_flight
            .as_ref()
            .is_some_and(PreviewFlight::visible)
        {
            Some(None)
        } else {
            self.export_activity.as_ref().map(|export| export.fraction)
        };

        if let Some(fraction) = fraction {
            // Pin edge-to-edge along the very top of the central panel (above inner margin).
            let outer = area.expand(14.);
            let bar = Rect::from_min_size(outer.min, Vec2::new(outer.width(), 3.));
            progress_bar(ui, bar, fraction, 0.);
        } else if let Some(delay) = self
            .preview_flight
            .as_ref()
            .and_then(PreviewFlight::remaining_delay)
        {
            // Schedule one wake-up so a slow preview transitions smoothly into the loading bar.
            ui.ctx().request_repaint_after(delay);
        }
    }

    /// Centered card displayed while decoding / opening a photograph.
    pub(super) fn loading_photo_overlay(&self, ui: &mut egui::Ui, area: Rect) {
        let Some(task) = &self.busy_activity else {
            return;
        };
        if !matches!(task.scope, ErrorScope::Load(_)) {
            return;
        }
        // Softly dim the canvas behind the loading card.
        ui.painter()
            .rect_filled(area, 0., Color32::from_rgba_unmultiplied(16, 18, 20, 175));

        centered_progress_card(
            ui,
            area,
            "Opening photograph",
            (!task.title.is_empty()).then_some(task.title.as_str()),
            &task.stage,
            task.elapsed_secs(),
            task.fraction,
        );
    }

    /// Floating non-obtrusive activity pills over the canvas for slow operations,
    /// Joint AI tile preparation, background exports, and slow preview refinement.
    pub(super) fn canvas_activity_overlays(&mut self, ui: &mut egui::Ui, area: Rect) {
        // 1. Blocking / document-mutating task (Perspective, AutoCrop, Calibrate, AgxLevels, Generate)
        let mut cancel_requested = false;
        if let Some(task) = &self.busy_activity
            && !matches!(task.scope, ErrorScope::Load(_))
        {
            let pos = Pos2::new(area.center().x, area.top() + 14.);
            egui::Area::new(egui::Id::new("task-progress-pill"))
                .order(egui::Order::Foreground)
                .fixed_pos(pos)
                .pivot(egui::Align2::CENTER_TOP)
                .show(ui.ctx(), |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(32, 35, 39, 242))
                        .stroke(egui::Stroke::new(1., ACCENT.gamma_multiply(0.55)))
                        .corner_radius(PANEL_RADIUS)
                        .inner_margin(egui::Margin::symmetric(14, 10))
                        .shadow(egui::Shadow {
                            offset: [0, 4],
                            blur: 16,
                            spread: 0,
                            color: Color32::from_black_alpha(100),
                        })
                        .show(ui, |ui| {
                            ui.set_width((area.width() - 32.).clamp(1., 420.));
                            ui.vertical(|ui| {
                                progress_row(
                                    ui,
                                    |ui| {
                                        ui.spinner();
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(&task.title).strong(),
                                            )
                                            .truncate(),
                                        );
                                    },
                                    |ui| {
                                        if task.cancel.is_some() && ui.button("Cancel").clicked() {
                                            cancel_requested = true;
                                        }
                                    },
                                );
                                progress_detail(
                                    ui,
                                    &task.stage,
                                    task.elapsed_secs(),
                                    task.fraction,
                                );
                                ui.add_space(5.);
                                let (bar_rect, _) = ui.allocate_exact_size(
                                    Vec2::new(ui.available_width(), 5.),
                                    egui::Sense::hover(),
                                );
                                progress_bar(ui, bar_rect, task.fraction, 2.5);
                            });
                        });
                });
        }
        if cancel_requested {
            self.cancel_busy_task();
        }

        // 2. AI reconstruction tile progress.
        if let Some(progress) = self.reconstruction_progress {
            let pos = Pos2::new(area.right() - 14., area.top() + 14.);
            let fraction = progress.fraction();
            egui::Area::new(egui::Id::new("joint-ai-progress-pill"))
                .order(egui::Order::Foreground)
                .fixed_pos(pos)
                .pivot(egui::Align2::RIGHT_TOP)
                .show(ui.ctx(), |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(32, 35, 39, 238))
                        .stroke(egui::Stroke::new(1., Color32::from_rgb(66, 70, 78)))
                        .corner_radius(PANEL_RADIUS)
                        .inner_margin(egui::Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.set_width(230.);
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    let text = match progress {
                                        crate::corpus::Progress::Retrying(backend) => {
                                            format!("Invalid reconstruction pixels. Retrying on {backend}…")
                                        }
                                        crate::corpus::Progress::Installing => {
                                            "Preparing RAW processing…".into()
                                        }
                                        crate::corpus::Progress::Tiles([_, 0]) => {
                                            "Preparing AI reconstruction…".into()
                                        }
                                        crate::corpus::Progress::Tiles([done, total]) => format!(
                                            "{:?} reconstruction · {done}/{total}",
                                            self.edits.raw.reconstruction_preset
                                        ),
                                    };
                                    ui.label(egui::RichText::new(text).small().strong());
                                });
                                ui.add_space(4.);
                                let (bar_rect, _) = ui.allocate_exact_size(
                                    Vec2::new(ui.available_width(), 4.),
                                    egui::Sense::hover(),
                                );
                                progress_bar(ui, bar_rect, fraction, 2.);
                            });
                        });
                });
        } else if self.busy_activity.is_none()
            && let Some(flight) = &self.preview_flight
            && flight.visible()
        {
            // 3. Initial render (no texture yet): centered card over empty canvas;
            // subsequent renders: subtle top-right pill that never obscures the photo.
            if self.texture.is_none() && self.hdr_texture.is_none() {
                centered_progress_card(
                    ui,
                    area,
                    "Rendering preview",
                    None,
                    "Preparing compute pipeline…",
                    flight.started.elapsed().as_secs_f32(),
                    None,
                );
            } else {
                let pos = Pos2::new(area.right() - 14., area.top() + 14.);
                egui::Area::new(egui::Id::new("preview-working-pill"))
                    .order(egui::Order::Foreground)
                    .fixed_pos(pos)
                    .pivot(egui::Align2::RIGHT_TOP)
                    .show(ui.ctx(), |ui| {
                        egui::Frame::new()
                            .fill(Color32::from_rgba_unmultiplied(30, 33, 37, 225))
                            .stroke(egui::Stroke::new(1., Color32::from_rgb(58, 62, 68)))
                            .corner_radius(PANEL_RADIUS)
                            .inner_margin(egui::Margin::symmetric(10, 6))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    let label = if flight.refining {
                                        "Refining preview…"
                                    } else {
                                        "Updating preview…"
                                    };
                                    ui.label(
                                        egui::RichText::new(label)
                                            .small()
                                            .color(Color32::from_rgb(205, 210, 218)),
                                    );
                                });
                            });
                    });
            }
        }

        // 4. Non-blocking background export progress pill (bottom-right of canvas)
        if let Some(export) = &self.export_activity {
            let pos = Pos2::new(area.right() - 14., area.bottom() - 14.);
            egui::Area::new(egui::Id::new("export-progress-pill"))
                .order(egui::Order::Foreground)
                .fixed_pos(pos)
                .pivot(egui::Align2::RIGHT_BOTTOM)
                .show(ui.ctx(), |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(32, 35, 39, 240))
                        .stroke(egui::Stroke::new(1., ACCENT.gamma_multiply(0.5)))
                        .corner_radius(PANEL_RADIUS)
                        .inner_margin(egui::Margin::symmetric(12, 8))
                        .shadow(egui::Shadow {
                            offset: [0, 4],
                            blur: 14,
                            spread: 0,
                            color: Color32::from_black_alpha(90),
                        })
                        .show(ui, |ui| {
                            ui.set_width(270.);
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(format!(
                                                "Exporting {}",
                                                export.filename
                                            ))
                                            .small()
                                            .strong(),
                                        )
                                        .truncate(),
                                    );
                                });
                                ui.add_space(3.);
                                progress_detail(ui, &export.stage, export.elapsed_secs(), None);
                                ui.add_space(4.);
                                let (bar_rect, _) = ui.allocate_exact_size(
                                    Vec2::new(ui.available_width(), 4.),
                                    egui::Sense::hover(),
                                );
                                progress_bar(ui, bar_rect, export.fraction, 2.);
                            });
                        });
                });
        }
    }

    pub(super) fn cancel_busy_task(&mut self) {
        if let Some(task) = self.busy_activity.take() {
            if let Some(cancel) = task.cancel {
                cancel.store(true, Ordering::Release);
            }
            self.busy = None;
            self.cancelled_op = Some(task.scope);
            self.status = "Operation cancelled".into();
        }
    }
}

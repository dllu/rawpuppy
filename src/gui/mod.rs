//! Native single-photo editor. Photo I/O and rendering never run on the UI thread.
use crate::{
    color::{self, OutputSpace},
    display,
    edits::{Edits, LensEdits, LensMode, Retouch, RetouchMode, ToneMapper},
    export,
    input::SensorImage,
    render::{Backend, Renderer},
    sidecar,
};
use anyhow::{Result, ensure};
use eframe::egui::{self, Color32, Pos2, Rect, Vec2};
use raw_window_handle::HasWindowHandle;
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool, mpsc},
    time::Instant,
};

const ACCENT: Color32 = Color32::from_rgb(225, 150, 100);

const CONTROL_RADIUS: u8 = 5;
const PANEL_RADIUS: u8 = 8;

mod activity;
mod adjustments;
mod agx;
mod autosave;
mod calibration;
mod canvas;
mod clipboard;
mod controls;
mod curve;
mod detail;
mod display_state;
mod document;
mod framing;
mod history;
mod inspection;
mod navigator;
mod output;
mod preferences;
mod scopes;
mod sliders;
#[cfg(test)]
mod tests;
mod toolbar;
mod tools;
mod worker;
#[cfg(test)]
use canvas::primary_stroke;
use canvas::{BrushStroke, Tool};
use curve::curve_editor;
#[cfg(test)]
use worker::worker;
use worker::{Busy, ErrorScope, PreviewPixels, Reply, Work, export_worker, worker_with_progress};
#[cfg(debug_assertions)]
mod probe;
use history::History;
use inspection::{Inspection, Sampling, ViewOptions, Warnings};
use output::ExportOptions;
use scopes::{Scope, Scopes};

enum Pending {
    Close,
    Open(PathBuf),
}

enum DialogResult {
    OpenPhoto(Option<PathBuf>),
    ExportPhoto {
        original: PathBuf,
        image: Arc<SensorImage>,
        edits: Box<Edits>,
        options: ExportOptions,
        destination: Option<PathBuf>,
    },
    DisplayProfile(Option<PathBuf>),
}

pub fn run(
    input: Option<PathBuf>,
    profile: Option<PathBuf>,
    backend: Backend,
    hdr: bool,
) -> Result<()> {
    ensure!(
        !hdr || profile.is_none(),
        "HDR preview uses Automatic display colour; remove --display-profile"
    );
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440., 960.])
            .with_min_inner_size([800., 550.]),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: eframe::WgpuConfiguration {
            prefer_extended_linear_hdr: hdr,
            ..Default::default()
        },
        ..Default::default()
    };
    eframe::run_native(
        "Rawpuppy",
        options,
        Box::new(move |cc| Ok(Box::new(Editor::new(cc, input, profile, backend, hdr)))),
    )
    .map_err(|e| anyhow::anyhow!("Opening native editor: {e}"))
}

struct Editor {
    preferences: preferences::Preferences,
    sidebar: controls::Sidebar,
    clipboard: clipboard::EditClipboard,
    #[cfg(debug_assertions)]
    probe: Option<probe::Probe>,
    #[cfg(any(debug_assertions, test))]
    probe_photo_rect: Option<Rect>,
    tx: mpsc::Sender<Work>,
    save_tx: mpsc::Sender<Work>,
    export_tx: mpsc::Sender<Work>,
    progress_rx: mpsc::Receiver<activity::ProgressUpdate>,
    dialog_tx: mpsc::Sender<DialogResult>,
    dialog_rx: mpsc::Receiver<DialogResult>,
    dialog_open: bool,
    worker_cancel: Arc<AtomicBool>,
    autosave: autosave::Autosave,
    rx: mpsc::Receiver<Reply>,
    image: Option<Arc<SensorImage>>,
    path: Option<PathBuf>,
    edits: Edits,
    saved: Edits,
    history: History,
    texture: Option<egui::TextureHandle>,
    checkerboard: Option<egui::TextureHandle>,
    hdr_texture: Option<Arc<display::hdr::Texture>>,
    presentation: Option<eframe::egui_wgpu::RenderState>,
    hdr_requested: bool,
    hdr_white_scale: Option<f32>,
    inspection: Option<Box<Inspection>>,
    scope: Scope,
    warnings: Warnings,
    warning_texture: Option<egui::TextureHandle>,
    readout: Option<inspection::Readout>,
    generation: u64,
    min_preview_generation: u64,
    displayed_generation: u64,
    preview_requests: VecDeque<(u64, bool)>,
    preview_flight: Option<activity::PreviewFlight>,
    last_interaction: f64,
    refine_due: Option<f64>,
    load_generation: u64,
    export_generation: u64,
    preview_pending: bool,
    busy: Option<Busy>,
    busy_activity: Option<activity::TaskActivity>,
    cancelled_op: Option<ErrorScope>,
    export_activity: Option<activity::ExportActivity>,
    reconstruction_progress: Option<crate::corpus::Progress>,
    ai_stale_cache: Option<(u64, u64, bool)>,
    status: String,
    error: Option<String>,
    profile: Option<PathBuf>,
    display_tx: mpsc::Sender<display::Request>,
    display_rx: mpsc::Receiver<(display::Request, Result<display::Resolved, String>)>,
    display_request: Option<display::Request>,
    display_polled: Instant,
    display_resolved: display::Resolved,
    #[cfg(target_os = "macos")]
    surface_encoding: Option<bool>,
    #[cfg(target_os = "macos")]
    present_managed: bool,
    #[cfg(target_os = "linux")]
    wayland_surface: Option<display::WaylandSurface>,
    #[cfg(target_os = "linux")]
    wayland_surface_checked: bool,
    export_options: ExportOptions,
    export_options_open: bool,
    zoom: f32,
    center: [f32; 2],
    viewport: [f32; 4],
    texture_region: [f32; 4],
    preview_size: [usize; 2],
    compare: bool,
    framing: framing::Framing,
    tool: Tool,
    clone_source: Option<[f32; 2]>,
    radius: f32,
    feather: f32,
    pending: Option<Pending>,
    close_after_save: bool,
    stroke_recorded: bool,
    brush_stroke: BrushStroke,
    brush_offset: [f32; 2],
    fit_scale: f32,
    actual_pixels_pending: bool,
    navigator: navigator::Navigator,
    mask: Vec<crate::synthesis::MaskDab>,
    ai_steps: usize,
    ai_seed: i64,
    perspective_status: Option<String>,
    perspective_mask: bool,
    adjustment_drag: Option<[[f32; 2]; 2]>,
    calibration_box: Option<[[f32; 2]; 2]>,
    calibration_status: Option<String>,
}

impl Editor {
    pub(super) fn new(
        cc: &eframe::CreationContext<'_>,
        input: Option<PathBuf>,
        profile: Option<PathBuf>,
        backend: Backend,
        hdr_requested: bool,
    ) -> Self {
        let (preferences, config_error) = preferences::Preferences::load();
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = Color32::from_rgb(29, 31, 34);
        visuals.window_fill = Color32::from_rgb(35, 37, 40);
        visuals.extreme_bg_color = Color32::from_rgb(20, 22, 24);
        visuals.window_corner_radius = egui::CornerRadius::same(PANEL_RADIUS);
        visuals.menu_corner_radius = egui::CornerRadius::same(PANEL_RADIUS);
        visuals.selection.bg_fill = ACCENT.gamma_multiply(0.4);
        visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(49, 53, 59);
        visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(62, 67, 74);
        visuals.widgets.active.bg_fill = ACCENT.gamma_multiply(0.6);
        // Selectable buttons omit the idle frame; a hover border would otherwise
        // add layout space. Use fill/text feedback with identical metrics.
        for widget in [
            &mut visuals.widgets.noninteractive,
            &mut visuals.widgets.inactive,
            &mut visuals.widgets.hovered,
            &mut visuals.widgets.active,
            &mut visuals.widgets.open,
        ] {
            widget.corner_radius = egui::CornerRadius::same(CONTROL_RADIUS);
            widget.bg_stroke.width = 0.;
            widget.expansion = 0.;
        }
        cc.egui_ctx.set_visuals(visuals);
        preferences::apply_style(&cc.egui_ctx, &preferences.config.ui);
        let (tx, work_rx) = mpsc::channel();
        let (reply_tx, rx) = mpsc::channel();
        let (progress_tx, progress_rx) = mpsc::channel();
        let (dialog_tx, dialog_rx) = mpsc::channel();
        let (display_tx, display_work_rx) = mpsc::channel::<display::Request>();
        let (display_reply_tx, display_rx) = mpsc::channel();
        let display_ctx = cc.egui_ctx.clone();
        std::thread::Builder::new()
            .name("display-profile-worker".into())
            .spawn(move || {
                while let Ok(mut request) = display_work_rx.recv() {
                    while let Ok(next) = display_work_rx.try_recv() {
                        request = next;
                    }
                    let result = display::discover(&request).map_err(|e| e.to_string());
                    if display_reply_tx.send((request, result)).is_err() {
                        break;
                    }
                    display_ctx.request_repaint();
                }
            })
            .expect("Starting display profile worker");
        let ctx = cc.egui_ctx.clone();
        let (save_tx, save_rx) = mpsc::channel();
        let save_reply = reply_tx.clone();
        let save_ctx = ctx.clone();
        std::thread::Builder::new()
            .name("sidecar-writer".into())
            .spawn(move || autosave::save_worker(save_rx, save_reply, save_ctx))
            .expect("Starting sidecar writer");
        let (export_tx, export_rx) = mpsc::channel();
        let export_reply = reply_tx.clone();
        let export_progress = progress_tx.clone();
        let export_ctx = ctx.clone();
        std::thread::Builder::new()
            .name("photo-export-worker".into())
            .spawn(move || {
                export_worker(
                    export_rx,
                    export_reply,
                    export_progress,
                    export_ctx,
                    backend,
                )
            })
            .expect("Starting photo export worker");
        let worker_cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel_ref = worker_cancel.clone();
        std::thread::Builder::new()
            .name("photo-worker".into())
            .spawn(move || {
                worker_with_progress(
                    work_rx,
                    reply_tx,
                    Some(progress_tx),
                    Some(worker_cancel_ref),
                    ctx,
                    backend,
                )
            })
            .expect("Starting photo worker");
        let mut app = Self {
            preferences,
            sidebar: controls::Sidebar::default(),
            clipboard: Default::default(),
            #[cfg(debug_assertions)]
            probe: probe::Probe::from_env(),
            #[cfg(any(debug_assertions, test))]
            probe_photo_rect: None,
            tx,
            save_tx,
            export_tx,
            progress_rx,
            dialog_tx,
            dialog_rx,
            dialog_open: false,
            worker_cancel,
            autosave: Default::default(),
            rx,
            image: None,
            path: None,
            edits: Edits::default(),
            saved: Edits::default(),
            history: History::default(),
            texture: None,
            checkerboard: None,
            hdr_texture: None,
            presentation: cc.wgpu_render_state.clone(),
            hdr_requested,
            hdr_white_scale: cc
                .wgpu_render_state
                .as_ref()
                .filter(|state| {
                    state.target_format == eframe::wgpu::TextureFormat::Rgba16Float
                        && state.target_color_space
                            == eframe::wgpu::SurfaceColorSpace::ExtendedSrgbLinear
                })
                .map(|_| 1.),
            inspection: None,
            scope: Scope::default(),
            warnings: Warnings::default(),
            warning_texture: None,
            readout: None,
            generation: 0,
            min_preview_generation: 0,
            displayed_generation: 0,
            preview_requests: VecDeque::new(),
            preview_flight: None,
            last_interaction: -10.,
            refine_due: None,
            load_generation: 0,
            export_generation: 0,
            preview_pending: false,
            busy: None,
            busy_activity: None,
            cancelled_op: None,
            export_activity: None,
            reconstruction_progress: None,
            ai_stale_cache: None,
            status: "Open a photograph to begin".into(),
            error: config_error,
            profile,
            display_tx,
            display_rx,
            display_request: None,
            display_polled: Instant::now(),
            display_resolved: display::Resolved::default(),
            #[cfg(target_os = "macos")]
            surface_encoding: None,
            #[cfg(target_os = "macos")]
            present_managed: true,
            #[cfg(target_os = "linux")]
            wayland_surface: None,
            #[cfg(target_os = "linux")]
            wayland_surface_checked: false,
            export_options: ExportOptions::default(),
            export_options_open: false,
            zoom: 1.,
            center: [0.5; 2],
            viewport: [0., 0., 1., 1.],
            texture_region: [0., 0., 1., 1.],
            preview_size: [1200, 900],
            compare: false,
            framing: framing::Framing::default(),
            tool: Tool::View,
            clone_source: None,
            radius: 0.025,
            feather: 0.6,
            pending: None,
            close_after_save: false,
            stroke_recorded: false,
            brush_stroke: BrushStroke::default(),
            brush_offset: [0.; 2],
            fit_scale: 1.,
            actual_pixels_pending: false,
            navigator: Default::default(),
            mask: vec![],
            ai_steps: 20,
            ai_seed: 0,
            perspective_status: None,
            perspective_mask: true,
            adjustment_drag: None,
            calibration_box: None,
            calibration_status: None,
        };
        if let Some(path) = input {
            app.open(path);
        }
        app
    }
    pub(super) fn dirty(&self) -> bool {
        self.edits != self.saved
    }
}
impl eframe::App for Editor {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll(&ctx);
        self.poll_edit_clipboard(&ctx);
        if self.autosave.closing {
            return;
        }
        self.refresh_display(frame, &ctx);
        #[cfg(debug_assertions)]
        if let Some(probe) = &mut self.probe
            && let Err(error) = probe.tick(
                &ctx,
                self.presentation.as_ref(),
                self.hdr_white_scale,
                self.probe_photo_rect,
                self.texture.is_some() || self.hdr_texture.is_some(),
            )
        {
            self.error = Some(error.to_string());
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        let dropped = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .next()
        });
        if let Some(path) = dropped {
            self.request_open(path);
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::O)) {
            self.choose_photo(&ctx);
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::S)) {
            self.save();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::E)) {
            self.export(&ctx);
        }
        if !ctx.text_edit_focused() && self.clipboard.picker.is_none() {
            if ctx.input_mut(|i| {
                i.consume_key(
                    egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                    egui::Key::Z,
                )
            }) {
                self.redo();
            } else if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Z)) {
                self.undo();
            }
        }
        self.canvas_shortcuts(ui);
        if ctx.input(|i| i.viewport().close_requested()) {
            self.request_close(&ctx);
        }
        self.workspace(ui);
        self.preferences_window(&ctx);
        self.edit_clipboard_picker(&ctx);
        self.autosave_tick(&ctx);
        if self.close_after_save
            && matches!(self.pending, Some(Pending::Close))
            && let Some(export) = &self.export_activity
        {
            let modal = egui::Modal::new(egui::Id::new("finish-export")).show(&ctx, |ui| {
                ui.set_max_width(360.);
                ui.heading("Finishing export before closing");
                ui.add(egui::Label::new(&export.filename).truncate());
                ui.label(&export.stage);
                if let Some(fraction) = export.fraction {
                    ui.add(egui::ProgressBar::new(fraction));
                }
                ui.button("Keep editing").clicked()
            });
            if modal.inner || modal.should_close() {
                self.cancel_pending();
            }
        }
        if let Some(message) = self.error.clone() {
            egui::Window::new("Could not complete operation")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(&ctx, |ui| {
                    ui.set_max_width(500.);
                    ui.label(message);
                    if ui.button("Dismiss").clicked() {
                        self.error = None;
                    }
                });
        }
        if self.pending.is_some() && !self.close_after_save {
            egui::Window::new("Save your edits?")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(&ctx, |ui| {
                    ui.label("This photograph has unsaved changes.");
                    ui.horizontal(|ui| {
                        if ui.button("Save").clicked() {
                            self.close_after_save = true;
                            self.save();
                        }
                        if ui.button("Discard").clicked() {
                            self.saved = self.edits.clone();
                            self.perform_pending(&ctx);
                        }
                        if ui.button("Cancel").clicked() {
                            self.cancel_pending();
                        }
                    });
                });
        }
    }
}

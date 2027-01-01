//! Document actions, history integration and replies scoped to the current photo.
use super::*;
use std::sync::atomic::Ordering;

impl Editor {
    pub(super) fn send(&mut self, work: Work) {
        let saving = matches!(work, Work::Save { .. });
        let exporting = matches!(work, Work::Export { .. });
        let tx = if saving {
            &self.save_tx
        } else if exporting {
            &self.export_tx
        } else {
            &self.tx
        };
        if tx.send(work).is_err() {
            self.error = Some(
                if saving {
                    "Sidecar writer stopped"
                } else if exporting {
                    "Export worker stopped"
                } else {
                    "Photo worker stopped"
                }
                .into(),
            );
            if exporting {
                self.export_activity = None;
            } else {
                self.busy = None;
                self.busy_activity = None;
            }
            if saving {
                self.autosave.in_flight = None;
                self.autosave.failed = true;
                self.close_after_save = false;
            }
        }
    }

    pub(super) fn start_busy(
        &mut self,
        busy: Busy,
        scope: ErrorScope,
        title: impl Into<String>,
        stage: impl Into<String>,
        cancellable: bool,
    ) {
        let stage = stage.into();
        self.worker_cancel.store(false, Ordering::Release);
        self.cancelled_op = None;
        self.busy = Some(busy);
        self.status = stage.clone();
        self.busy_activity = Some(activity::TaskActivity::new(
            scope,
            title,
            stage,
            cancellable.then(|| self.worker_cancel.clone()),
        ));
    }

    pub(super) fn open(&mut self, path: PathBuf) {
        self.clipboard.picker = None;
        self.set_tool(Tool::View);
        self.set_compare(false);
        self.load_generation = self.load_generation.wrapping_add(1);
        self.generation = self.generation.wrapping_add(1);
        self.min_preview_generation = self.generation;
        self.displayed_generation = 0;
        self.preview_requests.clear();
        self.preview_flight = None;
        self.refine_due = None;
        self.reconstruction_progress = None;
        self.start_busy(
            Busy::Load(self.load_generation),
            ErrorScope::Load(self.load_generation),
            path.file_name().unwrap_or_default().to_string_lossy(),
            "Decoding photograph…",
            false,
        );
        self.send(Work::Open {
            id: self.load_generation,
            path,
            defaults: self.preferences.config.defaults.clone(),
        });
    }
    pub(super) fn request_open(&mut self, path: PathBuf) {
        self.finish_edit_gesture();
        if self.dirty() || self.autosave.in_flight.is_some() {
            self.pending = Some(Pending::Open(path));
            self.close_after_save = true;
            self.save();
        } else {
            self.open(path);
        }
    }

    pub(super) fn request_close(&mut self, ctx: &egui::Context) {
        self.finish_edit_gesture();
        // Undo can make the edits look clean while an older snapshot is
        // still on its way to disk. Wait for its acknowledgement as well.
        if self.dirty() || self.autosave.in_flight.is_some() || self.export_activity.is_some() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.pending = Some(Pending::Close);
            self.close_after_save = true;
            self.perform_pending(ctx);
        }
    }

    fn spawn_dialog(
        &mut self,
        ctx: &egui::Context,
        run: impl FnOnce() -> DialogResult + Send + 'static,
    ) {
        if self.dialog_open {
            return;
        }
        self.dialog_open = true;
        #[cfg(target_os = "macos")]
        {
            let result = run();
            let _ = self.dialog_tx.send(result);
            ctx.request_repaint();
        }
        #[cfg(not(target_os = "macos"))]
        {
            let tx = self.dialog_tx.clone();
            let ctx = ctx.clone();
            let _ = std::thread::Builder::new()
                .name("file-dialog".into())
                .spawn(move || {
                    let result = run();
                    let _ = tx.send(result);
                    ctx.request_repaint();
                });
        }
    }

    pub(super) fn choose_photo(&mut self, ctx: &egui::Context) {
        self.spawn_dialog(ctx, || {
            let path = rfd::FileDialog::new()
                .set_title("Open photograph")
                .add_filter(
                    "Photographs",
                    &[
                        "raf", "dng", "nef", "cr2", "cr3", "arw", "orf", "rw2", "pef", "srw",
                        "raw", "jpg", "jpeg", "png", "tif", "tiff", "exr",
                    ],
                )
                .pick_file();
            DialogResult::OpenPhoto(path)
        });
    }

    pub(super) fn choose_display_profile(&mut self, ctx: &egui::Context) {
        self.spawn_dialog(ctx, || {
            let path = rfd::FileDialog::new()
                .set_title("Choose display ICC profile")
                .add_filter("ICC profile", &["icc", "icm"])
                .pick_file();
            DialogResult::DisplayProfile(path)
        });
    }

    pub(super) fn remember(&mut self, previous: Edits) {
        if self.history.record(previous, &self.edits) {
            self.changed();
        }
    }
    pub(super) fn finish_edit_gesture(&mut self) {
        if self.history.finish_gesture(&self.edits) {
            self.changed();
        }
    }
    pub(super) fn changed(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.preview_pending = true;
    }
    pub(super) fn undo(&mut self) {
        self.framing.cancel_drag();
        self.adjustment_drag = None;
        if self.history.undo(&mut self.edits) {
            self.sync_framing_aspect();
            self.changed();
        }
    }
    pub(super) fn start_perspective(
        &mut self,
        mode: crate::perspective::Mode,
        manual: bool,
        apply: bool,
    ) {
        if self.busy.is_some() {
            return;
        }
        self.finish_edit_gesture();
        if let Some(image) = self.image.clone() {
            if !apply {
                self.set_tool(Tool::Perspective);
            }
            self.perspective_status = None;
            self.start_busy(
                Busy::Perspective(self.load_generation),
                ErrorScope::Perspective(self.load_generation),
                if manual {
                    "Fitting perspective"
                } else {
                    "Analyzing perspective"
                },
                "Finding straight architectural edges…",
                true,
            );
            self.send(Work::Perspective {
                load_id: self.load_generation,
                revision: self.history.revision(),
                image,
                edits: self.edits.clone(),
                mode,
                provider: if self.perspective_mask {
                    crate::perspective::MaskProvider::Auto
                } else {
                    crate::perspective::MaskProvider::Classical
                },
                manual,
                apply,
                crop: self
                    .framing
                    .crop_constraint(self.edits.geometry.crop_aspect),
            });
        }
    }
    pub(super) fn auto_crop(&mut self, constraint: crate::crop::Constraint) {
        if self.busy.is_some() {
            return;
        }
        self.finish_edit_gesture();
        if let Some(image) = self.image.clone() {
            self.start_busy(
                Busy::AutoCrop(self.load_generation),
                ErrorScope::AutoCrop(self.load_generation),
                "Fitting crop",
                "Finding the largest crop without empty corners…",
                true,
            );
            self.send(Work::AutoCrop {
                load_id: self.load_generation,
                revision: self.history.revision(),
                image,
                edits: self.edits.clone(),
                constraint,
            });
        }
    }
    pub(super) fn redo(&mut self) {
        self.framing.cancel_drag();
        self.adjustment_drag = None;
        if self.history.redo(&mut self.edits) {
            self.sync_framing_aspect();
            self.changed();
        }
    }
    pub(super) fn save(&mut self) {
        if matches!(self.busy, Some(Busy::Load(_))) || self.autosave.in_flight.is_some() {
            return;
        }
        if let Some(path) = &self.path {
            self.autosave.failed = false;
            self.autosave.in_flight = Some(self.edits.clone());
            if self.busy.is_none() {
                self.status = "Saving edits…".into();
            }
            self.send(Work::Save {
                load_id: self.load_generation,
                path: sidecar::path_for(path),
                edits: self.edits.clone(),
            });
        }
    }
    pub(super) fn generate(&mut self, gaps: bool, regenerate: bool) {
        if self.busy.is_some() {
            return;
        }
        self.finish_edit_gesture();
        #[cfg(feature = "moebius")]
        if let (Some(image), Some(path)) = (&self.image, &self.path) {
            let work = Work::Generate {
                load_id: self.load_generation,
                revision: self.history.revision(),
                path: path.clone(),
                image: image.clone(),
                edits: self.edits.clone(),
                dabs: self.mask.clone(),
                gaps,
                steps: self.ai_steps,
                seed: self.ai_seed,
                regenerate,
            };
            self.start_busy(
                Busy::Generate(self.load_generation),
                ErrorScope::Generate(self.load_generation),
                if gaps {
                    "Filling geometric corners"
                } else if regenerate {
                    "Updating generated fills"
                } else {
                    "Generating AI fill"
                },
                "Generating local fill…",
                true,
            );
            self.send(work);
        }
        #[cfg(not(feature = "moebius"))]
        let _ = (gaps, regenerate);
    }
    pub(super) fn export(&mut self, ctx: &egui::Context) {
        if self.export_activity.is_some() || matches!(self.busy, Some(Busy::Load(_))) {
            return;
        }
        let (Some(image), Some(original)) = (self.image.clone(), self.path.clone()) else {
            return;
        };
        let default = original
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let edits = self.edits.clone();
        let options = self.export_options;
        let [w, h] = options.dimensions(&image, &edits);
        let filename = if options.limit {
            format!("{default}-{}px.jpg", w.max(h))
        } else {
            format!("{default}.jpg")
        };
        self.spawn_dialog(ctx, move || {
            let destination = rfd::FileDialog::new()
                .set_title(format!("Export photograph · {w} × {h} px"))
                .set_file_name(filename)
                .add_filter("JPEG", &["jpg", "jpeg"])
                .add_filter("16-bit PNG", &["png"])
                .add_filter("16-bit TIFF", &["tif", "tiff"])
                .add_filter("Float EXR", &["exr"])
                .save_file();
            DialogResult::ExportPhoto {
                original,
                image,
                edits: Box::new(edits),
                options,
                destination,
            }
        });
    }

    pub(super) fn start_export(
        &mut self,
        original: PathBuf,
        path: PathBuf,
        image: Arc<SensorImage>,
        edits: Edits,
        mut options: ExportOptions,
    ) {
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("exr"))
        {
            options.space = OutputSpace::LinearSrgb;
        }
        self.export_generation = self.export_generation.wrapping_add(1);
        let export_id = self.export_generation;
        self.export_activity = Some(activity::ExportActivity::new(export_id, &path));
        if self.busy.is_none() {
            self.status = format!(
                "Exporting {} in background…",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
        }
        self.send(Work::Export {
            load_id: export_id,
            original,
            path,
            image,
            edits,
            options,
        });
    }

    pub(super) fn poll(&mut self, ctx: &egui::Context) {
        while let Ok(dialog) = self.dialog_rx.try_recv() {
            self.dialog_open = false;
            match dialog {
                DialogResult::OpenPhoto(Some(path)) => self.request_open(path),
                DialogResult::ExportPhoto {
                    original,
                    image,
                    edits,
                    options,
                    destination: Some(path),
                } => self.start_export(original, path, image, *edits, options),
                DialogResult::DisplayProfile(Some(path)) => {
                    self.profile = Some(path);
                    self.changed();
                }
                _ => {}
            }
        }
        while let Ok(update) = self.progress_rx.try_recv() {
            if let Some(task) = &mut self.busy_activity
                && task.scope == update.scope
            {
                task.stage = update.stage.clone();
                task.fraction = update.fraction;
                self.status = update.stage;
            } else if let ErrorScope::Export(id) = update.scope
                && let Some(export) = &mut self.export_activity
                && export.id == id
            {
                export.stage = update.stage;
                export.fraction = update.fraction;
            }
        }
        while let Ok(reply) = self.rx.try_recv() {
            match reply {
                Reply::Reconstruction { scope, progress }
                    if scope.applies(self.load_generation, self.generation) =>
                {
                    self.reconstruction_progress = Some(progress);
                }
                Reply::Opened {
                    id,
                    path,
                    image,
                    edits,
                } if id == self.load_generation => {
                    self.path = Some(path);
                    self.warnings.sensor &= image.raw_integer;
                    self.image = Some(image);
                    self.edits = edits.clone();
                    self.saved = edits;
                    self.history = History::default();
                    self.autosave = autosave::Autosave::default();
                    self.texture = None;
                    self.hdr_texture = None;
                    self.inspection = None;
                    self.warning_texture = None;
                    self.navigator = Default::default();
                    self.actual_pixels_pending = false;
                    self.zoom = 1.;
                    self.center = [0.5; 2];
                    self.viewport = crate::geometry::FULL_FRAME;
                    self.clone_source = None;
                    self.brush_stroke = BrushStroke::default();
                    self.stroke_recorded = false;
                    self.mask.clear();
                    self.busy = None;
                    self.busy_activity = None;
                    self.cancelled_op = None;
                    self.reconstruction_progress = None;
                    self.preview_requests.clear();
                    self.preview_flight = None;
                    self.refine_due = None;
                    self.ai_stale_cache = None;
                    self.perspective_status = None;
                    self.calibration_status = None;
                    self.framing = framing::Framing::default();
                    self.sync_framing_aspect();
                    self.adjustment_drag = None;
                    self.calibration_box = None;
                    self.tool = Tool::View;
                    self.compare = false;
                    self.changed();
                    self.min_preview_generation = self.generation;
                    self.displayed_generation = 0;
                    self.status = "Ready".into();
                }
                Reply::Preview {
                    id,
                    region,
                    size,
                    pixels,
                    inspection,
                    overlay,
                    overview,
                    elapsed,
                    backend,
                    managed_display,
                } if id == self.generation
                    || (id >= self.min_preview_generation
                        && id >= self.displayed_generation
                        && id <= self.generation) =>
                {
                    let mut is_draft = false;
                    while let Some(&(req_id, draft)) = self.preview_requests.front() {
                        if req_id < id {
                            self.preview_requests.pop_front();
                        } else if req_id == id {
                            is_draft = draft;
                            break;
                        } else {
                            break;
                        }
                    }
                    #[cfg(target_os = "macos")]
                    {
                        self.present_managed = managed_display;
                    }
                    #[cfg(not(target_os = "macos"))]
                    let _ = managed_display;
                    let sampling = if inspection.options.sampling != Sampling::Smooth {
                        egui::TextureOptions::NEAREST
                    } else {
                        egui::TextureOptions::LINEAR
                    };
                    match pixels {
                        PreviewPixels::Sdr(rgba) => {
                            let image = egui::ColorImage::from_rgba_unmultiplied(size, &rgba);
                            if let Some(texture) = &mut self.texture {
                                texture.set(image, sampling);
                            } else {
                                self.texture =
                                    Some(ctx.load_texture("photograph", image, sampling));
                            }
                            self.hdr_texture = None;
                        }
                        PreviewPixels::Hdr(hdr) => {
                            let state = self.presentation.as_ref().unwrap();
                            let filter = if inspection.options.sampling != Sampling::Smooth {
                                eframe::wgpu::FilterMode::Nearest
                            } else {
                                eframe::wgpu::FilterMode::Linear
                            };
                            match display::hdr::Texture::upload_filtered(
                                &state.device,
                                &state.queue,
                                &hdr,
                                filter,
                            ) {
                                Ok(texture) => {
                                    self.hdr_texture = Some(texture);
                                    self.texture = None;
                                }
                                Err(error) => {
                                    self.error = Some(error.to_string());
                                    if id == self.generation {
                                        self.reconstruction_progress = None;
                                        self.preview_flight = None;
                                        self.status = "Could not display preview".into();
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    self.texture_region = region;
                    self.displayed_generation = id;
                    self.inspection = Some(inspection);
                    if let Some(image) = overlay {
                        if let Some(texture) = &mut self.warning_texture {
                            texture.set(image, egui::TextureOptions::NEAREST);
                        } else {
                            self.warning_texture = Some(ctx.load_texture(
                                "warnings",
                                image,
                                egui::TextureOptions::NEAREST,
                            ));
                        }
                    } else {
                        self.warning_texture = None;
                    }
                    self.navigator.update(ctx, overview);
                    self.reconstruction_progress = None;
                    if id == self.generation {
                        self.preview_flight = None;
                    } else if let Some(flight) = &mut self.preview_flight {
                        flight.started = Instant::now();
                    }
                    if self.busy.is_none() {
                        self.status = if is_draft {
                            format!("Interactive preview {:.0} ms · {backend}", elapsed * 1000.)
                        } else {
                            format!("Preview {:.0} ms · {backend}", elapsed * 1000.)
                        };
                    }
                }
                Reply::Perspective {
                    load_id,
                    revision,
                    previous,
                    report,
                    apply,
                } if load_id == self.load_generation => {
                    let scope = ErrorScope::Perspective(load_id);
                    if self.cancelled_op == Some(scope) {
                        self.cancelled_op = None;
                        continue;
                    }
                    scope.finish_busy(&mut self.busy);
                    if self.busy.is_none() {
                        self.busy_activity = None;
                    }
                    if previous == self.edits && revision == self.history.revision() {
                        self.perspective_status = Some(report.reason.clone());
                        let aspect =
                            report.analysis_size[1] as f64 / report.analysis_size[0] as f64;
                        let guides: Vec<_> = report
                            .segments
                            .iter()
                            .enumerate()
                            .map(|(i, s)| {
                                let point = |p: [f64; 2]| {
                                    [(p[0] + 0.5) as f32, (p[1] / aspect + 0.5) as f32]
                                };
                                let vertical = report.vertical_inliers.contains(&i);
                                let horizontal = report.horizontal_inliers.contains(&i);
                                crate::edits::PerspectiveGuide {
                                    start: point(s.start),
                                    end: point(s.end),
                                    axis: if vertical
                                        || !horizontal
                                            && (s.end[1] - s.start[1]).abs()
                                                > (s.end[0] - s.start[0]).abs()
                                    {
                                        crate::edits::GuideAxis::Vertical
                                    } else {
                                        crate::edits::GuideAxis::Horizontal
                                    },
                                    enabled: vertical || horizontal,
                                }
                            })
                            .collect();
                        // Manual fitting preserves excluded lines and the user's explicit labels.
                        if report.mask_provider != "manual" {
                            self.edits.geometry.guides = guides;
                            self.framing.selected = None;
                        }
                        if apply && let Some(mut geometry) = report.solution {
                            geometry.guides = self.edits.geometry.guides.clone();
                            self.edits.geometry = geometry;
                            self.status = "Perspective corrected".into();
                        } else {
                            self.status = if apply {
                                "Perspective unchanged. Open Guides to review detected edges."
                                    .into()
                            } else {
                                "Guides ready; review or draw lines, then apply correction".into()
                            };
                        }
                        self.remember(previous);
                        self.sync_framing_aspect();
                    } else {
                        self.status =
                            "Perspective result discarded because the edits changed".into();
                    }
                }
                Reply::AutoCropped {
                    load_id,
                    revision,
                    previous,
                    crop,
                    aspect,
                } if load_id == self.load_generation => {
                    let scope = ErrorScope::AutoCrop(load_id);
                    if self.cancelled_op == Some(scope) {
                        self.cancelled_op = None;
                        continue;
                    }
                    scope.finish_busy(&mut self.busy);
                    if self.busy.is_none() {
                        self.busy_activity = None;
                    }
                    if previous == self.edits && revision == self.history.revision() {
                        self.edits.geometry.crop = crop;
                        self.edits.geometry.crop_aspect = aspect;
                        self.sync_framing_aspect();
                        self.remember(previous);
                        self.status = "Crop fitted".into();
                    } else {
                        self.status = "Crop result discarded because the edits changed".into();
                    }
                }
                Reply::AgxEstimated {
                    load_id,
                    revision,
                    previous,
                    agx,
                } if load_id == self.load_generation => {
                    let scope = ErrorScope::AgxLevels(load_id);
                    if self.cancelled_op == Some(scope) {
                        self.cancelled_op = None;
                        continue;
                    }
                    scope.finish_busy(&mut self.busy);
                    if self.busy.is_none() {
                        self.busy_activity = None;
                    }
                    if previous == self.edits && revision == self.history.revision() {
                        self.edits.tone.agx = agx;
                        self.remember(previous);
                        self.status = "AgX updated from scene exposure".into();
                    } else {
                        self.status = "AgX sample discarded because the edits changed".into();
                    }
                }
                Reply::Calibrated {
                    load_id,
                    revision,
                    previous,
                    sample,
                } if load_id == self.load_generation => {
                    let scope = ErrorScope::Calibrate(load_id);
                    if self.cancelled_op == Some(scope) {
                        self.cancelled_op = None;
                        continue;
                    }
                    scope.finish_busy(&mut self.busy);
                    if self.busy.is_none() {
                        self.busy_activity = None;
                    }
                    if previous == self.edits && revision == self.history.revision() {
                        self.edits.scene.illuminant =
                            crate::calibration::Illuminant::Custom { xy: sample.xy };
                        self.edits.scene.calibration = [1.; 3];
                        self.remember(previous);
                        self.calibration_status = Some(format!(
                            "Illuminant estimated from {} samples",
                            sample.pixels
                        ));
                        self.status = "Colour calibration ready; save edits to keep it".into();
                    } else {
                        self.status =
                            "Calibration result discarded because the edits or history changed"
                                .into();
                    }
                }
                Reply::Saved {
                    load_id,
                    path,
                    edits,
                } if load_id == self.load_generation
                    && self
                        .path
                        .as_ref()
                        .is_some_and(|p| sidecar::path_for(p) == path) =>
                {
                    self.saved = edits;
                    self.autosave.in_flight = None;
                    if self.busy.is_none() && self.export_activity.is_none() {
                        self.status = "Edits saved".into();
                    }
                    if self.close_after_save {
                        self.perform_pending(ctx);
                    }
                }
                #[cfg(feature = "moebius")]
                Reply::Generated {
                    load_id,
                    revision,
                    previous,
                    recipe_hash,
                    fills,
                    replace,
                } if load_id == self.load_generation => {
                    let scope = ErrorScope::Generate(load_id);
                    if self.cancelled_op == Some(scope) {
                        self.cancelled_op = None;
                        continue;
                    }
                    scope.finish_busy(&mut self.busy);
                    if self.busy.is_none() {
                        self.busy_activity = None;
                    }
                    if revision == self.history.revision()
                        && *previous == self.edits
                        && crate::synthesis::recipe_hash(&self.edits).ok().as_ref()
                            == Some(&recipe_hash)
                    {
                        let empty = fills.is_empty();
                        if replace {
                            self.edits.display.synthesis.clear();
                        }
                        self.edits.display.synthesis.extend(fills);
                        self.remember(*previous);
                        self.mask.clear();
                        self.set_tool(Tool::View);
                        self.status = if empty && replace {
                            "No geometric gaps remain; save edits to keep the update".into()
                        } else if empty {
                            "No geometric gaps remain".into()
                        } else {
                            "Generated fill ready; save edits to keep it".into()
                        };
                    } else {
                        self.status =
                            "Generated result discarded because the edits or history changed"
                                .into();
                    }
                }
                Reply::Exported { load_id, path }
                    if self.busy == Some(Busy::Export(load_id))
                        || self
                            .export_activity
                            .as_ref()
                            .is_some_and(|e| e.id == load_id) =>
                {
                    if self.busy == Some(Busy::Export(load_id)) {
                        self.busy = None;
                        self.busy_activity = None;
                    }
                    if self
                        .export_activity
                        .as_ref()
                        .is_some_and(|e| e.id == load_id)
                    {
                        self.export_activity = None;
                        if self.close_after_save && matches!(self.pending, Some(Pending::Close)) {
                            self.perform_pending(ctx);
                        }
                    }
                    if self.busy.is_none() {
                        self.status = format!(
                            "Exported {}",
                            path.file_name().unwrap_or_default().to_string_lossy()
                        );
                    }
                }
                Reply::Error { scope, message }
                    if scope.applies(self.load_generation, self.generation) =>
                {
                    if self.cancelled_op == Some(scope) {
                        self.cancelled_op = None;
                        continue;
                    }
                    self.error = Some(message);
                    scope.finish_busy(&mut self.busy);
                    if self
                        .busy_activity
                        .as_ref()
                        .is_some_and(|t| t.scope == scope)
                    {
                        self.busy_activity = None;
                    }
                    if let ErrorScope::Export(id) = scope
                        && self.export_activity.as_ref().is_some_and(|e| e.id == id)
                    {
                        self.export_activity = None;
                        if matches!(self.pending, Some(Pending::Close)) {
                            self.cancel_pending();
                        }
                    }
                    if scope == ErrorScope::Preview(self.generation) {
                        self.reconstruction_progress = None;
                        self.preview_flight = None;
                    }
                    if self.busy.is_none() {
                        self.status = match scope {
                            ErrorScope::Load(_) => "Could not open photo",
                            ErrorScope::Preview(_) => "Could not render preview",
                            ErrorScope::Save(_) => "Could not save edits",
                            ErrorScope::Export(_) => "Could not export photo",
                            ErrorScope::Perspective(_) => "Could not analyze perspective",
                            ErrorScope::Calibrate(_) => "Could not estimate illuminant",
                            ErrorScope::AutoCrop(_) => "Could not fit a crop",
                            ErrorScope::AgxLevels(_) => "Could not estimate AgX levels",
                            #[cfg(feature = "moebius")]
                            ErrorScope::Generate(_) => "Could not generate fill",
                        }
                        .into();
                    }
                    if matches!(scope, ErrorScope::Save(id) if id == self.load_generation) {
                        self.close_after_save = false;
                        self.autosave.in_flight = None;
                        self.autosave.failed = true;
                    }
                }
                _ => {}
            }
        }
    }
    pub(super) fn perform_pending(&mut self, ctx: &egui::Context) {
        if self.autosave.in_flight.is_some() {
            return;
        }
        if self.dirty() {
            self.save();
            return;
        }
        if matches!(self.pending, Some(Pending::Close)) && self.export_activity.is_some() {
            self.close_after_save = true;
            return;
        }
        self.close_after_save = false;
        match self.pending.take() {
            Some(Pending::Close) => {
                self.autosave.closing = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            Some(Pending::Open(path)) => self.open(path),
            None => {}
        }
    }

    pub(super) fn cancel_pending(&mut self) {
        self.pending = None;
        self.close_after_save = false;
    }
}

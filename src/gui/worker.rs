//! Photo-worker protocol and background rendering, inference and durable I/O.
use super::*;

#[derive(Clone)]
pub(super) enum Work {
    Open {
        id: u64,
        path: PathBuf,
        defaults: crate::config::ModuleDefaults,
    },
    Render {
        id: u64,
        image: Arc<SensorImage>,
        edits: Edits,
        region: [f32; 4],
        size: [usize; 2],
        overview: Option<navigator::Overview>,
        profile: Option<display::Icc>,
        hdr: bool,
        view: ViewOptions,
    },
    Save {
        load_id: u64,
        path: PathBuf,
        edits: Edits,
    },
    Perspective {
        load_id: u64,
        revision: u64,
        image: Arc<SensorImage>,
        edits: Edits,
        mode: crate::perspective::Mode,
        provider: crate::perspective::MaskProvider,
        manual: bool,
        apply: bool,
        crop: Option<crate::crop::Constraint>,
    },
    AutoCrop {
        load_id: u64,
        revision: u64,
        image: Arc<SensorImage>,
        edits: Edits,
        constraint: crate::crop::Constraint,
    },
    AgxLevels {
        load_id: u64,
        revision: u64,
        image: Arc<SensorImage>,
        edits: Edits,
        region: [f32; 4],
        pick: crate::agx::Pick,
    },
    Calibrate {
        load_id: u64,
        revision: u64,
        image: Arc<SensorImage>,
        edits: Edits,
        region: [f32; 4],
    },
    #[cfg(feature = "moebius")]
    Generate {
        load_id: u64,
        revision: u64,
        path: PathBuf,
        image: Arc<SensorImage>,
        edits: Edits,
        dabs: Vec<crate::synthesis::MaskDab>,
        gaps: bool,
        steps: usize,
        seed: i64,
        regenerate: bool,
    },
    Export {
        load_id: u64,
        original: PathBuf,
        path: PathBuf,
        image: Arc<SensorImage>,
        edits: Edits,
        options: ExportOptions,
    },
}
pub(super) enum Reply {
    Reconstruction {
        scope: ErrorScope,
        progress: crate::corpus::Progress,
    },
    Opened {
        id: u64,
        path: PathBuf,
        image: Arc<SensorImage>,
        edits: Edits,
    },
    Preview {
        id: u64,
        region: [f32; 4],
        size: [usize; 2],
        pixels: PreviewPixels,
        inspection: Box<Inspection>,
        overlay: Option<egui::ColorImage>,
        overview: Option<Arc<navigator::Thumbnail>>,
        elapsed: f64,
        backend: String,
        managed_display: bool,
    },
    Saved {
        load_id: u64,
        path: PathBuf,
        edits: Edits,
    },
    Perspective {
        load_id: u64,
        revision: u64,
        previous: Edits,
        report: Box<crate::perspective::Report>,
        apply: bool,
    },
    AutoCropped {
        load_id: u64,
        revision: u64,
        previous: Edits,
        crop: [f32; 4],
        aspect: Option<f32>,
    },
    AgxEstimated {
        load_id: u64,
        revision: u64,
        previous: Edits,
        agx: crate::agx::AgxEdits,
    },
    Calibrated {
        load_id: u64,
        revision: u64,
        previous: Edits,
        sample: crate::calibration::Sample,
    },
    #[cfg(feature = "moebius")]
    Generated {
        load_id: u64,
        revision: u64,
        previous: Box<Edits>,
        recipe_hash: String,
        fills: Vec<crate::synthesis::GeneratedFill>,
        replace: bool,
    },
    Exported {
        load_id: u64,
        path: PathBuf,
    },
    Error {
        scope: ErrorScope,
        message: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ErrorScope {
    Load(u64),
    Preview(u64),
    Save(u64),
    Export(u64),
    Perspective(u64),
    Calibrate(u64),
    AgxLevels(u64),
    AutoCrop(u64),
    #[cfg(feature = "moebius")]
    Generate(u64),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Busy {
    Load(u64),
    Export(u64),
    Perspective(u64),
    Calibrate(u64),
    AgxLevels(u64),
    AutoCrop(u64),
    #[cfg(feature = "moebius")]
    Generate(u64),
}
impl ErrorScope {
    pub(super) fn applies(self, load: u64, preview: u64) -> bool {
        match self {
            Self::Load(id) => id == load,
            Self::Preview(id) => id == preview,
            Self::Perspective(id) => id == load,
            Self::Calibrate(id) | Self::AgxLevels(id) => id == load,
            Self::AutoCrop(id) => id == load,
            // Durable I/O failures still need to name the failed destination,
            // even after the user changes photographs.
            Self::Save(_) | Self::Export(_) => true,
            #[cfg(feature = "moebius")]
            Self::Generate(id) => id == load,
        }
    }
    pub(super) fn finish_busy(self, busy: &mut Option<Busy>) {
        let finished = match self {
            Self::Load(id) => Some(Busy::Load(id)),
            Self::Export(id) => Some(Busy::Export(id)),
            Self::Perspective(id) => Some(Busy::Perspective(id)),
            Self::Calibrate(id) => Some(Busy::Calibrate(id)),
            Self::AgxLevels(id) => Some(Busy::AgxLevels(id)),
            Self::AutoCrop(id) => Some(Busy::AutoCrop(id)),
            #[cfg(feature = "moebius")]
            Self::Generate(id) => Some(Busy::Generate(id)),
            Self::Preview(_) | Self::Save(_) => None,
        };
        if finished.is_some() && *busy == finished {
            *busy = None;
        }
    }
}
impl Work {
    fn error_scope(&self) -> ErrorScope {
        match self {
            Self::Open { id, .. } => ErrorScope::Load(*id),
            Self::Render { id, .. } => ErrorScope::Preview(*id),
            Self::Perspective { load_id, .. } => ErrorScope::Perspective(*load_id),
            Self::Calibrate { load_id, .. } => ErrorScope::Calibrate(*load_id),
            Self::AgxLevels { load_id, .. } => ErrorScope::AgxLevels(*load_id),
            Self::AutoCrop { load_id, .. } => ErrorScope::AutoCrop(*load_id),
            #[cfg(feature = "moebius")]
            Self::Generate { load_id, .. } => ErrorScope::Generate(*load_id),
            Self::Save { load_id, .. } => ErrorScope::Save(*load_id),
            Self::Export { load_id, .. } => ErrorScope::Export(*load_id),
        }
    }
}

pub(super) enum PreviewPixels {
    Sdr(Vec<u8>),
    Hdr(display::hdr::Frame),
}

struct OpeningFailure {
    source: std::sync::Weak<SensorImage>,
    raw: crate::edits::RawEdits,
    lens: LensEdits,
    error: anyhow::Error,
}

#[cfg(test)]
pub(super) fn worker(
    rx: mpsc::Receiver<Work>,
    tx: mpsc::Sender<Reply>,
    ctx: egui::Context,
    backend: Backend,
) {
    worker_with_progress(rx, tx, None, None, ctx, backend);
}

pub(super) fn worker_with_progress(
    rx: mpsc::Receiver<Work>,
    tx: mpsc::Sender<Reply>,
    progress_tx: Option<mpsc::Sender<activity::ProgressUpdate>>,
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    ctx: egui::Context,
    backend: Backend,
) {
    let mut renderer = Renderer::new(backend);
    let mut perspective = crate::perspective::Engine::default();
    let mut display_encoder = display::Encoder::default();
    let mut overview_cache = None;
    let mut opening_failure: Option<OpeningFailure> = None;
    let mut queued_work = None;
    let reconstruction_progress = |scope, progress| {
        let _ = tx.send(Reply::Reconstruction { scope, progress });
        ctx.request_repaint();
    };
    let report_progress = |scope: ErrorScope, stage: String, fraction: Option<f32>| {
        if let Some(progress_tx) = &progress_tx {
            let _ = progress_tx.send(activity::ProgressUpdate {
                scope,
                stage,
                fraction,
            });
            ctx.request_repaint();
        }
    };
    let is_cancelled = || {
        cancel
            .as_ref()
            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire))
    };
    while let Some(mut work) = queued_work.take().or_else(|| rx.recv().ok()) {
        // Coalesce only preview requests; durable save/export operations are always executed.
        while matches!(work, Work::Render { .. }) {
            match rx.try_recv() {
                Ok(next) => work = next,
                Err(_) => break,
            }
        }
        let scope = work.error_scope();
        let destination = match &work {
            Work::Save { path, .. } => Some(format!("Saving edits to {}", path.display())),
            Work::Export { path, .. } => Some(format!("Exporting {}", path.display())),
            _ => None,
        };
        let mut prepare_after_open = None;
        let result: Result<Reply> = (|| match work {
            Work::Open { id, path, defaults } => {
                overview_cache = None;
                report_progress(scope, "Decoding sensor data…".into(), None);
                let image = Arc::new(SensorImage::open(&path)?);
                report_progress(scope, "Loading saved edits…".into(), Some(0.85));
                let edits = sidecar::load_for_default(&path, defaults.for_image(&image))?;
                renderer.set_document(path.clone());
                opening_failure = None;
                if image.cfa.is_some() {
                    prepare_after_open = Some((image.clone(), edits.clone()));
                }
                Ok(Reply::Opened {
                    id,
                    path,
                    image,
                    edits,
                })
            }
            Work::Render {
                id,
                image,
                edits,
                region,
                size,
                overview,
                profile,
                hdr,
                view,
            } => {
                let start = Instant::now();
                let mut preview_edits = edits.clone();
                let hash = crate::synthesis::recipe_hash(&edits)?;
                preview_edits.display.synthesis.retain(|fill| {
                    fill.recipe_sha256 == hash
                        && fill.source_color_revision == image.metadata.color_revision
                });
                // Deliver any failed opening attempt through the normal preview error path.
                // Changing reconstruction settings or retrying starts a fresh attempt.
                if let Some(failed) = opening_failure.take()
                    && failed.source.ptr_eq(&Arc::downgrade(&image))
                    && failed.raw == edits.raw
                    && failed.lens == edits.lens
                {
                    return Err(failed.error);
                }
                let prepared = renderer.prepare_source_with_progress(
                    image.clone(),
                    &preview_edits,
                    |progress| reconstruction_progress(scope, progress),
                )?;
                let geometry = crate::geometry::Geometry::for_image(&prepared, &preview_edits)?;
                let (region, size) = match view.sampling {
                    Sampling::Smooth => (region, size),
                    Sampling::OutputPixels => {
                        inspection::native_grid(region, [geometry.width, geometry.height])
                    }
                    Sampling::CanvasPixels => {
                        let crop = geometry.crop;
                        let canvas = crate::geometry::subrect(crop, region);
                        let meta = &prepared.metadata;
                        let (canvas, size) =
                            inspection::native_grid(canvas, [meta.width, meta.height]);
                        (navigator::relative_region(crop, canvas), size)
                    }
                };
                let rendered = renderer.render_region(
                    prepared.clone(),
                    &preview_edits,
                    region,
                    size[0],
                    size[1],
                )?;
                let pixels = if hdr {
                    ensure!(
                        profile.is_none(),
                        "HDR previews require automatic compositor color management"
                    );
                    PreviewPixels::Hdr(display::hdr::Frame::from_rendered(&rendered, 1.)?)
                } else {
                    PreviewPixels::Sdr(display_encoder.encode(&rendered, profile.as_ref())?)
                };
                let inspection = Box::new(Inspection::new(
                    &prepared,
                    &preview_edits.raw,
                    geometry,
                    region,
                    rendered,
                    view,
                ));
                let overlay = inspection.overlay(&prepared);
                let backend = renderer.label().into();
                let overview = overview.and_then(|view| {
                    navigator::CachedThumbnail::request(
                        &mut overview_cache,
                        view,
                        &mut renderer,
                        &mut display_encoder,
                        image,
                        &preview_edits,
                        hash,
                        profile.as_ref(),
                    )
                    .ok()
                });
                Ok(Reply::Preview {
                    id,
                    region: crate::geometry::subrect(edits.geometry.crop, region),
                    size,
                    pixels,
                    inspection,
                    overlay,
                    overview,
                    elapsed: start.elapsed().as_secs_f64(),
                    backend,
                    managed_display: profile.is_none(),
                })
            }
            Work::Perspective {
                load_id,
                revision,
                image,
                edits,
                mode,
                provider,
                manual,
                apply,
                crop,
            } => {
                let mut report = if manual {
                    report_progress(scope, "Fitting perspective guides…".into(), None);
                    crate::perspective::fit_guides(
                        &edits.geometry.guides,
                        [image.metadata.width, image.metadata.height],
                        &edits.geometry,
                        mode,
                    )?
                } else {
                    report_progress(
                        scope,
                        "Detecting straight architectural edges…".into(),
                        None,
                    );
                    perspective.run(&mut renderer, image.clone(), &edits, mode, provider)?
                };
                if apply
                    && !is_cancelled()
                    && let Some(geometry) = &mut report.solution
                {
                    report_progress(scope, "Fitting gap-free crop…".into(), Some(0.85));
                    crate::crop::after_perspective(&image, &edits, geometry, crop)?;
                }
                Ok(Reply::Perspective {
                    load_id,
                    revision,
                    previous: edits,
                    report: Box::new(report),
                    apply,
                })
            }
            Work::AutoCrop {
                load_id,
                revision,
                image,
                edits,
                constraint,
            } => {
                report_progress(scope, "Searching largest gap-free rectangle…".into(), None);
                let crop = crate::crop::largest(&image, &edits, constraint)?;
                Ok(Reply::AutoCropped {
                    load_id,
                    revision,
                    previous: edits,
                    crop,
                    aspect: constraint.aspect(),
                })
            }
            Work::AgxLevels {
                load_id,
                revision,
                image,
                edits,
                region,
                pick,
            } => {
                report_progress(scope, "Measuring scene dynamic range…".into(), None);
                let agx = renderer.estimate_agx(image, &edits, region, pick)?;
                Ok(Reply::AgxEstimated {
                    load_id,
                    revision,
                    previous: edits,
                    agx,
                })
            }
            Work::Calibrate {
                load_id,
                revision,
                image,
                edits,
                region,
            } => {
                report_progress(scope, "Sampling scene illuminant…".into(), None);
                let image = renderer.prepare_source(image, &edits)?;
                let sample = crate::calibration::estimate(&image, &edits, region)?;
                Ok(Reply::Calibrated {
                    load_id,
                    revision,
                    previous: edits,
                    sample,
                })
            }
            Work::Save {
                load_id,
                path,
                edits,
            } => {
                sidecar::save(&path, &edits)?;
                Ok(Reply::Saved {
                    load_id,
                    path,
                    edits,
                })
            }
            #[cfg(feature = "moebius")]
            Work::Generate {
                load_id,
                revision,
                path,
                image,
                edits,
                dabs,
                gaps,
                steps,
                seed,
                regenerate,
            } => {
                report_progress(scope, "Planning fill regions…".into(), None);
                renderer.set_document(path);
                let hash = crate::synthesis::recipe_hash(&edits)?;
                let (w, h) = renderer.dimensions(image.clone(), &edits, None)?;
                let wants_gaps =
                    gaps || regenerate && edits.display.synthesis.iter().any(|fill| fill.fill_gaps);
                let gap_regions = if wants_gaps {
                    let mut base = edits.clone();
                    base.display.synthesis.clear();
                    renderer.gap_contexts(image.clone(), &base)?
                } else {
                    vec![]
                };
                let jobs = if regenerate {
                    crate::synthesis::regeneration_contexts(
                        &edits.display.synthesis,
                        w,
                        h,
                        &gap_regions,
                    )?
                } else if gaps {
                    gap_regions
                        .into_iter()
                        .map(|region| crate::synthesis::FillContext {
                            region,
                            dabs: vec![],
                            fill_gaps: true,
                        })
                        .collect()
                } else {
                    vec![crate::synthesis::FillContext {
                        region: crate::synthesis::brush_context(&dabs, w, h)?,
                        dabs,
                        fill_gaps: false,
                    }]
                };
                if !regenerate {
                    ensure!(!jobs.is_empty(), "No geometric gaps to fill");
                }
                let mut fills = Vec::new();
                let mut current = edits.clone();
                if regenerate {
                    current.display.synthesis.clear();
                }
                let total_jobs = jobs.len();
                for (index, job) in jobs.into_iter().enumerate() {
                    if is_cancelled() {
                        break;
                    }
                    let stage = if total_jobs > 1 {
                        format!("Generating fill {} of {total_jobs}…", index + 1)
                    } else {
                        "Generating local fill…".into()
                    };
                    report_progress(
                        scope,
                        stage,
                        (total_jobs > 1).then_some(index as f32 / total_jobs as f32),
                    );
                    let settings = crate::moebius::Sampling {
                        steps,
                        seed,
                        ..Default::default()
                    };
                    if let Some(fill) = renderer.generate_fill(
                        image.clone(),
                        &current,
                        job.region,
                        job.dabs,
                        job.fill_gaps,
                        &settings,
                    )? {
                        current.display.synthesis.push(fill.clone());
                        fills.push(fill);
                    }
                    report_progress(
                        scope,
                        if total_jobs > 1 {
                            format!("Completed {} of {total_jobs}", index + 1)
                        } else {
                            "Finalizing fill…".into()
                        },
                        Some((index + 1) as f32 / total_jobs.max(1) as f32),
                    );
                }
                Ok(Reply::Generated {
                    load_id,
                    revision,
                    previous: Box::new(edits),
                    recipe_hash: hash,
                    fills,
                    replace: regenerate,
                })
            }
            Work::Export {
                load_id,
                original,
                path,
                image,
                edits,
                options,
            } => run_export(
                backend,
                load_id,
                original,
                path,
                image,
                edits,
                options,
                &report_progress,
            ),
        })();
        let reply = result.unwrap_or_else(|e| {
            let error = if let Some(destination) = destination {
                e.context(destination)
            } else {
                e
            };
            Reply::Error {
                scope,
                message: format!("{error:#}"),
            }
        });
        if tx.send(reply).is_err() {
            break;
        }
        ctx.request_repaint();
        // Opening publishes the editable document first. Source preparation needs
        // only the saved recipe and can finish even if the canvas never gets a frame.
        if let Some((image, edits)) = prepare_after_open {
            // A newer open supersedes this document. A queued render can prepare
            // its own source directly, including any settings already changed.
            queued_work = match rx.try_recv() {
                Ok(work) => Some(work),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => break,
            };
            if matches!(queued_work, Some(Work::Open { .. } | Work::Render { .. })) {
                continue;
            }
            let source = Arc::downgrade(&image);
            reconstruction_progress(scope, crate::corpus::Progress::Tiles([0, 0]));
            if let Err(error) = renderer.prepare_source_with_progress(image, &edits, |progress| {
                reconstruction_progress(scope, progress);
            }) {
                opening_failure = Some(OpeningFailure {
                    source,
                    raw: edits.raw,
                    lens: edits.lens,
                    error,
                });
            }
        }
    }
}

#[expect(clippy::too_many_arguments)]
fn run_export(
    backend: Backend,
    load_id: u64,
    original: PathBuf,
    path: PathBuf,
    image: Arc<SensorImage>,
    edits: Edits,
    options: ExportOptions,
    report_progress: &impl Fn(ErrorScope, String, Option<f32>),
) -> Result<Reply> {
    let scope = ErrorScope::Export(load_id);
    ensure!(
        path.canonicalize().ok().as_ref() != Some(&original.canonicalize()?),
        "Export cannot overwrite the original"
    );
    // Keep verification and resizing identical across both worker entry
    // points, and release all export buffers when the job ends.
    let mut renderer = Renderer::for_export(backend);
    renderer.set_document(original);
    let capture = image.metadata.capture.clone();
    let [w, h] = options.dimensions(&image, &edits);
    let stage = format!("Rendering {w} × {h} px…");
    report_progress(scope, stage.clone(), Some(0.15));
    let rendered =
        renderer.render_with_progress(image, &edits, options.max_edge(), |fraction| {
            report_progress(scope, stage.clone(), Some(0.15 + 0.6 * fraction));
        })?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_uppercase)
        .unwrap_or_else(|| "image".into());
    report_progress(
        scope,
        format!("Encoding {ext} and writing EXIF…"),
        Some(0.75),
    );
    export::write_with_metadata(&path, &rendered, options.space, true, &capture)?;
    report_progress(scope, "Finalizing file…".into(), Some(0.98));
    Ok(Reply::Exported { load_id, path })
}

/// Dedicated background lane for exports so previews and editing stay responsive.
pub(super) fn export_worker(
    rx: mpsc::Receiver<Work>,
    tx: mpsc::Sender<Reply>,
    progress_tx: mpsc::Sender<activity::ProgressUpdate>,
    ctx: egui::Context,
    backend: Backend,
) {
    let report_progress = |scope: ErrorScope, stage: String, fraction: Option<f32>| {
        let _ = progress_tx.send(activity::ProgressUpdate {
            scope,
            stage,
            fraction,
        });
        ctx.request_repaint();
    };
    for work in rx {
        let Work::Export {
            load_id,
            original,
            path,
            image,
            edits,
            options,
        } = work
        else {
            continue;
        };
        let scope = ErrorScope::Export(load_id);
        let destination = format!("Exporting {}", path.display());
        let reply = run_export(
            backend,
            load_id,
            original,
            path,
            image,
            edits,
            options,
            &report_progress,
        )
        .unwrap_or_else(|e| Reply::Error {
            scope,
            message: format!("{:#}", e.context(destination)),
        });
        if tx.send(reply).is_err() {
            break;
        }
        ctx.request_repaint();
    }
}

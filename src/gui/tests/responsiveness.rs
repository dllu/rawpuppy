//! Non-blocking exports, live intermediate previews, draft refinement, cancellation and progress UI.
use super::*;
use std::sync::atomic::Ordering;

fn editor() -> (
    Editor,
    egui::Context,
    mpsc::Receiver<Work>,
    mpsc::Receiver<Work>,
    mpsc::Sender<Reply>,
    mpsc::Sender<activity::ProgressUpdate>,
) {
    let ctx = egui::Context::default();
    let mut app = Editor::new(
        &eframe::CreationContext::_new_kittest(ctx.clone()),
        None,
        None,
        Backend::Cpu,
        false,
    );
    let (tx, work_rx) = mpsc::channel();
    let (export_tx, export_rx) = mpsc::channel();
    let (reply_tx, rx) = mpsc::channel();
    let (progress_tx, progress_rx) = mpsc::channel();
    app.tx = tx;
    app.export_tx = export_tx;
    app.rx = rx;
    app.progress_rx = progress_rx;
    app.image = Some(Arc::new(
        SensorImage::from_rgb(1600, 1200, vec![0.2; 1600 * 1200 * 3]).unwrap(),
    ));
    app.path = Some(PathBuf::from("owned-test.raf"));
    (app, ctx, work_rx, export_rx, reply_tx, progress_tx)
}

fn preview_reply(id: u64, value: u8) -> Reply {
    Reply::Preview {
        id,
        region: [0., 0., 1., 1.],
        size: [2, 2],
        pixels: PreviewPixels::Sdr(vec![value; 16]),
        inspection: test_inspection([2, 2], crate::geometry::FULL_FRAME),
        overlay: None,
        overview: None,
        elapsed: 0.01,
        backend: "test".into(),
        managed_display: true,
    }
}

#[test]
fn intermediate_preview_frames_display_live_while_newer_edits_are_in_flight() {
    let (mut app, ctx, _, _, replies, _) = editor();
    app.changed(); // gen 1
    let g1 = app.generation;
    app.changed(); // gen 2
    let g2 = app.generation;
    app.changed(); // gen 3
    let g3 = app.generation;

    // Older in-flight frame g1 arrives while g3 is already queued: must display live!
    replies.send(preview_reply(g1, 80)).unwrap();
    app.poll(&ctx);
    assert!(app.texture.is_some());
    assert_eq!(app.displayed_generation, g1);

    // Next monotonic frame g2 displays live as well.
    replies.send(preview_reply(g2, 160)).unwrap();
    app.poll(&ctx);
    assert_eq!(app.displayed_generation, g2);

    // Out-of-order older frame g1 must not regress displayed_generation.
    replies.send(preview_reply(g1, 40)).unwrap();
    app.poll(&ctx);
    assert_eq!(app.displayed_generation, g2);

    // Toggling Before advances min_preview_generation so pre-toggle frame g3 is ignored.
    app.set_compare(true);
    let g_compare = app.generation;
    replies.send(preview_reply(g3, 200)).unwrap();
    app.poll(&ctx);
    assert_eq!(app.displayed_generation, g2);

    replies.send(preview_reply(g_compare, 220)).unwrap();
    app.poll(&ctx);
    assert_eq!(app.displayed_generation, g_compare);
}

#[test]
fn interactive_drag_uses_draft_preview_and_refines_to_full_resolution() {
    let (mut app, ctx, work_rx, _, _, _) = editor();
    app.navigator.open = true;
    app.zoom = 2.;
    let run = |app: &mut Editor, time: f64, events: Vec<egui::Event>| {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600., 1200.))),
                time: Some(time),
                events,
                ..Default::default()
            },
            |ui| app.canvas(ui),
        );
        out.textures_delta.clear();
    };
    // Initial non-interactive frame renders at full size with navigator overview.
    run(&mut app, 0., vec![]);
    let initial = work_rx
        .try_iter()
        .find_map(|w| match w {
            Work::Render { size, overview, .. } => Some((size, overview.is_some())),
            _ => None,
        })
        .expect("Missing initial render");
    assert!(initial.0[0].max(initial.0[1]) > 768);
    assert!(initial.1);

    // Dragging the canvas triggers a fast draft preview (<= 768 px, no overview rebuild).
    let rect = app.probe_photo_rect.unwrap();
    let start = rect.center();
    let end = start + Vec2::new(60., 40.);
    run(
        &mut app,
        0.1,
        vec![
            egui::Event::PointerMoved(start),
            egui::Event::PointerButton {
                pos: start,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ],
    );
    run(&mut app, 0.15, vec![egui::Event::PointerMoved(end)]);
    let draft = work_rx
        .try_iter()
        .filter_map(|w| match w {
            Work::Render { size, overview, .. } => Some((size, overview.is_some())),
            _ => None,
        })
        .last()
        .expect("Missing interactive draft render");
    assert!(
        draft.0[0].max(draft.0[1]) <= 768,
        "Expected draft preview <= 768 px, got {:?}",
        draft.0
    );
    assert!(!draft.1, "Draft preview should defer navigator thumbnail");

    // Releasing the pointer and letting settle time pass triggers full-res refinement.
    run(
        &mut app,
        0.2,
        vec![egui::Event::PointerButton {
            pos: end,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    run(&mut app, 0.5, vec![]);
    let refined = work_rx
        .try_iter()
        .filter_map(|w| match w {
            Work::Render { size, overview, .. } => Some((size, overview.is_some())),
            _ => None,
        })
        .last()
        .expect("Missing full-resolution refinement render");
    assert!(refined.0[0].max(refined.0[1]) > 768);
    assert!(refined.1);
}

#[test]
fn background_export_does_not_block_editing_or_previews_and_reports_progress() {
    let (mut app, ctx, work_rx, export_rx, replies, progress_tx) = editor();
    let image = app.image.clone().unwrap();
    let dest = PathBuf::from("/tmp/non-blocking-export.jpg");
    app.start_export(
        PathBuf::from("owned-test.raf"),
        dest.clone(),
        image,
        app.edits.clone(),
        ExportOptions::default(),
    );
    // Foreground UI must NOT be blocked by background export.
    assert!(app.busy.is_none());
    let export_id = app.export_activity.as_ref().expect("Export activity").id;
    assert!(app.has_visible_activity());
    assert!(matches!(export_rx.try_recv().unwrap(), Work::Export { .. }));

    // Editing and preview dispatch still work while export runs.
    let previous = app.edits.clone();
    app.edits.scene.exposure = 1.5;
    app.remember(previous);
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000., 700.))),
            time: Some(0.1),
            ..Default::default()
        },
        |ui| {
            app.workspace(ui);
        },
    );
    out.textures_delta.clear();
    assert!(matches!(work_rx.try_recv().unwrap(), Work::Render { .. }));

    // Out-of-band progress updates advance the export indicator.
    progress_tx
        .send(activity::ProgressUpdate {
            scope: ErrorScope::Export(export_id),
            stage: "Encoding JPEG and writing EXIF…".into(),
            fraction: Some(0.75),
        })
        .unwrap();
    app.poll(&ctx);
    let export = app.export_activity.as_ref().unwrap();
    assert_eq!(export.stage, "Encoding JPEG and writing EXIF…");
    assert_eq!(export.fraction, Some(0.75));

    // Completion clears export activity and reports exported filename.
    replies
        .send(Reply::Exported {
            load_id: export_id,
            path: dest,
        })
        .unwrap();
    app.poll(&ctx);
    assert!(app.export_activity.is_none());
    assert!(app.status.contains("non-blocking-export.jpg"));
}

#[test]
fn cancelling_slow_task_immediately_unlocks_ui_and_discards_late_reply() {
    let (mut app, ctx, _work_rx, _export_rx, replies, _progress_tx) = editor();
    app.load_generation = 7;
    let original = app.edits.clone();
    app.start_perspective(crate::perspective::Mode::Vertical, false, true);
    assert_eq!(app.busy, Some(Busy::Perspective(7)));
    assert!(app.busy_activity.is_some());
    assert!(!app.worker_cancel.load(Ordering::Acquire));

    // Pressing Escape cancels the running background task immediately.
    let mut out = ctx.run_ui(
        egui::RawInput {
            events: vec![egui::Event::Key {
                key: egui::Key::Escape,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        },
        |ui| app.canvas_shortcuts(ui),
    );
    out.textures_delta.clear();

    assert!(app.busy.is_none());
    assert!(app.busy_activity.is_none());
    assert!(app.worker_cancel.load(Ordering::Acquire));

    // Late worker reply is cleanly discarded without mutating edits or history.
    let blank = crate::pipeline::Rendered {
        width: 32,
        height: 32,
        pixels: vec![[0.2; 4]; 32 * 32],
    };
    let mut report = crate::perspective::analyze(
        &blank,
        None,
        &crate::edits::GeometryEdits::default(),
        crate::perspective::Mode::Vertical,
    )
    .unwrap();
    report.solution = Some(crate::edits::GeometryEdits {
        pitch: -12.,
        ..Default::default()
    });
    replies
        .send(Reply::Perspective {
            load_id: 7,
            revision: 0,
            previous: original.clone(),
            report: Box::new(report),
            apply: true,
        })
        .unwrap();
    app.poll(&ctx);
    assert_eq!(app.edits, original);
    assert_eq!(app.history.undo_len(), 0);
}

#[test]
fn double_clicking_slider_track_resets_value_to_default() {
    let ctx = egui::Context::default();
    preferences::apply_style(&ctx, &Default::default());
    let mut exposure = 2.25;
    let mut frame = |time: f64, events: Vec<egui::Event>| {
        let mut rect = Rect::NOTHING;
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(420., 300.))),
                time: Some(time),
                events,
                ..Default::default()
            },
            |ui| {
                rect = sliders::exposure_slider(ui, &mut exposure).rect;
            },
        );
        out.textures_delta.clear();
        rect
    };
    let rect = frame(0., vec![]);
    let track = Pos2::new(rect.center().x, rect.bottom() - 12.);
    for (i, t) in [0.1, 0.15, 0.2, 0.25].into_iter().enumerate() {
        let pressed = i % 2 == 0;
        frame(
            t,
            vec![
                egui::Event::PointerMoved(track),
                egui::Event::PointerButton {
                    pos: track,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
    }
    assert_eq!(exposure, 0.);
}

#[test]
fn export_worker_emits_stage_progress_and_writes_output() {
    let dir = tempfile::tempdir().unwrap();
    let original = dir.path().join("photo.png");
    let destination = dir.path().join("exported.jpg");
    image::RgbImage::from_pixel(24, 16, image::Rgb([100, 120, 140]))
        .save(&original)
        .unwrap();
    let source = Arc::new(SensorImage::open(&original).unwrap());
    let (tx, rx) = mpsc::channel();
    let (reply_tx, reply_rx) = mpsc::channel();
    let (progress_tx, progress_rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        super::export_worker(
            rx,
            reply_tx,
            progress_tx,
            egui::Context::default(),
            Backend::Cpu,
        );
    });
    tx.send(Work::Export {
        load_id: 9,
        original,
        path: destination.clone(),
        image: source,
        edits: Edits::default(),
        options: ExportOptions {
            limit: true,
            long_edge: 12,
            ..Default::default()
        },
    })
    .unwrap();
    let Reply::Exported { load_id, path } = reply_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap()
    else {
        panic!("Expected exported reply");
    };
    assert_eq!(load_id, 9);
    assert_eq!(path, destination);
    assert_eq!(image::image_dimensions(&destination).unwrap(), (12, 8));
    let stages: Vec<_> = progress_rx.try_iter().collect();
    assert!(
        stages.len() >= 2,
        "Expected multi-stage progress updates, got {stages:?}"
    );
    assert!(stages.iter().all(|u| u.scope == ErrorScope::Export(9)));
    assert!(stages[0].stage.contains("12 × 8"));
    assert!(stages.windows(2).all(|s| s[0].fraction <= s[1].fraction));
    drop(tx);
    handle.join().unwrap();
}

#[test]
fn activity_overlays_render_cleanly_in_every_slow_processing_state() {
    let (mut app, ctx, _work_rx, _export_rx, _replies, _progress_tx) = editor();
    let draw = |app: &mut Editor, time: f64| {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280., 800.))),
                time: Some(time),
                ..Default::default()
            },
            |ui| {
                app.workspace(ui);
            },
        );
        out.textures_delta.clear();
        out
    };
    // 1. Decoding on empty canvas
    app.image = None;
    let filename = "2026-02-06-20-39-15_DSCF5964_7311ccfa7d2c591d042ccc978abc9eaf868c3123.raf";
    app.open(PathBuf::from(filename));
    let task = app.busy_activity.as_mut().unwrap();
    task.started -= std::time::Duration::from_secs(54);
    task.stage = "Decoding sensor data and applying camera-specific calibration parameters…".into();
    assert!(app.has_visible_activity());
    draw(&mut app, 0.0); // First pass sizes the floating card.
    let loading = draw(&mut app, 0.1);
    let title = text_rect(&loading, |s| s == "Opening photograph").unwrap();
    let name = loading
        .shapes
        .iter()
        .find_map(|shape| match &shape.shape {
            egui::Shape::Text(text) if text.galley.text() == filename => Some(text),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        name.galley.job.sections[0].format.font_id.family,
        egui::FontFamily::Monospace
    );
    assert!(name.galley.rows.len() > 1);
    for row in &name.galley.rows[..name.galley.rows.len() - 1] {
        let remaining = name.galley.job.wrap.max_width - row.size.x;
        assert!(
            remaining < row.glyphs[0].advance_width + 1.,
            "Underfilled line: {}",
            row.text()
        );
    }
    let stage = text_rect(&loading, |s| s.starts_with("Decoding sensor")).unwrap();
    let elapsed = text_rect(&loading, |s| s.ends_with(" s")).unwrap();
    assert!(
        title.bottom() <= name.pos.y && name.pos.y + name.galley.size().y <= elapsed.top(),
        "Filename must fit between heading and timer"
    );
    assert!(
        stage.right() < elapsed.left(),
        "{stage:?} overlaps {elapsed:?}"
    );

    // 2. Loaded image + Joint AI progress + slow preview + background export
    app.busy = None;
    app.busy_activity = None;
    app.image = Some(Arc::new(
        SensorImage::from_rgb(800, 600, vec![0.3; 800 * 600 * 3]).unwrap(),
    ));
    app.reconstruction_progress = Some(crate::corpus::Progress::Tiles([12, 48]));
    app.export_activity = Some(activity::ExportActivity::new(
        1,
        std::path::Path::new("out.jpg"),
    ));
    draw(&mut app, 0.2);

    // 3. Slow preview refining badge (> 120ms elapsed)
    app.reconstruction_progress = None;
    app.preview_flight = Some(activity::PreviewFlight {
        started: Instant::now() - std::time::Duration::from_millis(250),
        refining: true,
    });
    assert!(app.has_visible_activity());
    draw(&mut app, 0.3);
}

#[test]
fn export_settings_follow_crop_and_are_captured_before_the_dialog_returns() {
    let (mut app, ctx, _work_rx, export_rx, _, _) = editor();
    let image = app.image.clone().unwrap();
    app.edits.geometry.crop = [0., 0., 0.5, 1.];
    app.saved = app.edits.clone();
    let options = ExportOptions {
        limit: true,
        long_edge: 600,
        space: OutputSpace::DisplayP3,
    };
    assert_eq!(
        app.export_options.dimensions(&image, &app.edits),
        [800, 1200]
    );
    assert_eq!(options.dimensions(&image, &app.edits), [400, 600]);
    app.dialog_tx
        .send(DialogResult::ExportPhoto {
            original: app.path.clone().unwrap(),
            image,
            edits: Box::new(app.edits.clone()),
            options,
            destination: Some(PathBuf::from("small.png")),
        })
        .unwrap();
    app.export_options.long_edge = 350;
    app.poll(&ctx);
    let Work::Export {
        image,
        edits,
        options,
        ..
    } = export_rx.try_recv().unwrap()
    else {
        panic!()
    };
    assert_eq!(options.dimensions(&image, &edits), [400, 600]);
    assert_eq!(options.space, OutputSpace::DisplayP3);
    assert!(!app.dirty());
    assert!(!app.history.can_undo());
}

#[test]
fn toolbar_size_and_color_controls_keep_the_popup_anchored_and_edits_clean() {
    let (mut app, ctx, _work_rx, _export_rx, _, _) = editor();
    app.export_options.long_edge = 640;
    let mut time = 0.;
    let mut draw = |events| {
        time += 0.1;
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900., 600.))),
                time: Some(time),
                events,
                ..Default::default()
            },
            |ui| {
                ui.horizontal(|ui| app.export_button(ui));
            },
        );
        out.textures_delta.clear();
        out
    };
    let frame = draw(vec![]);
    let button = text_rect(&frame, |s| s == "Export…").unwrap();
    let mut click = |pos| {
        for pressed in [true, false] {
            draw(vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ]);
        }
        draw(vec![]);
        draw(vec![])
    };
    let menu = click(button.right_center() + Vec2::new(23., 0.));
    let limit = text_rect(&menu, |s| s == "Limit long edge").unwrap();
    let limited = click(limit.center());
    assert_eq!(
        text_rect(&limited, |s| s == "Limit long edge").unwrap(),
        limit
    );
    assert!(text_rect(&limited, |s| s.contains("640 × 480 px")).is_some());
    let colors = click(text_rect(&limited, |s| s == "sRGB").unwrap().center());
    click(text_rect(&colors, |s| s == "Display P3").unwrap().center());
    assert_eq!(app.export_options.space, OutputSpace::DisplayP3);
    assert_eq!(app.export_options.max_edge(), Some(640));
    assert!(!app.dirty());
    assert!(!app.history.can_undo());
    assert!(!app.preview_pending);
}

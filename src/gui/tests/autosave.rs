use super::*;
fn editor() -> (
    Editor,
    egui::Context,
    mpsc::Receiver<Work>,
    mpsc::Sender<Reply>,
) {
    let ctx = egui::Context::default();
    let mut app = Editor::new(
        &eframe::CreationContext::_new_kittest(ctx.clone()),
        None,
        None,
        Backend::Cpu,
        false,
    );
    let (send, requests) = mpsc::channel();
    let (responses, receive) = mpsc::channel();
    app.save_tx = send;
    app.rx = receive;
    app.image = Some(Arc::new(
        SensorImage::from_rgb(4, 3, vec![0.2; 36]).unwrap(),
    ));
    app.path = Some(PathBuf::from("owned-test.raf"));
    (app, ctx, requests, responses)
}
fn tick(app: &mut Editor, ctx: &egui::Context, time: f64) {
    let mut out = ctx.run_ui(
        egui::RawInput {
            time: Some(time),
            ..Default::default()
        },
        |ui| app.autosave_tick(ui.ctx()),
    );
    out.textures_delta.clear();
}
fn saved(reply: &mpsc::Sender<Reply>, work: Work) -> Edits {
    let Work::Save {
        load_id,
        path,
        edits,
    } = work
    else {
        panic!("Expected sidecar snapshot");
    };
    reply
        .send(Reply::Saved {
            load_id,
            path,
            edits: edits.clone(),
        })
        .unwrap();
    edits
}
#[test]
fn autosave_debounces_coalesces_and_saves_undo_without_blocking_rendering() {
    let (mut app, ctx, requests, responses) = editor();
    tick(&mut app, &ctx, 0.);
    assert!(requests.try_recv().is_err());
    let original = app.edits.clone();
    app.edits.scene.exposure = 0.5;
    app.remember(original.clone());
    tick(&mut app, &ctx, 0.1);
    let half = app.edits.clone();
    app.edits.scene.exposure = 1.;
    app.remember(half);
    tick(&mut app, &ctx, 0.3);
    tick(&mut app, &ctx, 0.6);
    assert!(requests.try_recv().is_err());
    app.busy = Some(Busy::Export(0));
    tick(&mut app, &ctx, 0.8);
    let first = requests.try_recv().unwrap();
    app.edits.scene.exposure = 2.;
    app.remember({
        let mut old = app.edits.clone();
        old.scene.exposure = 1.;
        old
    });
    tick(&mut app, &ctx, 0.9);
    tick(&mut app, &ctx, 1.5);
    assert!(requests.try_recv().is_err());
    assert_eq!(saved(&responses, first).scene.exposure, 1.);
    app.poll(&ctx);
    assert!(app.dirty());
    assert_eq!(app.busy, Some(Busy::Export(0)));
    tick(&mut app, &ctx, 1.6);
    assert_eq!(
        saved(&responses, requests.try_recv().unwrap())
            .scene
            .exposure,
        2.
    );
    app.poll(&ctx);
    assert!(!app.dirty());
    app.undo();
    tick(&mut app, &ctx, 2.);
    tick(&mut app, &ctx, 2.5);
    assert_eq!(
        saved(&responses, requests.try_recv().unwrap())
            .scene
            .exposure,
        1.
    );
    app.poll(&ctx);
    assert!(!app.dirty());
    app.changed();
    tick(&mut app, &ctx, 3.);
    tick(&mut app, &ctx, 4.);
    assert!(requests.try_recv().is_err());
}
#[test]
fn a_failed_autosave_stays_dirty_and_manual_retry_can_recover() {
    let (mut app, ctx, requests, responses) = editor();
    app.edits.scene.exposure = 1.;
    tick(&mut app, &ctx, 0.);
    tick(&mut app, &ctx, 1.);
    let Work::Save { load_id, .. } = requests.try_recv().unwrap() else {
        panic!();
    };
    responses
        .send(Reply::Error {
            scope: ErrorScope::Save(load_id),
            message: "Disk full".into(),
        })
        .unwrap();
    app.poll(&ctx);
    assert!(app.dirty() && app.autosave.failed);
    tick(&mut app, &ctx, 2.);
    assert!(requests.try_recv().is_err());
    app.save();
    saved(&responses, requests.try_recv().unwrap());
    app.poll(&ctx);
    assert!(!app.dirty());
}
#[test]
fn serial_writer_is_atomic_and_keeps_original_and_darktable_sidecar_untouched() {
    let dir = tempfile::tempdir().unwrap();
    let original = dir.path().join("photo.raf");
    std::fs::write(&original, b"immutable original").unwrap();
    let darktable = original.with_extension("raf.xmp");
    std::fs::write(&darktable, b"darktable metadata").unwrap();
    let path = sidecar::path_for(&original);
    let (send, receive) = mpsc::channel();
    let (reply, results) = mpsc::channel();
    let writer = std::thread::spawn(move || {
        crate::gui::autosave::save_worker(receive, reply, egui::Context::default())
    });
    for exposure in [0.5, 1., -0.25] {
        let mut edits = Edits::default();
        edits.scene.exposure = exposure;
        send.send(Work::Save {
            load_id: 1,
            path: path.clone(),
            edits,
        })
        .unwrap();
    }
    drop(send);
    writer.join().unwrap();
    assert_eq!(
        results
            .try_iter()
            .filter(|r| matches!(r, Reply::Saved { .. }))
            .count(),
        3
    );
    assert_eq!(sidecar::load(&path).unwrap().scene.exposure, -0.25);
    assert_eq!(std::fs::read(original).unwrap(), b"immutable original");
    assert_eq!(std::fs::read(darktable).unwrap(), b"darktable metadata");
}
#[test]
fn selectable_buttons_do_not_resize_or_move_neighbours_on_hover_or_selection() {
    let (app, ctx, _, _) = editor();
    drop(app);
    let mut baseline = None;
    for n in 0..5 {
        let events = if n == 0 {
            vec![]
        } else {
            vec![egui::Event::PointerMoved(Pos2::new(35., 20.))]
        };
        let mut rects = None;
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(700., 300.))),
                time: Some(n as f64),
                events,
                ..Default::default()
            },
            |ui| {
                ui.horizontal(|ui| {
                    let first = ui.selectable_label(n >= 3, "Perspective");
                    let second = ui.button("Neighbour");
                    rects = Some([first.rect, second.rect]);
                });
            },
        );
        out.textures_delta.clear();
        let rects = rects.unwrap();
        if let Some(baseline) = baseline {
            assert_eq!(rects, baseline);
        } else {
            baseline = Some(rects);
        }
    }
}

#[test]
fn closing_waits_for_export_and_for_the_snapshot_that_restores_an_undo() {
    for export_first in [false, true] {
        let (mut app, ctx, requests, replies) = editor();
        let dest = PathBuf::from("print.png");
        app.export_activity = Some(activity::ExportActivity::new(42, &dest));
        let before = app.edits.clone();
        app.edits.scene.exposure = 2.;
        app.remember(before.clone());
        app.save();
        let stale = requests.try_recv().unwrap();
        app.undo();
        assert!(!app.dirty());
        app.request_close(&ctx);
        assert!(!app.autosave.closing);
        let finish_export = || {
            replies
                .send(Reply::Exported {
                    load_id: 42,
                    path: dest.clone(),
                })
                .unwrap();
        };
        if export_first {
            finish_export();
            app.poll(&ctx);
            assert!(!app.autosave.closing);
        }
        saved(&replies, stale);
        app.poll(&ctx);
        assert!(!app.autosave.closing);
        assert_eq!(saved(&replies, requests.try_recv().unwrap()), before);
        app.poll(&ctx);
        assert_eq!(app.autosave.closing, export_first);
        if !export_first {
            finish_export();
            app.poll(&ctx);
        }
        assert!(app.autosave.closing);
        assert!(!app.dirty());
        assert!(requests.try_recv().is_err());
    }
}

#[test]
fn failed_export_or_keep_editing_cancels_the_pending_close() {
    for failure in [false, true] {
        let (mut app, ctx, requests, replies) = editor();
        let dest = PathBuf::from("print.png");
        app.export_activity = Some(activity::ExportActivity::new(25, &dest));
        app.request_close(&ctx);
        assert!(matches!(app.pending, Some(Pending::Close)));
        assert!(!app.autosave.closing);
        let reply = if failure {
            Reply::Error {
                scope: ErrorScope::Export(25),
                message: "Disk full".into(),
            }
        } else {
            app.cancel_pending();
            Reply::Exported {
                load_id: 25,
                path: dest,
            }
        };
        replies.send(reply).unwrap();
        app.poll(&ctx);
        assert!(!app.autosave.closing);
        assert!(app.pending.is_none());
        assert_eq!(app.error.is_some(), failure);
        assert!(requests.try_recv().is_err());
    }
}

#[test]
fn switching_photos_after_undo_waits_for_the_correction_to_reach_disk() {
    let (mut app, ctx, requests, replies) = editor();
    app.tx = app.save_tx.clone();
    let original = app.edits.clone();
    app.edits.scene.exposure = 0.5;
    app.remember(original.clone());
    app.save();
    app.undo();
    let next = PathBuf::from("next.png");
    app.request_open(next.clone());
    saved(&replies, requests.try_recv().unwrap());
    assert!(requests.try_recv().is_err());
    app.poll(&ctx);
    assert_eq!(saved(&replies, requests.try_recv().unwrap()), original);
    assert!(requests.try_recv().is_err());
    app.poll(&ctx);
    assert!(matches!(requests.try_recv().unwrap(), Work::Open {path,..} if path == next));
}

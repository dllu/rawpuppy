use super::*;
use std::time::{Duration, Instant};

fn editor(path: &Path, name: &str) -> (egui::Context, Editor) {
    let ctx = egui::Context::default();
    let mut app = Editor::new(
        &eframe::CreationContext::_new_kittest(ctx.clone()),
        None,
        None,
        Backend::Cpu,
        false,
    );
    app.image = Some(Arc::new(
        SensorImage::from_rgb(4, 3, vec![0.2; 36]).unwrap(),
    ));
    app.path = Some(path.with_file_name(name));
    app.clipboard.path = Some(path.to_owned());
    (ctx, app)
}

fn finish_job(app: &mut Editor, ctx: &egui::Context) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while app.clipboard.pending.is_some() {
        app.poll_edit_clipboard(ctx);
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn partial_copy_and_paste_between_editors_are_independent_and_undoable() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cache/copied-edits.xmp");
    let (ctx, mut source) = editor(&path, "one & two.png");
    source.edits.scene.exposure = 2.;
    source.edits.geometry.rotation = 10.;
    source.edits.detail.sharpen = 0.7;
    let copied = Modules::from([Section::Light, Section::Detail]);
    source.transfer_modules(&ctx, Action::Copy, copied.clone());
    source.edits.scene.exposure = -1.;
    finish_job(&mut source, &ctx);
    assert!(!source.history.can_undo());
    assert_eq!(source.saved, Edits::default());
    let packet = CopiedEdits::read(&path).unwrap().unwrap();
    assert_eq!(packet.source_name, "one & two.png");
    assert_eq!(packet.modules, copied);
    assert_eq!(packet.edits.geometry.rotation, 0.);
    assert_eq!(packet.edits.scene.exposure, 2.);
    drop(source);

    let (ctx, mut target) = editor(&path, "three.png");
    target.edits.geometry.rotation = -3.;
    target.saved = target.edits.clone();
    target.read_for_paste(&ctx, true);
    finish_job(&mut target, &ctx);
    let picker = target.clipboard.picker.take().unwrap();
    assert_eq!(picker.available, copied);
    assert!(!target.dirty());
    target.transfer_modules(&ctx, picker.action, Modules::from([Section::Detail]));
    let mut partial = target.saved.clone();
    partial.detail.sharpen = 0.7;
    assert_eq!(target.edits, partial);
    assert!(target.preview_pending && target.dirty());
    assert_eq!(target.history.undo_len(), 1);
    target.undo();
    assert!(!target.dirty());
    target.redo();
    assert_eq!(target.edits, partial);

    target.read_for_paste(&ctx, false);
    finish_job(&mut target, &ctx);
    partial.scene.exposure = 2.;
    assert_eq!(target.edits, partial);
    let revision = target.history.revision();
    target.read_for_paste(&ctx, false);
    finish_job(&mut target, &ctx);
    assert_eq!(target.history.revision(), revision);
}

#[test]
fn full_transfer_protects_photo_bound_fills_and_handles_missing_camera_profiles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("copied-edits.xmp");
    let (ctx, mut source) = editor(&path, "source.raf");
    Arc::get_mut(source.image.as_mut().unwrap())
        .unwrap()
        .raw_integer = true;
    source.edits.raw.recover_highlights = true;
    source.edits.lens.mode = LensMode::EmbeddedV1;
    source.edits.geometry.rotation = 3.;
    source.edits.scene.exposure = 1.;
    source.edits.scene.graduated.exposure = -1.;
    source.edits.scene.illuminant = crate::calibration::Illuminant::Camera;
    source.edits.scene.mixer[0][1] = 0.1;
    source.edits.tone.saturation = 1.15;
    source.edits.detail.local_contrast = 0.5;
    source.edits.display.curve.insert(1, [0.5, 0.6]);
    source.edits.display.shadows[0] = 0.4;
    source.edits.display.split_strength = 0.2;
    source.edits.display.retouch.push(Retouch {
        source: [0.1; 2],
        target: [0.5; 2],
        radius: 0.05,
        feather: 0.5,
        opacity: 0.75,
        mode: RetouchMode::Heal,
    });
    let hash = "1".repeat(64);
    let fill = crate::synthesis::GeneratedFill {
        region: [0., 0., 1., 1.],
        dabs: vec![],
        fill_gaps: true,
        feather: 0.,
        steps: 10,
        seed: 1,
        sampling: Default::default(),
        harmonization: Default::default(),
        asset: format!("{hash}.exr"),
        sha256: hash.clone(),
        source_sha256: hash.clone(),
        source_color_revision: 0,
        recipe_sha256: hash,
        model: "moebius-scene-2026-v1".into(),
    };
    source.edits.display.synthesis.push(fill.clone());
    source.select_or_transfer(&ctx, Action::Copy, false);
    finish_job(&mut source, &ctx);
    let packet = CopiedEdits::read(&path).unwrap().unwrap();
    assert!(packet.edits.display.synthesis.is_empty());
    assert_eq!(packet.modules.len(), MODULES.len());
    assert_eq!(packet.edits.raw, source.edits.raw);

    let (ctx, mut target) = editor(&path, "target.jpg");
    Arc::get_mut(target.image.as_mut().unwrap())
        .unwrap()
        .metadata
        .camera_to_xyz = None;
    target
        .edits
        .display
        .synthesis
        .push(crate::synthesis::GeneratedFill { seed: 2, ..fill });
    let previous = target.edits.clone();
    target.read_for_paste(&ctx, false);
    finish_job(&mut target, &ctx);
    let mut expected = source.edits;
    expected
        .display
        .synthesis
        .clone_from(&previous.display.synthesis);
    expected.raw = previous.raw.clone();
    expected.lens = previous.lens.clone();
    expected.scene.illuminant = previous.scene.illuminant;
    assert_eq!(target.edits, expected);
    assert!(
        target
            .status
            .contains("kept this photo’s lens profile and illuminant")
    );
    target.undo();
    assert_eq!(target.edits, previous);
}

#[test]
fn missing_invalid_and_late_clipboard_reads_leave_the_document_alone() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("copied-edits.xmp");
    let (ctx, mut app) = editor(&path, "target.png");
    app.read_for_paste(&ctx, false);
    finish_job(&mut app, &ctx);
    assert!(app.error.is_none() && app.status.contains("first"));
    fs::write(&path, "<broken>").unwrap();
    app.read_for_paste(&ctx, true);
    finish_job(&mut app, &ctx);
    assert!(app.error.take().is_some());
    assert!(app.clipboard.picker.is_none());

    let mut edits = Edits::default();
    edits.scene.exposure = 2.;
    CopiedEdits::capture("source".into(), &edits, Modules::from([Section::Light]))
        .write(&path)
        .unwrap();
    app.read_for_paste(&ctx, false);
    app.load_generation += 1;
    finish_job(&mut app, &ctx);
    assert_eq!(app.edits, app.saved);
    assert!(!app.history.can_undo());
}

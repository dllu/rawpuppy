use rawpuppy::{
    edits::{Edits, ReconstructionPreset},
    input::SensorImage,
    render::{Backend, Renderer},
};
use std::sync::Arc;

fn sensor(pattern: &str, width: usize, height: usize, rgb: [f32; 3]) -> SensorImage {
    let mut image = SensorImage::from_rgb(width, height, vec![0.; width * height * 3]).unwrap();
    let cfa = rawler::CFA::new(pattern);
    image.data = (0..width * height)
        .map(|i| rgb[cfa.color_at(i / width, i % width)])
        .collect();
    image.cpp = 1;
    image.cfa = Some(cfa);
    image
}
#[test]
fn malformed_and_non_bayer_sensors_are_rejected_before_inference() {
    let mut source = sensor("RGGB", 13, 15, [0.1; 3]);
    source.data.pop();
    assert!(rawpuppy::corpus::reconstruct(&source, false, 100).is_err());
    source.cfa = Some(rawler::CFA::new("GRGGBGBGBRGRGRGGBGGBGGRGRGRBGBGBGGRG"));
    assert!(rawpuppy::corpus::reconstruct(&source, false, 100).is_err());
}

#[test]
#[ignore = "requires the installed Fast and Quality reconstruction models"]
fn both_presets_anchor_smooth_camera_rgb_to_the_active_bayer_samples() {
    let levels = [1. / 256., 1. / 128., 1. / 64.];
    let mut source = sensor("GRBG", 385, 389, levels);
    source.origin = [1, 3];
    source.active = [381, 383];
    source.metadata.iso = Some(2500);
    let source = Arc::new(source);
    let mut renderer = Renderer::new(Backend::Auto);
    let mut edits = Edits::default();
    for preset in [ReconstructionPreset::Fast, ReconstructionPreset::Quality] {
        edits.raw.reconstruction_preset = preset;
        let result = renderer.prepare_source(source.clone(), &edits).unwrap();
        for y in 150..230 {
            for x in 150..230 {
                let offset = 3 * (385 * y + x);
                for (actual, measured) in result.data[offset..offset + 3].iter().zip(levels) {
                    assert!(
                        (actual - measured).abs() < 2e-7,
                        "{preset:?} at ({x}, {y}): {actual} vs {measured}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires the installed Fast and Quality reconstruction models"]
fn switching_presets_reconstructs_the_same_source_with_the_selected_weights() {
    let (w, h) = (53, 51);
    let mut source = sensor("RGGB", w, h, [0.; 3]);
    source.data = (0..w * h)
        .map(|i| ((i * 59 + i / w * 17) % 251) as f32 / 512.)
        .collect();
    source.metadata.as_shot = [2., 1., 1.4];
    source.metadata.iso = Some(1600);
    let source = Arc::new(source);
    let mut renderer = Renderer::new(Backend::Auto);
    let mut edits = Edits::default();
    let fast = renderer.prepare_source(source.clone(), &edits).unwrap();
    edits.raw.reconstruction_preset = ReconstructionPreset::Quality;
    let quality = renderer.prepare_source(source.clone(), &edits).unwrap();
    assert_ne!(fast.data, quality.data);
    // Camera RGB from the upstream Quality release, using its CPU FP32 reference.
    for (x, y, expected) in [
        (0, 0, [0.049715, 0.061914, 0.105289]),
        (13, 16, [0.201392, 0.214981, 0.231234]),
        (27, 19, [0.088547, 0.099362, 0.148679]),
        (39, 43, [0.243544, 0.317691, 0.341257]),
        (52, 50, [0.229804, 0.253272, 0.380343]),
    ] {
        let index = 3 * (y * w + x);
        for (actual, reference) in quality.data[index..index + 3].iter().zip(expected) {
            assert!(
                (actual - reference).abs() < 0.002,
                "Quality at ({x}, {y}): {actual} vs {reference}"
            );
        }
    }
    edits.raw.reconstruction_preset = ReconstructionPreset::Fast;
    assert_eq!(
        renderer
            .prepare_source(source.clone(), &edits)
            .unwrap()
            .data,
        fast.data
    );
    edits.raw.reconstruction_preset = ReconstructionPreset::Quality;
    assert_eq!(
        renderer.prepare_source(source, &edits).unwrap().data,
        quality.data
    );
}

#[test]
#[ignore = "requires the installed AI reconstruction runtime and DINO backbone"]
fn joint_model_tracks_phase_clipping_hot_pixels_and_iso() {
    for pattern in ["RGGB", "BGGR", "GRBG", "GBRG"] {
        let mut source = sensor(pattern, 35, 39, [0.08, 0.12, 0.2]);
        source.raw_integer = true;
        source.origin = [1, 3];
        source.active = [31, 33];
        let pristine = rawpuppy::corpus::reconstruct(&source, false, 100).unwrap();
        source.data[16 * 35 + 16] = 1.;
        let fixed = rawpuppy::corpus::reconstruct(&source, true, 100).unwrap();
        assert_eq!(pristine.data, fixed.data);
        let noisy = rawpuppy::corpus::reconstruct(&source, false, 6400).unwrap();
        let lower_iso = rawpuppy::corpus::reconstruct(&source, false, 100).unwrap();
        assert_ne!(noisy.data[..35 * 39 * 3], lower_iso.data[..35 * 39 * 3]);
        assert_eq!(noisy.data[35 * 39 * 3..], lower_iso.data[35 * 39 * 3..]);
        let location = [0.5, 0.4];
        assert_eq!(fixed.clipping_mask(location, &Default::default()), 0);
        assert_eq!(
            noisy.clipping_mask(location, &Default::default()),
            1 << source.cfa.as_ref().unwrap().color_at(16, 16)
        );
        let cached = rawpuppy::corpus::reconstruct(&source, false, 6400).unwrap();
        assert_eq!(noisy.data, cached.data);
        assert_eq!(source.data[16 * 35 + 16], 1.);
    }
}

use rawpuppy::input::SensorImage;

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
#[ignore = "requires the installed Native Corpus runtime and DINO backbone"]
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

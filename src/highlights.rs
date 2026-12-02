//! Sensor highlight recovery and confidence in the color of bright RAW samples.
pub const MASK_THRESHOLD: f32 = 0.98;
pub const FULL_THRESHOLD: f32 = 0.995;

/// Intact channels remain exact. A clipped channel is a lower bound, so its
/// estimate can only increase it. With no intact channel, use a neutral estimate
/// at the largest white-balanced lower bound. This does not recover lost detail.
pub fn recover(rgb: [f32; 3], mask: [f32; 3], white: [f32; 3]) -> [f32; 3] {
    if mask == [0.; 3] {
        return rgb;
    }
    let balanced: [f32; 3] = std::array::from_fn(|c| rgb[c] * white[c]);
    let mut sum = 0.;
    let mut count = 0.;
    for (c, value) in balanced.iter().enumerate() {
        let valid = 1. - mask[c];
        sum += value * valid;
        count += valid;
    }
    let lower = balanced.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let target = if count > 0. {
        lower + count.min(1.) * (sum / count - lower)
    } else {
        lower
    };
    std::array::from_fn(|c| {
        if mask[c] == 0. {
            rgb[c]
        } else {
            let t = ((rgb[c] - MASK_THRESHOLD) / (FULL_THRESHOLD - MASK_THRESHOLD)).clamp(0., 1.);
            rgb[c] + mask[c] * t * t * (3. - 2. * t) * (target / white[c] - rgb[c]).max(0.)
        }
    })
}

/// Near sensor white, a channel can be a lower bound even when a reconstruction
/// returns more than 1. Only a dimmer channel with headroom can then establish
/// a difference in color. Work before exposure, calibration and highlight recovery.
pub(crate) fn purity_confidence(camera: [f32; 3], white: [f32; 3]) -> f32 {
    let peak = |[r, g, b]: [f32; 3]| r.max(g).max(b);
    if peak(camera) <= PURITY_KNEE {
        return 1.;
    }
    let risk = camera.map(|v| smooth_unit((v - PURITY_KNEE) / (1. - PURITY_KNEE)));
    let balanced = std::array::from_fn(|c| camera[c] * white[c]);
    let top = peak(balanced);
    let difference = std::array::from_fn(|c| (1. - risk[c]) * (1. - balanced[c] / top));
    1. - peak(risk) * (1. - chroma_weight(peak(difference)))
}

// Last half stop before nominal sensor white.
pub(crate) const PURITY_KNEE: f32 = std::f32::consts::FRAC_1_SQRT_2;

pub(crate) fn smooth_unit(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

pub(crate) fn chroma_weight(chroma: f32) -> f32 {
    smooth_unit((chroma - 0.15) / 0.65)
}

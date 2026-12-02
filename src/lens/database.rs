//! Resolve calibration once during RAW decode. The renderer only sees polynomials
//! in its native coordinates (radius 1 at the corner of the active image).
use super::{LensPolynomials, LensfunProfile};
use crate::input::Metadata;
use lensfun::{Database, DistortionModel, Lens, TcaModel, VignettingModel};
use std::sync::LazyLock;

static DATABASE: LazyLock<Result<Database, lensfun::Error>> = LazyLock::new(Database::load_bundled);

pub(crate) fn lookup(
    meta: &Metadata,
    distance: Option<f32>,
) -> anyhow::Result<Option<LensfunProfile>> {
    let Some(focal) = meta.focal_length_mm else {
        return Ok(None);
    };
    let db = DATABASE
        .as_ref()
        .map_err(|e| anyhow::anyhow!("Loading Lensfun database: {e}"))?;
    let cameras = db.find_cameras(Some(&meta.make), &meta.model);
    let camera = cameras
        .iter()
        .copied()
        .find(|c| c.model.eq_ignore_ascii_case(&meta.model))
        .or_else(|| (cameras.len() == 1).then(|| cameras[0]));
    let Some(crop) = camera
        .map(|c| c.crop_factor)
        .or_else(|| meta.focal_length_35mm.map(|f| f / focal))
        .filter(|c| c.is_finite() && *c > 0.)
    else {
        return Ok(None);
    };

    let names = [meta.capture.lens_model(), meta.lens_model.as_deref()];
    let lens = names
        .into_iter()
        .flatten()
        .find_map(|name| find_lens(db, camera, crop, name.trim()))
        .or_else(|| find_lens(db, camera, crop, ""));
    let Some(lens) = lens else { return Ok(None) };
    let coefficients = coefficients(lens, crop, focal, meta.aperture, distance.unwrap_or(1000.));
    Ok((!coefficients.is_empty()).then(|| LensfunProfile {
        maker: lens.maker.clone(),
        model: lens.model.clone(),
        coefficients,
    }))
}

fn find_lens<'a>(
    db: &'a Database,
    camera: Option<&lensfun::Camera>,
    crop: f32,
    name: &str,
) -> Option<&'a Lens> {
    let fixed_mount =
        camera.is_some_and(|c| c.mount.starts_with(|ch: char| ch.is_ascii_lowercase()));
    if name.is_empty() && !fixed_mount {
        return None;
    }
    let mut candidates = db.find_lenses(camera, name);
    // EXIF may prefix the maker where the database stores it separately.
    if candidates.is_empty()
        && let Some((maker, model)) = name.split_once(' ')
    {
        candidates = db.find_lenses(camera, model);
        candidates.retain(|l| l.maker.eq_ignore_ascii_case(maker));
    }
    let query = lensfun::FuzzyStrCmp::new(name, true);
    if candidates.is_empty() && !name.is_empty() {
        candidates = db.find_lenses(camera, "");
        candidates.retain(|l| {
            l.model_localized
                .values()
                .any(|alias| query.compare(alias) == 100)
        });
    }
    // A compact camera's private mount identifies its built-in lens even if
    // EXIF supplies no lens name. Exclude the converter variants.
    if fixed_mount && name.is_empty() {
        candidates.retain(|l| {
            l.model_localized
                .get("en")
                .is_some_and(|s| s == "fixed lens")
        });
    }
    candidates.retain(|l| crop >= 0.96 * l.crop_factor);
    // Prefer an exact model. Otherwise accept a strict Lensfun word match only
    // when all candidates identify the same lens (calibration crops may differ).
    let exact = |l: &&Lens| {
        query.compare(&l.model) == 100
            || query.compare(&format!("{} {}", l.maker, l.model)) == 100
            || lensfun::FuzzyStrCmp::new(&format!("{} {name}", l.maker), true).compare(&l.model)
                == 100
    };
    if candidates.iter().any(exact) {
        candidates.retain(exact);
    }
    let identity = *candidates.first()?;
    if candidates
        .iter()
        .any(|l| l.model != identity.model || l.maker != identity.maker)
    {
        return None;
    }
    candidates.into_iter().min_by(|a, b| {
        (crop - a.crop_factor)
            .abs()
            .total_cmp(&(crop - b.crop_factor).abs())
    })
}

fn coefficients(
    lens: &Lens,
    crop: f32,
    focal: f32,
    aperture: Option<f32>,
    distance: f32,
) -> LensPolynomials {
    // Convert from the calibration's half short side (geometry/TCA) or
    // half diagonal (PA) to the photographed frame's half diagonal.
    let diagonal = lens.crop_factor / crop;
    let side = diagonal * lens.aspect_ratio.hypot(1.);
    let distortion = lens
        .interpolate_distortion(focal)
        .and_then(|c| match c.model {
            DistortionModel::None => None,
            DistortionModel::Poly3 { k1 } => {
                Some([0., k1 * side.powi(2) / (1. - k1).powi(3), 0., 0.])
            }
            DistortionModel::Poly5 { k1, k2 } => {
                Some([0., k1 * side.powi(2), 0., k2 * side.powi(4)])
            }
            DistortionModel::Ptlens { a, b, c } => {
                // Lensfun preserves paraxial magnification. The PTLens linear
                // coefficient d is absorbed into the radius and all three terms.
                let d = 1. - a - b - c;
                Some([
                    c * side / d.powi(2),
                    b * side.powi(2) / d.powi(3),
                    a * side.powi(3) / d.powi(4),
                    0.,
                ])
            }
        });
    let tca = lens.interpolate_tca(focal).and_then(|c| match c.model {
        TcaModel::None => None,
        TcaModel::Linear { kr, kb } => Some([[kr, 0., 0.], [kb, 0., 0.]]),
        TcaModel::Poly3 { red, blue } => {
            Some([red, blue].map(|[v, c, b]| [v, c * side, b * side.powi(2)]))
        }
    });
    let vignette = aperture
        .and_then(|a| lens.interpolate_vignetting(focal, a, distance))
        .and_then(|c| match c.model {
            VignettingModel::None => None,
            VignettingModel::Pa { k1, k2, k3 } => Some([
                k1 * diagonal.powi(2),
                k2 * diagonal.powi(4),
                k3 * diagonal.powi(6),
            ]),
        });
    // Some database fits cross zero near the corner (e.g. the 35mm DX Nikkor
    // at f/22). Keep the other corrections usable when one fit is unphysical.
    let radii = (0..super::LUT_SAMPLES)
        .map(|i| i as f32 * super::MAX_RADIUS2 / (super::LUT_SAMPLES - 1) as f32);
    let positive = |v: f32| v.is_finite() && v > 0.;
    let distortion = distortion.filter(|p| {
        radii
            .clone()
            .all(|r2| positive(super::radial_scale(*p, r2.sqrt())))
    });
    let tca = tca.filter(|channels| {
        radii.clone().all(|r2| {
            let r = r2.sqrt();
            let source = r * distortion.map_or(1., |p| super::radial_scale(p, r));
            channels.iter().all(|p| {
                positive(super::channel_scale(*p, r)) && positive(super::channel_scale(*p, source))
            })
        })
    });
    let vignette = vignette.filter(|p| {
        radii
            .clone()
            .all(|r2| positive(1. / super::transmission(*p, r2)))
    });
    LensPolynomials {
        distortion,
        tca,
        vignette,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        edits::LensMode,
        input::SensorImage,
        lens::{Correction, LensProfile},
    };
    use lensfun::Modifier;

    #[test]
    fn gfx_match_uses_exposure_metadata_and_requires_lens_identity() {
        let mut meta = SensorImage::from_rgb(1, 1, vec![0.; 3]).unwrap().metadata;
        meta.make = "FUJIFILM".into();
        meta.model = "GFX 50R".into();
        meta.lens_model = Some("GF45mmF2.8 R WR".into());
        meta.focal_length_mm = Some(45.);
        meta.aperture = Some(2.8);
        let matched = lookup(&meta, None).unwrap().unwrap();
        assert_eq!(matched.model, "GF45mmF2.8 R WR");
        let p = matched.coefficients;
        assert!(p.distortion.is_some() && p.tca.is_some());
        assert_eq!(p.vignette.unwrap(), [-1.614, 1.3877, -0.517]);
        let close = lookup(&meta, Some(0.45)).unwrap().unwrap();
        assert_ne!(close.coefficients.vignette, p.vignette);
        meta.aperture = None;
        let no_aperture = lookup(&meta, None).unwrap().unwrap().coefficients;
        assert_eq!(no_aperture.distortion, p.distortion);
        assert_eq!(no_aperture.tca, p.tca);
        assert!(no_aperture.vignette.is_none());
        for missing in [None, Some("Unknown lens".to_owned()), Some("mm".to_owned())] {
            meta.lens_model = missing;
            assert!(lookup(&meta, None).unwrap().is_none());
        }
        meta.make = "Sony".into();
        meta.model = "ILCE-7RM2".into();
        meta.focal_length_mm = Some(18.);
        meta.lens_model = Some("Batis 18mm F2.8".into());
        assert_eq!(
            lookup(&meta, None).unwrap().unwrap().model,
            "Zeiss Batis 2.8/18"
        );
        meta.make = "Canon".into();
        meta.model = "EOS 5D Mark IV".into();
        meta.lens_model = Some("EF24-70mm f/2.8L USM".into());
        meta.focal_length_mm = Some(35.);
        assert_eq!(
            lookup(&meta, None).unwrap().unwrap().model,
            "Canon EF 24-70mm f/2.8L USM"
        );
        meta.model = "PowerShot G12".into();
        meta.lens_model = None;
        meta.focal_length_mm = Some(7.);
        assert!(
            lookup(&meta, None)
                .unwrap()
                .unwrap()
                .coefficients
                .distortion
                .is_some()
        );
    }

    #[test]
    fn composed_lut_matches_lensfun_modifier_at_sensor_coordinates() {
        // Covers every distortion/TCA model in the bundled database, an
        // interpolated zoom, off-grid aperture/distance and a smaller sensor.
        let db = DATABASE.as_ref().unwrap();
        for (name, focal, aperture, distance) in [
            ("GF45mmF2.8 R WR", 45., 3.7, 4.),
            ("Canon PowerShot G12 & compatibles (Standard)", 7., 3.5, 3.),
            ("E 24mm f/1.8 ZA", 24., 2.8, 10.),
            ("Schneider 80mm Xenotar f/2.8", 80., 2.8, 10.),
        ] {
            let lens = db.lenses.iter().find(|l| l.model == name).unwrap();
            let crop = 1.2 * lens.crop_factor;
            let coefficients = coefficients(lens, crop, focal, Some(aperture), distance);
            let profile = LensProfile {
                lensfun: Some(LensfunProfile {
                    maker: lens.maker.clone(),
                    model: name.into(),
                    coefficients,
                }),
                ..Default::default()
            };
            let mut edits = profile.defaults(LensMode::Auto);
            edits.auto_frame = false;
            let (w, h) = (981, 763);
            let lut = Correction::compile(Some(&profile), &edits, w, h).unwrap();
            let mut reference = Modifier::new(lens, focal, crop, w as u32, h as u32, false);
            reference.enable_distortion_correction(lens);
            reference.enable_tca_correction(lens);
            reference.enable_vignetting_correction(lens, aperture, distance);
            let center = [(w - 1) as f32 / 2., (h - 1) as f32 / 2.];
            for (x, y) in [
                (2., 5.),
                (101., 290.),
                (399., 688.),
                (713., 102.),
                (900., 750.),
            ] {
                let radius2 = |x: f32, y: f32| {
                    4. * ((x - center[0]).powi(2) + (y - center[1]).powi(2))
                        / (w * w + h * h) as f32
                };
                let r2 = radius2(x, y);
                let mut green = [x, y];
                reference.apply_geometry_distortion(x, y, 1, 1, &mut green);
                let mut channels = [green[0], green[1], green[0], green[1], green[0], green[1]];
                reference.apply_subpixel_distortion(green[0], green[1], 1, 1, &mut channels);
                for (xy, component) in channels.as_chunks::<2>().0.iter().zip([2, 0, 3]) {
                    let scale = lut.lookup(r2, component);
                    assert!(
                        (center[0] + (x - center[0]) * scale - xy[0]).abs() < 0.001,
                        "{name} {xy:?}"
                    );
                    assert!(
                        (center[1] + (y - center[1]) * scale - xy[1]).abs() < 0.001,
                        "{name} {xy:?}"
                    );
                    let mut pixel = [1.];
                    reference.apply_color_modification_f32(&mut pixel, xy[0], xy[1], 1, 1, 1);
                    assert!(
                        (lut.lookup(radius2(xy[0], xy[1]), 1) - pixel[0]).abs() < 0.00002,
                        "{name}"
                    );
                }
            }
        }
    }
}

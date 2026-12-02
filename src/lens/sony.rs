//! Sony ARW correction tables in the unencrypted raw image SubIFD.
use super::{LensProfile, RadialTable};
use anyhow::{Result, ensure};
use rawler::{
    formats::tiff::{GenericTiffReader, IFD, Value, reader::TiffReader},
    rawsource::RawSource,
    tags::TiffCommonTag,
};

pub(crate) fn read(
    source: &RawSource,
    width: usize,
    height: usize,
    warnings: &mut Vec<String>,
) -> Result<Option<LensProfile>> {
    let tiff = GenericTiffReader::new_with_buffer(source.buf(), 0, 0, Some(1))?;
    let Some(raw) = tiff.root_ifd().get_sub_ifd(TiffCommonTag::SubIFDs) else {
        return Ok(None);
    };
    let radius = (width as f32).hypot(height as f32) * 0.5;
    let profile = from_ifd(raw, radius, warnings);
    Ok((profile != LensProfile::default()).then_some(profile))
}

fn from_ifd(raw: &IFD, radius: f32, warnings: &mut Vec<String>) -> LensProfile {
    let mut values = |tag, count| match samples(raw, tag, count) {
        Ok(samples) => samples,
        Err(e) => {
            warnings.push(format!("Sony tag {tag:#06x}: {e}"));
            None
        }
    };
    let distortion = values(0x7037, 16).map(|v| table(radius, v, |n| n * (100. / 16384.)));
    let vignette = values(0x7032, 16).map(|v| {
        table(radius, v, |n| {
            100. * (0.5 - 0.5 * (n / 8192.).exp2()).exp2()
        })
    });
    let tca = values(0x7035, 32);
    let channel = |v: &[i16]| table(radius, v, |n| n / 2097152.);
    LensProfile {
        distortion,
        vignette,
        red_ca: tca.map(|v| channel(&v[..16])),
        blue_ca: tca.map(|v| channel(&v[16..])),
        ..Default::default()
    }
}

fn samples(ifd: &IFD, tag: u16, count: usize) -> Result<Option<&[i16]>> {
    let Some(entry) = ifd.get_entry(tag) else {
        return Ok(None);
    };
    // The preceding SHORT is the camera's JPEG correction setting. Only its
    // "parameters unavailable" sentinel invalidates the table for a raw.
    if let Some(Value::Short(flags)) = ifd.get_entry(tag - 1).map(|e| &e.value)
        && matches!(flags.first(), Some(255 | 511))
    {
        return Ok(None);
    }
    let Value::SShort(v) = &entry.value else {
        anyhow::bail!("Expected signed 16-bit samples")
    };
    ensure!(
        v.len() == count + 1 && v[0] == count as i16,
        "Unsupported Sony correction table layout"
    );
    if tag == 0x7037 {
        ensure!(
            v[1..].iter().all(|&n| n > -16384),
            "Nonpositive Sony distortion scale"
        );
    }
    Ok(Some(&v[1..]))
}

fn table(radius_pixels: f32, samples: &[i16], convert: impl Fn(f32) -> f32) -> RadialTable {
    // Extend the first measured value to the optical center. Real sample
    // positions start half a bin out and extend slightly beyond the corner.
    let mut knots = Vec::with_capacity(1 + samples.len());
    knots.push([0., convert(f32::from(samples[0]))]);
    knots.extend(samples.iter().enumerate().map(|(i, &n)| {
        [
            (i as f32 + 0.5) / (samples.len() - 1) as f32,
            convert(f32::from(n)),
        ]
    }));
    RadialTable {
        radius_pixels,
        knots,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawler::formats::tiff::Entry;

    #[test]
    fn raw_ifd_curves_have_the_sony_units_and_fail_independently() {
        let mut raw = IFD::default();
        let entries = [
            (0x7037, Value::SShort([vec![16], vec![256; 16]].concat())),
            (0x7036, Value::Short(vec![0])),
            (
                0x7035,
                Value::SShort([vec![32], vec![512; 16], vec![-128; 16]].concat()),
            ),
            (0x7032, Value::SShort([vec![16], vec![8192; 16]].concat())),
        ];
        for (tag, value) in entries {
            raw.entries.insert(
                tag,
                Entry {
                    tag,
                    value,
                    embedded: None,
                },
            );
        }
        let mut warnings = Vec::new();
        let p = from_ifd(&raw, 4000., &mut warnings);
        assert!(warnings.is_empty());
        assert_eq!(p.distortion.unwrap().knots[1], [0.5 / 15., 1.5625]);
        assert_eq!(p.red_ca.unwrap().knots[0][1], 512. / 2097152.);
        assert_eq!(p.blue_ca.unwrap().knots[0][1], -128. / 2097152.);
        assert!((p.vignette.unwrap().knots[16][1] - 100. / 2_f32.sqrt()).abs() < 1e-5);
        raw.entries.get_mut(&0x7037).unwrap().value = Value::SShort(vec![16; 16]);
        let partial = from_ifd(&raw, 4000., &mut warnings);
        assert_eq!(warnings.len(), 1);
        assert!(
            partial.distortion.is_none()
                && partial.vignette.is_some()
                && partial.has_chromatic_aberration()
        );
        raw.entries.get_mut(&0x7036).unwrap().value = Value::Short(vec![255]);
        assert!(samples(&raw, 0x7037, 16).unwrap().is_none());
    }
}

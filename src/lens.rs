//! Compile embedded camera tables and Lensfun calibration into one radial lookup.
mod database;
pub(crate) mod sony;
use crate::edits::{LensEdits, LensMode};
use anyhow::{Context, Result, bail, ensure};
pub(crate) use database::lookup as lookup_lensfun;
use rawler::{
    decoders::raf::FujiIFD,
    formats::tiff::{IFD, SRational, Value},
    rawsource::RawSource,
};
use serde::{Deserialize, Serialize};

pub const LUT_SAMPLES: usize = 4097;
pub const MAX_RADIUS2: f32 = 1.25;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RadialTable {
    /// The header stores this pixel radius in its numerator, not n/d.
    pub radius_pixels: f32,
    /// Manufacturer-normalized radius and manufacturer value, in increasing radius.
    pub knots: Vec<[f32; 2]>,
}

/// Effective Lensfun coefficients in half-diagonal units, shared with the editor.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct LensPolynomials {
    /// Scale = 1 + a r + b r² + c r³ + d r⁴.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distortion: Option<[f32; 4]>,
    /// Red and blue scales = v + c r + b r² at the distorted green position.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tca: Option<[[f32; 3]; 2]>,
    /// Transmission = 1 + k1 r² + k2 r⁴ + k3 r⁶ at the source position.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vignette: Option<[f32; 3]>,
}

fn radial_scale([a, b, c, d]: [f32; 4], r: f32) -> f32 {
    1. + r * (a + r * (b + r * (c + r * d)))
}

fn channel_scale([v, c, b]: [f32; 3], r: f32) -> f32 {
    v + r * (c + r * b)
}

fn transmission([k1, k2, k3]: [f32; 3], r2: f32) -> f32 {
    let x = r2.min(1.);
    1. + x * (k1 + x * (k2 + x * k3))
}

impl LensPolynomials {
    const IDENTITY: Self = Self {
        distortion: Some([0.; 4]),
        tca: Some([[1., 0., 0.]; 2]),
        vignette: Some([0.; 3]),
    };

    pub fn is_empty(&self) -> bool {
        self == &Self::default()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LensfunProfile {
    pub maker: String,
    pub model: String,
    pub coefficients: LensPolynomials,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct LensProfile {
    pub distortion: Option<RadialTable>,
    pub red_ca: Option<RadialTable>,
    pub blue_ca: Option<RadialTable>,
    pub vignette: Option<RadialTable>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lensfun: Option<LensfunProfile>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Calibration<E, P> {
    Embedded(E),
    Polynomial(P),
}

impl<E, P> Calibration<E, P> {
    fn coefficients(self) -> Option<P> {
        match self {
            Self::Embedded(_) => None,
            Self::Polynomial(p) => Some(p),
        }
    }
}

/// Calibration on the observed green grid, before distortion or automatic framing.
pub(crate) type CaSeed = Calibration<[RadialTable; 2], [[f32; 3]; 2]>;

struct Selected<'a> {
    distortion: Option<Calibration<&'a RadialTable, [f32; 4]>>,
    tca: Option<Calibration<[&'a RadialTable; 2], [[f32; 3]; 2]>>,
    vignette: Option<Calibration<&'a RadialTable, [f32; 3]>>,
}

impl LensMode {
    fn select<E, P>(
        self,
        table: Option<E>,
        polynomial: Option<P>,
        custom: Option<P>,
    ) -> Option<Calibration<E, P>> {
        let embedded = table.map(Calibration::Embedded);
        let lensfun = polynomial.map(|p| Calibration::Polynomial(custom.unwrap_or(p)));
        match self {
            Self::Off => None,
            Self::Lensfun | Self::Manual => lensfun,
            Self::EmbeddedV1 => embedded,
            Self::Auto => embedded.or(lensfun),
        }
    }
}

impl LensProfile {
    pub(crate) fn ca_seed(&self, edits: &LensEdits) -> Result<Option<CaSeed>> {
        if edits.mode == LensMode::Off || !edits.chromatic_aberration {
            return Ok(None);
        }
        let calibration = self
            .select(edits.mode, edits.overrides)
            .tca
            .context("No chromatic aberration calibration")?;
        Ok(Some(match calibration {
            Calibration::Embedded(tables) => Calibration::Embedded(tables.map(Clone::clone)),
            Calibration::Polynomial(channels) => Calibration::Polynomial(channels),
        }))
    }

    pub fn has_chromatic_aberration(&self) -> bool {
        self.select(LensMode::Auto, LensPolynomials::default())
            .tca
            .is_some()
    }

    fn select(&self, mode: LensMode, overrides: LensPolynomials) -> Selected<'_> {
        let p = if mode == LensMode::Manual {
            LensPolynomials::IDENTITY
        } else {
            self.lensfun
                .as_ref()
                .map(|l| l.coefficients)
                .unwrap_or_default()
        };
        let tca = self
            .red_ca
            .as_ref()
            .zip(self.blue_ca.as_ref())
            .map(|(r, b)| [r, b]);
        Selected {
            distortion: mode.select(self.distortion.as_ref(), p.distortion, overrides.distortion),
            vignette: mode.select(self.vignette.as_ref(), p.vignette, overrides.vignette),
            tca: mode.select(tca, p.tca, overrides.tca),
        }
    }

    pub fn polynomials(&self, mode: LensMode) -> LensPolynomials {
        let s = self.select(mode, LensPolynomials::default());
        LensPolynomials {
            distortion: s.distortion.and_then(Calibration::coefficients),
            vignette: s.vignette.and_then(Calibration::coefficients),
            tca: s.tca.and_then(Calibration::coefficients),
        }
    }

    pub fn defaults(&self, mode: LensMode) -> LensEdits {
        let s = self.select(mode, LensPolynomials::default());
        let distortion = s.distortion.is_some();
        let vignette = s.vignette.is_some();
        let chromatic_aberration = s.tca.is_some();
        if distortion || vignette || chromatic_aberration {
            LensEdits {
                mode,
                distortion,
                vignette,
                chromatic_aberration,
                overrides: if mode == LensMode::Manual {
                    self.polynomials(LensMode::Lensfun)
                } else {
                    LensPolynomials::default()
                },
                ..LensEdits::default()
            }
        } else {
            LensEdits::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        for (table, limit) in [
            (&self.distortion, -100.),
            (&self.red_ca, -1.),
            (&self.blue_ca, -1.),
            (&self.vignette, 0.),
        ] {
            if let Some(table) = table {
                table.validate_values(limit)?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Correction {
    pub distortion: bool,
    pub vignette: bool,
    pub chromatic_aberration: bool,
    /// Lensfun corrects falloff in source space before sampling displaced RGB planes.
    pub channel_vignette: bool,
    /// Green map, scene-linear gain, red map, blue map; uniform in r².
    pub lut: Vec<[f32; 4]>,
    pub frame_scale: f32,
}
impl Default for Correction {
    fn default() -> Self {
        Self {
            distortion: false,
            vignette: false,
            chromatic_aberration: false,
            channel_vignette: false,
            lut: Vec::new(),
            frame_scale: 1.,
        }
    }
}

impl RadialTable {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.radius_pixels.is_finite() && self.radius_pixels > 0.,
            "Invalid lens reference radius"
        );
        ensure!(
            !self.knots.is_empty() && self.knots[0][0] >= 0.,
            "Missing lens radius samples"
        );
        ensure!(
            self.knots.iter().flatten().all(|v| v.is_finite())
                && self.knots.windows(2).all(|k| k[1][0] > k[0][0]),
            "Invalid lens samples"
        );
        Ok(())
    }
    fn validate_values(&self, limit: f32) -> Result<()> {
        self.validate()?;
        ensure!(
            self.knots.iter().all(|k| k[1] > limit),
            "Embedded lens scale or transmission must be positive"
        );
        Ok(())
    }

    fn interpolate(&self, radius: f32, center: f32) -> f32 {
        let mut previous = [0., center];
        for &next in &self.knots {
            if next[0] == 0. {
                previous = next;
                continue;
            }
            if radius <= next[0] {
                let t = (radius - previous[0]) / (next[0] - previous[0]);
                return previous[1] + t * (next[1] - previous[1]);
            }
            previous = next;
        }
        previous[1]
    }
}

impl Correction {
    pub fn compile(
        profile: Option<&LensProfile>,
        e: &LensEdits,
        width: usize,
        height: usize,
    ) -> Result<Self> {
        if e.mode == LensMode::Off {
            return Ok(Self::default());
        }
        ensure!(
            width > 0 && height > 0,
            "Lens correction needs nonzero image dimensions"
        );
        let empty = LensProfile::default();
        let profile = if e.mode == LensMode::Manual {
            &empty
        } else {
            profile.context("This image has no usable lens profile")?
        };
        let selected = profile.select(e.mode, e.overrides);
        fn enabled<T>(flag: bool, curve: Option<T>, name: &'static str) -> Result<Option<T>> {
            flag.then(|| curve.context(name)).transpose()
        }
        let distortion = enabled(
            e.distortion,
            selected.distortion,
            "No distortion calibration",
        )?;
        let vignette = enabled(e.vignette, selected.vignette, "No vignetting calibration")?;
        let tca = enabled(
            e.chromatic_aberration,
            selected.tca,
            "No chromatic aberration calibration",
        )?;
        use Calibration::{Embedded, Polynomial};
        if let Some(Embedded(t)) = distortion {
            t.validate_values(-100.)?;
        }
        if let Some(Embedded(t)) = vignette {
            t.validate_values(0.)?;
        }
        if let Some(Embedded(tables)) = tca {
            for t in tables {
                t.validate_values(-1.)?;
            }
        }
        let diagonal = (width as f64).hypot(height as f64) * 0.5;
        let mut out = Self {
            distortion: e.distortion,
            vignette: e.vignette,
            chromatic_aberration: e.chromatic_aberration,
            channel_vignette: matches!(vignette, Some(Polynomial(_))),
            lut: Vec::with_capacity(LUT_SAMPLES),
            frame_scale: 1.,
        };
        for i in 0..LUT_SAMPLES {
            let r2 = (i as f32 / (LUT_SAMPLES - 1) as f32) * MAX_RADIUS2;
            let r = r2.sqrt();
            let sample = |table: &RadialTable, center: f32| {
                table.interpolate(r * (diagonal / table.radius_pixels as f64) as f32, center)
            };
            let geometric = match distortion {
                Some(Polynomial(p)) => radial_scale(p, r),
                Some(Embedded(t)) => 1. + sample(t, 0.) * 0.01,
                None => 1.,
            };
            let gain = match vignette {
                Some(Polynomial(p)) => 1. / transmission(p, r2),
                Some(Embedded(t)) => 100. / sample(t, 100.),
                None => 1.,
            };
            let scales = match tca {
                Some(Polynomial(channels)) => {
                    let x = r * geometric;
                    channels.map(|p| channel_scale(p, x))
                }
                Some(Embedded(channels)) => channels.map(|t| 1. + sample(t, 0.)),
                None => [1.; 2],
            };
            let node = [
                geometric,
                gain,
                geometric * scales[0],
                geometric * scales[1],
            ];
            ensure!(
                node.iter().all(|v| v.is_finite() && *v > 0.),
                "Lens calibration produces an invalid scale or gain"
            );
            out.lut.push(node);
        }
        if e.auto_frame && (out.distortion || out.chromatic_aberration) {
            // Every rectangle-boundary radius lies between the short-side midpoint
            // and the corner. Maxima of our piecewise-linear LUT occur at its nodes.
            let edge = width.min(height) as f64 / (2. * diagonal);
            let edge2 = (edge * edge) as f32;
            let mut maximum = 0f32;
            for component in [0, 2, 3] {
                maximum = maximum
                    .max(out.lookup(edge2, component))
                    .max(out.lookup(1., component));
            }
            for (i, node) in out.lut.iter().enumerate() {
                let r2 = i as f32 / (LUT_SAMPLES - 1) as f32 * MAX_RADIUS2;
                if r2 >= edge2 && r2 <= 1. {
                    maximum = maximum.max(node[0]).max(node[2]).max(node[3]);
                }
            }
            out.frame_scale = 1. / (maximum * (1. + 1e-6));
            for node in &mut out.lut {
                for component in [0, 2, 3] {
                    node[component] *= out.frame_scale;
                }
            }
        }
        Ok(out)
    }

    pub fn lookup(&self, radius2: f32, component: usize) -> f32 {
        if self.lut.is_empty() {
            return 1.;
        }
        let u = (radius2 / MAX_RADIUS2).clamp(0., 1.) * (LUT_SAMPLES - 1) as f32;
        let i = (u.floor() as usize).min(LUT_SAMPLES - 2);
        let t = u - i as f32;
        self.lut[i][component] + t * (self.lut[i + 1][component] - self.lut[i][component])
    }
}

fn rational(value: SRational) -> Result<f32> {
    ensure!(value.d != 0, "Zero denominator in embedded lens data");
    let value = value.n as f64 / value.d as f64;
    ensure!(value.is_finite(), "Nonfinite embedded lens value");
    Ok(value as f32)
}

fn tables(value: &Value, channels: usize) -> Result<Vec<RadialTable>> {
    let Value::SRational(values) = value else {
        bail!("Unsupported Fuji lens table type")
    };
    let header = values.first().context("Empty embedded lens table")?;
    // The apparent first rational is a pair: reference radius / knot count.
    // Its denominator must not be used to scale the reference radius.
    ensure!(
        header.n > 0 && header.d >= 2,
        "Invalid Fuji lens table header"
    );
    let count = usize::try_from(header.d)?;
    let expected = count
        .checked_mul(channels + 1)
        .and_then(|n| n.checked_add(1))
        .context("Embedded lens table size overflow")?;
    // GFX 50R omits the trailing copy of the CA header used by GFX100S.
    if channels == 2 && values.len().checked_sub(expected) == Some(1) {
        let repeated = values.last().unwrap();
        ensure!(
            repeated.n == header.n && repeated.d == header.d,
            "Inconsistent Fuji chromatic-aberration table header"
        );
    } else {
        ensure!(values.len() == expected, "Invalid Fuji lens table length");
    }
    let radii: Vec<f32> = values[1..=count]
        .iter()
        .copied()
        .map(rational)
        .collect::<Result<_>>()?;
    ensure!(
        radii.first().is_some_and(|r| *r >= 0.) && radii.windows(2).all(|r| r[1] > r[0]),
        "Embedded lens radii must be nonnegative and strictly increasing"
    );
    (0..channels)
        .map(|channel| {
            let start = 1 + count * (channel + 1);
            let values = values[start..start + count]
                .iter()
                .copied()
                .map(rational)
                .collect::<Result<Vec<_>>>()?;
            Ok(RadialTable {
                radius_pixels: header.n as f32,
                knots: radii
                    .iter()
                    .copied()
                    .zip(values)
                    .map(|(r, v)| [r, v])
                    .collect(),
            })
        })
        .collect()
}

/// RAF's second TIFF contains these tags. Older files may have only raw pixels
/// at that location; they correctly yield no embedded profile.
pub fn read_raf(source: &RawSource) -> Result<Option<LensProfile>> {
    let mut warnings = Vec::new();
    let profile = read_raf_parts(source, &mut warnings)?;
    ensure!(warnings.is_empty(), "{}", warnings.join("; "));
    Ok(profile)
}

pub(crate) fn read_raf_parts(
    source: &RawSource,
    warnings: &mut Vec<String>,
) -> Result<Option<LensProfile>> {
    let signature = source.subview(0, 8)?;
    if signature != b"FUJIFILM" {
        return Ok(None);
    }
    let pointer = source.subview(100, 4)?;
    let offset = u32::from_be_bytes(pointer.try_into()?);
    let marker = source.subview(u64::from(offset), 4)?;
    if marker != b"II*\0" && marker != b"MM\0*" {
        return Ok(None);
    }
    let root = IFD::new_root_with_correction(
        &mut source.reader(),
        0,
        offset,
        0,
        10,
        &[FujiIFD::FujiIFD as u16],
    )?;
    let mut profile = LensProfile::default();
    for (tag, channels, limit) in [
        (FujiIFD::GeometricDistortionParams, 1, -100.),
        (FujiIFD::ChromaticAberrationParams, 2, -1.),
        (FujiIFD::VignettingParams, 1, 0.),
    ] {
        let Some(ifd) = root.find_first_ifd_with_tag(tag) else {
            continue;
        };
        let data = tables(&ifd.get_entry(tag).unwrap().value, channels).and_then(|tables| {
            for t in &tables {
                t.validate_values(limit)?;
            }
            Ok(tables)
        });
        let data = match data {
            Ok(data) => data,
            Err(error) => {
                warnings.push(format!("Reading {tag:?}: {error:#}"));
                continue;
            }
        };
        let mut data = data.into_iter();
        match tag {
            FujiIFD::GeometricDistortionParams => profile.distortion = data.next(),
            FujiIFD::VignettingParams => profile.vignette = data.next(),
            FujiIFD::ChromaticAberrationParams => {
                profile.red_ca = data.next();
                profile.blue_ca = data.next();
            }
            _ => unreachable!(),
        }
    }
    Ok((profile != LensProfile::default()).then_some(profile))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(channels: usize) -> Value {
        let header = SRational { n: 7280, d: 3 };
        let mut v = vec![header];
        v.extend([1, 2, 3].map(|n| SRational { n, d: 3 }));
        for channel in 0..channels {
            v.extend([10, 20, 30].map(|n| SRational {
                n: n + channel as i32,
                d: 100,
            }));
        }
        if channels == 2 {
            v.push(header);
        }
        Value::SRational(v)
    }

    #[test]
    fn fuji_header_is_radius_and_count_and_ca_channels_are_separate() {
        let single = tables(&value(1), 1).unwrap();
        assert_eq!(single[0].radius_pixels, 7280.);
        assert_eq!(single[0].knots[2], [1., 0.3]);
        let ca = tables(&value(2), 2).unwrap();
        assert_eq!(ca.len(), 2);
        assert_eq!(ca[0].knots[2][1], 0.3);
        assert_eq!(ca[1].knots[2][1], 0.31);
        let Value::SRational(mut short) = value(2) else {
            unreachable!()
        };
        short.pop();
        assert_eq!(tables(&Value::SRational(short), 2).unwrap(), ca);
    }

    #[test]
    fn malformed_tables_do_not_reach_processing() {
        for mutation in 0..5 {
            let Value::SRational(mut v) = value(2) else {
                unreachable!()
            };
            match mutation {
                0 => v[0].d = 0,
                1 => v[2].d = 0,
                2 => v[2] = v[1],
                3 => {
                    v.truncate(v.len() - 2);
                }
                4 => v.last_mut().unwrap().n += 1,
                _ => unreachable!(),
            }
            assert!(tables(&Value::SRational(v), 2).is_err());
        }
    }
}

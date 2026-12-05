//! Decode immutable originals, retain a single normalized sensor allocation, reconstruct on demand.
use crate::{
    color::{self, Matrix},
    edits::RawEdits,
};
use anyhow::{Context, Result, bail, ensure};
use image::ImageDecoder;
use rawler::{CFA, Orientation, RawImageData, rawimage::RawPhotometricInterpretation};
use rayon::prelude::*;
use serde::Serialize;
use std::path::Path;

#[derive(Clone, Debug, Serialize)]
pub struct Metadata {
    #[serde(skip)]
    pub capture: crate::metadata::Capture,
    pub iso: Option<u32>,
    pub make: String,
    pub model: String,
    pub sensor_width: usize,
    pub sensor_height: usize,
    pub width: usize,
    pub height: usize,
    pub bits: usize,
    /// Decoding changes that invalidate fills made with older color interpretation.
    pub color_revision: u32,
    pub pattern: String,
    pub as_shot: [f32; 3],
    pub camera_to_working: Matrix,
    /// Unbalanced camera RGB to scene XYZ, normalized at the as-shot neutral.
    /// Kept separately so historical row-normalized profiles render identically.
    pub camera_to_xyz: Option<Matrix>,
    pub lens_model: Option<String>,
    pub focal_length_mm: Option<f32>,
    /// EXIF diagonal 35 mm equivalent, when actually present (never guessed from make).
    pub focal_length_35mm: Option<f32>,
    pub aperture: Option<f32>,
    pub lens_profile: Option<crate::lens::LensProfile>,
    pub lens_profile_error: Option<String>,
}

#[derive(Clone)]
pub struct SensorImage {
    pub metadata: Metadata,
    /// Row-major sensor/RGB values. Learned integer-RAW caches append packed
    /// clipping words after `sensor_width * sensor_height * cpp` values.
    pub data: Vec<f32>,
    pub cfa: Option<CFA>,
    pub cpp: usize,
    pub origin: [usize; 2],
    pub active: [usize; 2],
    pub orientation: Orientation,
    /// True only for integer camera RAW; developed RGB and float HDR stay intact.
    pub raw_integer: bool,
    /// Packed original clipping flags appended after a learned RGB allocation.
    pub(crate) clipping_offset: Option<usize>,
    /// Prepared Bayer RGB whose channels the reconstruction already aligned to green.
    pub(crate) joint_ca: bool,
    /// Optional plane of classical minus AI scene-linear luminance after the RGB and clip bits.
    pub(crate) luma_offset: Option<usize>,
}

pub fn pixel_count(width: usize, height: usize, channels: usize) -> Result<usize> {
    ensure!(
        width > 0 && height > 0 && channels > 0,
        "Image dimensions must be nonzero"
    );
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(channels))
        .context("Image dimensions exceed the addressable memory range")
}

fn focal_length_35mm(source: &rawler::rawsource::RawSource) -> Result<Option<f32>> {
    use rawler::{
        formats::{
            jfif::Jfif,
            tiff::{GenericTiffReader, IFD, Value, reader::TiffReader},
        },
        tags::ExifTag,
    };
    fn value(root: &IFD) -> Option<f32> {
        let exif = root.get_sub_ifd(ExifTag::ExifOffset).unwrap_or(root);
        match &exif.get_entry(ExifTag::FocalLengthIn35mmFormat)?.value {
            Value::Short(v) => v.first().copied().filter(|v| *v > 0).map(f32::from),
            _ => None,
        }
    }
    if source.subview(0, 8)? == b"FUJIFILM" {
        let header = source.subview(84, 8)?;
        let offset = u32::from_be_bytes(header[..4].try_into()?) as u64;
        let length = u32::from_be_bytes(header[4..].try_into()?) as u64;
        let bytes = source.subview(offset, length)?;
        let jpeg = Jfif::parse(std::io::Cursor::new(bytes))?;
        Ok(jpeg.exif_ifd().and_then(value))
    } else {
        let tiff = GenericTiffReader::new_with_buffer(source.buf(), 0, 0, Some(1))?;
        Ok(value(tiff.root_ifd()))
    }
}

// The upper 16 bits identify the Bayer reconstruction used by generated layers.
// Version 1 predates sensor-anchored smooth-region correction.
pub const BAYER_RECONSTRUCTION_VERSION: u32 = 2;
pub const NATIVE_CORPUS_REVISION: u32 = BAYER_RECONSTRUCTION_VERSION << 16;
fn bayer_revision(photometric: &RawPhotometricInterpretation) -> u32 {
    if matches!(photometric, RawPhotometricInterpretation::Cfa(_)) {
        NATIVE_CORPUS_REVISION
    } else {
        0
    }
}

pub fn color_revision(path: &Path) -> Result<u32> {
    decode_boundary(path, || color_revision_inner(path))
}

fn color_revision_inner(path: &Path) -> Result<u32> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext != "exr" {
        if matches!(ext.as_str(), "jpg" | "jpeg" | "png") {
            return Ok(0);
        }
        let source = rawler::rawsource::RawSource::new(path)?;
        let decoder = match rawler::get_decoder(&source) {
            Ok(decoder) => decoder,
            Err(_) if ext != "dng" => return Ok(0),
            Err(err) => return Err(err.into()),
        };
        let raw = match decoder.raw_image(&source, &Default::default(), true) {
            Ok(raw) => raw,
            Err(_) if matches!(ext.as_str(), "tif" | "tiff") => return Ok(0),
            Err(error) => return Err(error.into()),
        };
        let profile = if ext == "dng" && !raw.is_monochrome() {
            crate::camera_profiles::revision(&source, &raw.color_matrix)?
        } else {
            0
        };
        return Ok(profile | bayer_revision(&raw.photometric));
    }
    let metadata = exr::meta::MetaData::read_from_file(path, false)?;
    Ok(exr_rgb_header(&metadata.headers)?
        .shared_attributes
        .chromaticities
        .is_some_and(|c| c != crate::export::SRGB_CHROMATICITIES) as u32)
}

fn exr_rgb_header(headers: &[exr::meta::header::Header]) -> Result<&exr::meta::header::Header> {
    headers
        .iter()
        .find(|header| {
            !header.deep
                && ["R", "G", "B"].iter().all(|channel| {
                    header
                        .channels
                        .find_index_of_channel(&exr::meta::attribute::Text::from(*channel))
                        .is_some()
                })
        })
        .context("EXR contains no non-deep RGB layer")
}

fn decode_boundary<T>(path: &Path, decode: impl FnOnce() -> Result<T>) -> Result<T> {
    // Foreign decoders sometimes panic on malformed metadata instead of
    // returning an error. All decode buffers are owned within this boundary;
    // unwinding must not disconnect the long-lived editor worker.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(decode)).unwrap_or_else(|payload| {
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("Unknown image decoder failure");
        Err(anyhow::anyhow!("Image decoder failed: {message}"))
            .with_context(|| format!("Decoding {}", path.display()))
    })
}

fn convert_input_icc(data: &mut [f32], bytes: &[u8], grayscale: bool) -> Result<()> {
    let input = lcms2::Profile::new_icc(bytes).context("Reading input ICC profile")?;
    let output = crate::export::profile(color::OutputSpace::LinearSrgb)?;
    if input.color_space() == lcms2::ColorSpaceSignature::GrayData {
        ensure!(grayscale, "Gray ICC profile requires a grayscale raster");
        let transform: lcms2::Transform<f32, [f32; 3]> = lcms2::Transform::new(
            &input,
            lcms2::PixelFormat::GRAY_FLT,
            &output,
            lcms2::PixelFormat::RGB_FLT,
            lcms2::Intent::RelativeColorimetric,
        )?;
        let mut gray = Vec::new();
        gray.try_reserve_exact((data.len() / 3).min(16_384))?;
        for pixels in data.as_chunks_mut::<3>().0.chunks_mut(16_384) {
            gray.clear();
            gray.extend(pixels.iter().map(|p| p[0]));
            transform.transform_pixels(&gray, pixels);
        }
    } else {
        ensure!(
            input.color_space() == lcms2::ColorSpaceSignature::RgbData,
            "Unsupported input ICC color space {:?}",
            input.color_space()
        );
        let transform: lcms2::Transform<[f32; 3], [f32; 3]> = lcms2::Transform::new(
            &input,
            lcms2::PixelFormat::RGB_FLT,
            &output,
            lcms2::PixelFormat::RGB_FLT,
            lcms2::Intent::RelativeColorimetric,
        )?;
        transform.transform_in_place(bytemuck::cast_slice_mut(data));
    }
    Ok(())
}

impl SensorImage {
    pub fn open(path: &Path) -> Result<Self> {
        decode_boundary(path, || Self::open_inner(path))
    }

    fn open_inner(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "exr") {
            return Self::open_rgb(path);
        }
        let source = rawler::rawsource::RawSource::new(path)?;
        let params = rawler::decoders::RawDecodeParams::default();
        let decoded = rawler::get_decoder(&source).and_then(|decoder| {
            let mut raw = decoder.raw_image(&source, &params, false)?;
            let metadata = decoder.raw_metadata(&source, &params).ok();
            if let Some(orientation) = metadata.as_ref().and_then(|m| m.exif.orientation) {
                raw.orientation = Orientation::from_u16(orientation);
            }
            Ok((raw, metadata, decoder.format_hint()))
        });
        let (raw, raw_metadata, format) = match decoded {
            Ok(decoded) => decoded,
            Err(_) if matches!(ext.as_str(), "tif" | "tiff") => return Self::open_rgb(path),
            Err(e) => return Err(e).with_context(|| format!("Decoding {}", path.display())),
        };
        ensure!(
            raw.cpp == 1 || raw.cpp == 3,
            "Only RGB, Bayer and monochrome sensors are supported"
        );
        ensure!(
            raw.fuji_rotation_width.is_none(),
            "Rotated SuperCCD sensors are not yet supported"
        );
        let cfa = match &raw.photometric {
            RawPhotometricInterpretation::Cfa(config) => {
                ensure!(
                    config.cfa.is_rgb() && config.cfa.width == 2 && config.cfa.height == 2,
                    "AI reconstruction requires a 2×2 RGB Bayer sensor (found {})",
                    config.cfa.name
                );
                Some(config.cfa.clone())
            }
            _ => None,
        };
        let count = pixel_count(raw.width, raw.height, raw.cpp)?;
        let fallback = rawler::imgop::Rect::new(
            rawler::imgop::Point::new(0, 0),
            rawler::imgop::Dim2::new(raw.width, raw.height),
        );
        let crop = raw.crop_area.or(raw.active_area).unwrap_or(fallback);
        ensure!(
            crop.p
                .x
                .checked_add(crop.d.w)
                .is_some_and(|x| x <= raw.width)
                && crop
                    .p
                    .y
                    .checked_add(crop.d.h)
                    .is_some_and(|y| y <= raw.height),
            "Invalid sensor crop"
        );
        let (transpose, _, _) = raw.orientation.to_flips();
        let (width, height) = if transpose {
            (crop.d.h, crop.d.w)
        } else {
            (crop.d.w, crop.d.h)
        };
        use rawler::imgop::xyz::Illuminant;
        let selected_matrix = raw.color_matrix_find_first([
            Illuminant::D65,
            Illuminant::D50,
            Illuminant::D55,
            Illuminant::D75,
            Illuminant::A,
            Illuminant::B,
            Illuminant::C,
            Illuminant::Daylight,
            Illuminant::Flash,
        ]);
        let (xyz_to_cam, white): (Matrix, [f32; 3]) =
            if let Some((illuminant, flat)) = selected_matrix {
                ensure!(
                    flat.len() == 9,
                    "Camera matrix must have three color channels"
                );
                let white = match illuminant {
                    Illuminant::D50 => [0.96422, 1., 0.82521],
                    Illuminant::D55 => [0.95682, 1., 0.92149],
                    Illuminant::D75 => [0.94972, 1., 1.22638],
                    Illuminant::A => [1.09850, 1., 0.35585],
                    Illuminant::B => [0.99072, 1., 0.85223],
                    Illuminant::C => [0.98074, 1., 1.18232],
                    _ => [0.95047, 1., 1.08883],
                };
                (
                    std::array::from_fn(|i| std::array::from_fn(|j| flat[i * 3 + j])),
                    white,
                )
            } else {
                (
                    std::array::from_fn(|i| raw.xyz_to_cam[i]),
                    [0.95047, 1., 1.08883],
                )
            };
        let response = color::apply(xyz_to_cam, white);
        let fallback_wb = response.map(|v| 1. / v);
        let as_shot: [f32; 3] = std::array::from_fn(|i| {
            let v = raw.wb_coeffs[i];
            if v.is_finite() && v > 0. {
                v
            } else {
                fallback_wb[i]
            }
        });
        let as_shot = as_shot.map(|x| x / as_shot[1]);
        let interpolated = if ext == "dng" && !raw.is_monochrome() {
            crate::camera_profiles::from_dng(&source, &raw.color_matrix, as_shot)?
        } else {
            None
        };
        let color_revision = interpolated.as_ref().map_or(0, |profile| profile.revision)
            | bayer_revision(&raw.photometric);
        let as_shot = interpolated
            .as_ref()
            .and_then(|profile| profile.as_shot)
            .unwrap_or(as_shot);
        ensure!(
            as_shot.iter().all(|x| x.is_finite() && *x > 0.),
            "Invalid camera white point"
        );
        let forward_calibration = interpolated.as_ref().and_then(|profile| profile.forward);
        let (xyz_to_cam, white) = interpolated.map_or((xyz_to_cam, white), |profile| {
            (profile.xyz_to_camera, profile.white)
        });
        let camera_to_working = if raw.is_monochrome() {
            color::IDENTITY
        } else if let Some(forward) = forward_calibration {
            forward
        } else {
            // DNG matrices map XYZ to camera. Normalize camera responses to D65 RGB white,
            // then invert; the single color calibration module later applies as-shot gains.
            let adaptation = color::adapt_white([0.95047, 1., 1.08883], white)?;
            let mut srgb_to_cam =
                color::multiply(xyz_to_cam, color::multiply(adaptation, color::SRGB_TO_XYZ));
            for row in &mut srgb_to_cam {
                let sum: f32 = row.iter().sum();
                ensure!(sum.abs() > 1e-8, "Camera has no usable color calibration");
                for v in row {
                    *v /= sum;
                }
            }
            color::inverse(srgb_to_cam)?
        };
        let camera_to_xyz = if raw.is_monochrome() {
            None
        } else {
            crate::calibration::camera_xyz(xyz_to_cam, as_shot, forward_calibration).ok()
        };
        let black = raw.blacklevel.as_vec();
        let white = raw.whitelevel.as_vec();
        ensure!(
            black.iter().all(|b| b.is_finite())
                && white.iter().all(|w| w.is_finite())
                && black.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                    < white.iter().copied().fold(f32::INFINITY, f32::min),
            "Invalid sensor black and white levels"
        );
        let bw = raw.blacklevel.width;
        let bh = raw.blacklevel.height;
        let bc = raw.blacklevel.cpp;
        ensure!(
            bw > 0 && bh > 0 && !black.is_empty() && !white.is_empty(),
            "Missing sensor levels"
        );
        let phase_white = cfa.is_some() && white.len() == 4;
        let normalize = |i: usize, v: f32| {
            let pixel = i / raw.cpp;
            let x = pixel % raw.width;
            let y = pixel / raw.width;
            let channel = i % raw.cpp;
            let bi = ((y % bh) * bw + x % bw) * bc + channel.min(bc - 1);
            let b = black[bi];
            let w = if phase_white {
                white[(y % 2) * 2 + x % 2]
            } else {
                white[channel.min(white.len() - 1)]
            };
            (v - b) / (w - b)
        };
        let mut data = Vec::new();
        data.try_reserve_exact(count)?;
        #[cfg(feature = "cuda")]
        crate::gpu::advise_sensor_allocation(data.spare_capacity_mut());
        match &raw.data {
            RawImageData::Integer(v) => {
                ensure!(v.len() == count, "Incomplete sensor data");
                v.par_iter()
                    .enumerate()
                    .map(|(i, v)| normalize(i, *v as f32))
                    .collect_into_vec(&mut data);
            }
            RawImageData::Float(v) => {
                ensure!(v.len() == count, "Incomplete sensor data");
                v.par_iter()
                    .enumerate()
                    .map(|(i, v)| normalize(i, *v))
                    .collect_into_vec(&mut data);
            }
        }
        let mut lens_warnings = Vec::new();
        use rawler::decoders::FormatHint;
        let lens_profile = match format {
            FormatHint::ARW if cfa.is_some() => {
                crate::lens::sony::read(&source, width, height, &mut lens_warnings)
            }
            FormatHint::RAF => crate::lens::read_raf_parts(&source, &mut lens_warnings),
            _ => Ok(None),
        }
        .unwrap_or_else(|e| {
            lens_warnings.push(format!("{e:#}"));
            None
        });
        let positive = |v: rawler::formats::tiff::Rational| {
            (v.n > 0 && v.d > 0).then(|| v.n as f32 / v.d as f32)
        };
        let mut metadata = Metadata {
            capture: crate::metadata::Capture::from_raw(raw_metadata.as_ref(), &source)?,
            iso: raw_metadata.as_ref().and_then(|m| {
                m.exif
                    .iso_speed
                    .filter(|&n| n > 0)
                    .or_else(|| {
                        m.exif
                            .iso_speed_ratings
                            .filter(|&n| n != 0 && n != u16::MAX)
                            .map(u32::from)
                    })
                    .or(m.exif.recommended_exposure_index.filter(|&n| n > 0))
            }),
            make: raw.clean_make.clone(),
            model: raw.clean_model.clone(),
            sensor_width: raw.width,
            sensor_height: raw.height,
            width,
            height,
            bits: raw.bps,
            color_revision,
            pattern: cfa.as_ref().map_or("RGB/mono".into(), |c| c.name.clone()),
            as_shot,
            camera_to_working,
            camera_to_xyz,
            lens_model: raw_metadata
                .as_ref()
                .and_then(|m| m.exif.lens_model.clone()),
            focal_length_mm: raw_metadata
                .as_ref()
                .and_then(|m| m.exif.focal_length)
                .and_then(positive),
            focal_length_35mm: focal_length_35mm(&source).ok().flatten(),
            aperture: raw_metadata
                .as_ref()
                .and_then(|m| m.exif.fnumber)
                .and_then(positive),
            lens_profile,
            lens_profile_error: None,
        };
        let distance = raw_metadata
            .as_ref()
            .and_then(|m| m.exif.subject_distance)
            .and_then(positive);
        match crate::lens::lookup_lensfun(&metadata, distance) {
            Ok(Some(lens)) => {
                metadata
                    .lens_profile
                    .get_or_insert_with(Default::default)
                    .lensfun = Some(lens)
            }
            Ok(None) => {}
            Err(e) => lens_warnings.push(format!("{e:#}")),
        }
        if !lens_warnings.is_empty() {
            metadata.lens_profile_error = Some(lens_warnings.join("; "));
        }
        Ok(Self {
            metadata,
            data,
            cfa,
            cpp: raw.cpp,
            origin: [crop.p.x, crop.p.y],
            active: [crop.d.w, crop.d.h],
            orientation: raw.orientation,
            raw_integer: matches!(&raw.data, RawImageData::Integer(_)),
            clipping_offset: None,
            luma_offset: None,
            joint_ca: false,
        })
    }

    fn open_rgb(path: &Path) -> Result<Self> {
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff"))
        {
            return Self::open_tiff(path);
        }
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("exr"))
        {
            return Self::open_exr(path);
        }
        let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
        reader.no_limits();
        let mut decoder = reader.into_decoder()?;
        let capture = decoder
            .exif_metadata()?
            .map(|bytes| crate::metadata::Capture::from_exif(&bytes))
            .transpose()?
            .unwrap_or_default();
        let orientation = decoder.orientation()?;
        let icc = decoder.icc_profile()?;
        let grayscale = matches!(
            decoder.color_type(),
            image::ColorType::L8
                | image::ColorType::La8
                | image::ColorType::L16
                | image::ColorType::La16
        );
        let bits = decoder.color_type().bits_per_pixel() as usize
            / decoder.color_type().channel_count() as usize;
        let mut image = image::DynamicImage::from_decoder(decoder)?;
        image.apply_orientation(orientation);
        let image = image.to_rgb32f();
        let (width, height) = (image.width() as usize, image.height() as usize);
        pixel_count(width, height, 3)?;
        let mut data = image.into_raw();
        if let Some(icc) = icc {
            convert_input_icc(&mut data, &icc, grayscale)?;
        } else {
            data.par_iter_mut()
                .for_each(|v| *v = color::srgb_decode(*v));
        }
        let metadata = Metadata {
            iso: None,
            make: String::new(),
            model: capture.camera_model().unwrap_or("RGB image").into(),
            capture,
            sensor_width: width,
            sensor_height: height,
            width,
            height,
            bits,
            color_revision: 0,
            pattern: "RGB".into(),
            as_shot: [1.; 3],
            camera_to_working: color::IDENTITY,
            camera_to_xyz: Some(color::SRGB_TO_XYZ),
            lens_model: None,
            focal_length_mm: None,
            focal_length_35mm: None,
            aperture: None,
            lens_profile: None,
            lens_profile_error: None,
        };
        Ok(Self {
            metadata,
            data,
            cfa: None,
            cpp: 3,
            origin: [0, 0],
            active: [width, height],
            orientation: Orientation::Normal,
            raw_integer: false,
            clipping_offset: None,
            luma_offset: None,
            joint_ca: false,
        })
    }

    fn open_exr(path: &Path) -> Result<Self> {
        use exr::prelude::*;
        // Reuse the initialized file reader for metadata and pixel decoding.
        // The image adapter retains a second full raster during decode, then
        // converting RGBA to RGB allocates another one. Read directly into our
        // owned RGB allocation instead, retaining display-window placement.
        let chunks = exr::block::read(std::io::BufReader::new(std::fs::File::open(path)?), false)?;
        let header = exr_rgb_header(chunks.headers())?;
        let window = header.shared_attributes.display_window;
        let chromaticities = header.shared_attributes.chromaticities;
        let (width, height) = (window.size.width(), window.size.height());
        let count = pixel_count(width, height, 3)?;
        // EXR window positions are signed 32-bit integers. Widen before
        // subtracting so opposite-sign origins cannot overflow their offsets.
        let offset = [
            i64::from(header.own_attributes.layer_position.x()) - i64::from(window.position.x()),
            i64::from(header.own_attributes.layer_position.y()) - i64::from(window.position.y()),
        ];
        let decoded = read()
            .no_deep_data()
            .largest_resolution_level()
            .rgb_channels(
                move |_, _| -> anyhow::Result<Vec<f32>> {
                    let mut data = Vec::new();
                    data.try_reserve_exact(count)
                        .context("Allocating EXR input pixels")?;
                    data.resize(count, 0.);
                    Ok(data)
                },
                move |data: &mut anyhow::Result<Vec<f32>>, position, (r, g, b): (f32, f32, f32)| {
                    if let Ok(data) = data {
                        let x = position.x() as i64 + offset[0];
                        let y = position.y() as i64 + offset[1];
                        if x >= 0 && y >= 0 && x < width as i64 && y < height as i64 {
                            let start = (y as usize * width + x as usize) * 3;
                            data[start..start + 3].copy_from_slice(&[r, g, b]);
                        }
                    }
                },
            )
            .first_valid_layer()
            .all_attributes()
            .from_chunks(chunks)?;
        let mut data = decoded.layer_data.channel_data.pixels?;
        let mut revision = 0;
        if let Some(chroma) = chromaticities {
            revision = (chroma != crate::export::SRGB_CHROMATICITIES) as u32;
            let xy = |v: exr::math::Vec2<f32>| [v.x(), v.y()];
            let matrix = color::rgb_primaries_to_working(
                [xy(chroma.red), xy(chroma.green), xy(chroma.blue)],
                xy(chroma.white),
            )?;
            data.par_chunks_exact_mut(3).for_each(|pixel| {
                let rgb = color::apply(matrix, [pixel[0], pixel[1], pixel[2]]);
                pixel.copy_from_slice(&rgb);
            });
        }
        let mut image = Self::from_rgb(width, height, data)?;
        image.metadata.model = "RGB image".into();
        image.metadata.color_revision = revision;
        Ok(image)
    }

    fn open_tiff(path: &Path) -> Result<Self> {
        use tiff::decoder::{Decoder, DecodingResult};
        let mut limits = tiff::decoder::Limits::default();
        limits.decoding_buffer_size = usize::MAX;
        limits.intermediate_buffer_size = usize::MAX;
        limits.ifd_value_size = usize::MAX;
        let mut decoder = Decoder::new(std::fs::File::open(path)?)?.with_limits(limits);
        let (w, h) = decoder.dimensions()?;
        let orientation = decoder
            .find_tag_unsigned::<u16>(tiff::tags::Tag::Orientation)?
            .map(Orientation::from_u16)
            .unwrap_or(Orientation::Normal);
        let icc = decoder
            .find_tag(tiff::tags::Tag::IccProfile)?
            .map(|v| v.into_u8_vec())
            .transpose()?;
        let (channels, bits) = match decoder.colortype()? {
            tiff::ColorType::RGB(b) => (3, b),
            tiff::ColorType::RGBA(b) => (4, b),
            tiff::ColorType::Gray(b) => (1, b),
            tiff::ColorType::GrayA(b) => (2, b),
            other => bail!("Unsupported TIFF color type {other:?}"),
        };
        let decoded = decoder.read_image()?;
        let floating = matches!(
            &decoded,
            DecodingResult::F16(_) | DecodingResult::F32(_) | DecodingResult::F64(_)
        );
        let samples: Vec<f32> = match decoded {
            DecodingResult::U8(v) => v.into_iter().map(|x| x as f32 / 255.).collect(),
            DecodingResult::U16(v) => v.into_iter().map(|x| x as f32 / 65535.).collect(),
            DecodingResult::F16(v) => v.into_iter().map(|x| x.to_f32()).collect(),
            DecodingResult::F32(v) => v,
            DecodingResult::F64(v) => v.into_iter().map(|x| x as f32).collect(),
            _ => bail!(
                "Unsupported TIFF sample format; expected 8/16-bit unsigned or floating-point data"
            ),
        };
        let (width, height) = (w as usize, h as usize);
        ensure!(
            samples.len() == pixel_count(width, height, channels)?,
            "TIFF sample count disagrees with dimensions"
        );
        let mut data: Vec<f32> = if channels == 3 {
            samples
        } else {
            samples
                .chunks_exact(channels)
                .flat_map(|p| {
                    if channels <= 2 {
                        [p[0]; 3]
                    } else {
                        [p[0], p[1], p[2]]
                    }
                })
                .collect()
        };
        if let Some(icc) = icc {
            convert_input_icc(&mut data, &icc, channels <= 2)?;
        } else if !floating {
            data.par_iter_mut()
                .for_each(|v| *v = color::srgb_decode(*v));
        }
        let mut image = Self::from_rgb(width, height, data)?;
        image.metadata.capture = crate::metadata::Capture::from_tiff(std::fs::File::open(path)?)?;
        image.metadata.model = image
            .metadata
            .capture
            .camera_model()
            .unwrap_or("TIFF image")
            .into();
        image.metadata.bits = bits as usize;
        image.orientation = orientation;
        if orientation.to_flips().0 {
            image.metadata.width = height;
            image.metadata.height = width;
        }
        Ok(image)
    }

    /// Construct calibrated linear sRGB data for tests and external neural processing.
    pub fn from_rgb(width: usize, height: usize, data: Vec<f32>) -> Result<Self> {
        ensure!(
            data.len() == pixel_count(width, height, 3)?,
            "RGB buffer dimensions disagree"
        );
        ensure!(
            data.iter().all(|x| x.is_finite()),
            "RGB input must be finite"
        );
        Ok(Self {
            metadata: Metadata {
                capture: Default::default(),
                iso: None,
                make: String::new(),
                model: "Linear RGB".into(),
                sensor_width: width,
                sensor_height: height,
                width,
                height,
                bits: 32,
                color_revision: 0,
                pattern: "RGB".into(),
                as_shot: [1.; 3],
                camera_to_working: color::IDENTITY,
                camera_to_xyz: Some(color::SRGB_TO_XYZ),
                lens_model: None,
                focal_length_mm: None,
                focal_length_35mm: None,
                aperture: None,
                lens_profile: None,
                lens_profile_error: None,
            },
            data,
            cfa: None,
            cpp: 3,
            origin: [0, 0],
            active: [width, height],
            orientation: Orientation::Normal,
            raw_integer: false,
            clipping_offset: None,
            luma_offset: None,
            joint_ca: false,
        })
    }

    pub fn sensor_position(&self, uv: [f32; 2]) -> Option<[f32; 2]> {
        if uv
            .iter()
            .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
        {
            return None;
        }
        let (transpose, fx, fy) = self.orientation.to_flips();
        let mut uv = if transpose { [uv[1], uv[0]] } else { uv };
        if fx {
            uv[0] = 1. - uv[0];
        }
        if fy {
            uv[1] = 1. - uv[1];
        }
        Some([
            self.origin[0] as f32 + uv[0] * self.active[0] as f32 - 0.5,
            self.origin[1] as f32 + uv[1] * self.active[1] as f32 - 0.5,
        ])
    }

    pub(crate) fn reflect(x: isize, length: usize) -> usize {
        if length == 1 {
            return 0;
        }
        let period = 2 * (length as isize - 1);
        let x = x.rem_euclid(period);
        if x >= length as isize {
            (period - x) as usize
        } else {
            x as usize
        }
    }
    pub(crate) fn raw_at(&self, x: isize, y: isize, channel: usize) -> f32 {
        let x = Self::reflect(x, self.metadata.sensor_width);
        let y = Self::reflect(y, self.metadata.sensor_height);
        self.data[(y * self.metadata.sensor_width + x) * self.cpp + channel.min(self.cpp - 1)]
    }
    pub(crate) fn clipping_at_sensor(&self, x: isize, y: isize, e: &RawEdits) -> u8 {
        if !self.raw_integer {
            return 0;
        }
        if let Some(offset) = self.clipping_offset {
            let x = Self::reflect(x, self.metadata.sensor_width);
            let y = Self::reflect(y, self.metadata.sensor_height);
            let i = y * self.metadata.sensor_width + x;
            return ((self.data[offset + i / 4].to_bits() >> (3 * (i % 4))) & 7) as u8;
        }
        if let Some(cfa) = &self.cfa {
            let mut mask = 0;
            // Cover one CFA period, including both green phases. The raw-domain
            // mask avoids interpreting demosaic ringing as physical clipping.
            let left = x - x.rem_euclid(cfa.width as isize);
            let top = y - y.rem_euclid(cfa.height as isize);
            for dy in 0..cfa.height {
                for dx in 0..cfa.width {
                    let sx = left + dx as isize;
                    let sy = top + dy as isize;
                    let value = self.hot_raw(sx, sy, e.hot_pixels);
                    if (crate::highlights::MASK_THRESHOLD..=1.).contains(&value) {
                        let sx = Self::reflect(sx, self.metadata.sensor_width);
                        let sy = Self::reflect(sy, self.metadata.sensor_height);
                        mask |= 1 << cfa.color_at(sy, sx);
                    }
                }
            }
            mask
        } else {
            (0..3).fold(0, |mask, c| {
                mask | if (crate::highlights::MASK_THRESHOLD..=1.).contains(&self.raw_at(x, y, c)) {
                    1 << c
                } else {
                    0
                }
            })
        }
    }

    /// Original sensor clipping bits (R=1, G=2, B=4), including learned-source provenance.
    pub fn clipping_mask(&self, uv: [f32; 2], e: &RawEdits) -> u8 {
        let Some([x, y]) = self.sensor_position(uv) else {
            return 0;
        };
        let x = x.floor() as isize;
        let y = y.floor() as isize;
        self.clipping_at_sensor(x, y, e)
            | self.clipping_at_sensor(x + 1, y, e)
            | self.clipping_at_sensor(x, y + 1, e)
            | self.clipping_at_sensor(x + 1, y + 1, e)
    }

    pub(crate) fn clipping_weights(&self, uv: [f32; 2], e: &RawEdits) -> [f32; 3] {
        let Some([x, y]) = self.sensor_position(uv) else {
            return [0.; 3];
        };
        let ix = x.floor() as isize;
        let iy = y.floor() as isize;
        let tx = x - ix as f32;
        let ty = y - iy as f32;
        let masks = [
            self.clipping_at_sensor(ix, iy, e),
            self.clipping_at_sensor(ix + 1, iy, e),
            self.clipping_at_sensor(ix, iy + 1, e),
            self.clipping_at_sensor(ix + 1, iy + 1, e),
        ];
        std::array::from_fn(|c| {
            let v = masks.map(|m| if m & (1 << c) != 0 { 1. } else { 0. });
            (v[0] * (1. - tx) + v[1] * tx) * (1. - ty) + (v[2] * (1. - tx) + v[3] * tx) * ty
        })
    }

    pub fn hot_raw(&self, x: isize, y: isize, enabled: bool) -> f32 {
        let center = self.raw_at(x, y, 0);
        if !enabled || center <= 0.02 {
            return center;
        }
        let Some(cfa) = &self.cfa else {
            return center;
        };
        debug_assert_eq!((cfa.width, cfa.height), (2, 2));
        let count = 4;
        let mut neighbors = [
            self.raw_at(x - 2, y, 0),
            self.raw_at(x + 2, y, 0),
            self.raw_at(x, y - 2, 0),
            self.raw_at(x, y + 2, 0),
        ];
        neighbors[..count].sort_by(f32::total_cmp);
        let median = (neighbors[(count - 1) / 2] + neighbors[count / 2]) * 0.5;
        if center > median.max(0.) * 4. + 0.02 {
            median
        } else {
            center
        }
    }

    /// Bilinear interpolation on the same sensor grid as the central (green) image sample.
    pub(crate) fn luma_residual(&self, uv: [f32; 2], offset: usize) -> f32 {
        let [x, y] = self.sensor_position(uv).expect("valid camera sample");
        let ix = x.floor() as isize;
        let iy = y.floor() as isize;
        let tx = x - ix as f32;
        let ty = y - iy as f32;
        let at = |x, y| {
            let x = Self::reflect(x, self.metadata.sensor_width);
            let y = Self::reflect(y, self.metadata.sensor_height);
            self.data[offset + y * self.metadata.sensor_width + x]
        };
        (at(ix, iy) * (1. - tx) + at(ix + 1, iy) * tx) * (1. - ty)
            + (at(ix, iy + 1) * (1. - tx) + at(ix + 1, iy + 1) * tx) * ty
    }

    pub fn sample(&self, uv: [f32; 2], _e: &RawEdits) -> Option<[f32; 3]> {
        if self.cfa.is_some() {
            return None;
        }
        let rgb = |x, y| -> [f32; 3] { std::array::from_fn(|c| self.raw_at(x, y, c)) };
        let [x, y] = self.sensor_position(uv)?;
        let ix = x.floor() as isize;
        let iy = y.floor() as isize;
        let tx = x - ix as f32;
        let ty = y - iy as f32;
        let a = rgb(ix, iy);
        let b = rgb(ix + 1, iy);
        let c = rgb(ix, iy + 1);
        let d = rgb(ix + 1, iy + 1);
        Some(std::array::from_fn(|i| {
            (a[i] * (1. - tx) + b[i] * tx) * (1. - ty) + (c[i] * (1. - tx) + d[i] * tx) * ty
        }))
    }

    /// Sample reconstructed camera RGB at the channel positions from the lens map.
    pub(crate) fn sample_channels(
        &self,
        points: [[f32; 2]; 3],
        raw: &RawEdits,
    ) -> Option<[f32; 3]> {
        let mut rgb = self.sample(points[1], raw)?;
        for c in [0, 2] {
            if points[c] != points[1] {
                rgb[c] = self.sample(points[c], raw)?[c];
            }
        }
        Some(rgb)
    }

    pub fn require_rgb(&self) -> Result<()> {
        if self.cpp != 3 || self.cfa.is_some() {
            bail!("Operation requires a developed RGB image");
        }
        Ok(())
    }
}

//! Fixed order; each output sample executes the complete composed recipe.
use crate::{
    color::{self, Matrix},
    edits::{Edits, RetouchMode, ToneMapper},
    geometry::Geometry,
    input::{SensorImage, pixel_count},
};
use anyhow::{Result, ensure};
use rayon::prelude::*;

pub const MODULE_ORDER: &[&str] = &[
    "sensor normalization",
    "hot pixel correction",
    "joint Bayer demosaicing and denoising",
    "chromatic aberration / lens distortion / pinhole perspective / rotation / crop",
    "vignetting / graduated density / exposure",
    "color calibration",
    "original Bayer luminance blend",
    "AgX",
    "clone and heal",
    "tone curve",
    "split toning",
    "neural synthesis",
    "luminance sharpening / edge-aware local contrast",
    "output color transform",
];

pub struct Pipeline<'a> {
    pub source: &'a SensorImage,
    pub edits: &'a Edits,
    pub geometry: Geometry,
    pub calibration: Matrix,
    pub(crate) luma_strength: f32,
    pub curve: Vec<f32>,
    pub gradient: [f32; 2],
    pub retouch_index: Vec<Vec<usize>>,
    pub heal_offsets: Vec<[f32; 3]>,
    pub(crate) agx_reference_peak: f32,
    pub(crate) agx_formation: Option<crate::agx::Formation>,
}

pub(crate) struct SceneSample {
    pub rgb: [f32; 3],
    camera: [f32; 3],
}

#[derive(Debug)]
pub struct Rendered {
    pub width: usize,
    pub height: usize,
    /// Display-linear sRGB; transparent geometric gaps retain alpha=0.
    pub pixels: Vec<[f32; 4]>,
}

impl Rendered {
    pub(crate) fn sample_bilinear(&self, u: f32, v: f32) -> [f32; 4] {
        let x = (u * self.width as f32 - 0.5).clamp(0., (self.width - 1) as f32);
        let y = (v * self.height as f32 - 0.5).clamp(0., (self.height - 1) as f32);
        let ix = x.floor() as usize;
        let iy = y.floor() as usize;
        let tx = x - ix as f32;
        let ty = y - iy as f32;
        let a = self.pixels[iy * self.width + ix];
        let b = self.pixels[iy * self.width + (ix + 1).min(self.width - 1)];
        let c = self.pixels[(iy + 1).min(self.height - 1) * self.width + ix];
        let d =
            self.pixels[(iy + 1).min(self.height - 1) * self.width + (ix + 1).min(self.width - 1)];
        // Premultiply while filtering so transparent context cannot create dark/color fringes.
        let weights = [
            (1. - tx) * (1. - ty),
            tx * (1. - ty),
            (1. - tx) * ty,
            tx * ty,
        ];
        let mut out = [0.; 4];
        let mut weight_sum = 0.;
        for (p, w) in [a, b, c, d].into_iter().zip(weights) {
            weight_sum += w;
            for i in 0..3 {
                out[i] += p[i] * p[3] * w;
            }
            out[3] += p[3] * w;
        }
        if out[3] > 0. {
            let alpha = out[3];
            for v in &mut out[..3] {
                *v /= alpha;
            }
        }
        // Floating-point bilinear weights can sum just below one. Normalize alpha
        // as well as premultiplied RGB so an opaque layer cannot leave false gaps.
        out[3] /= weight_sum;
        out
    }
}

impl<'a> Pipeline<'a> {
    pub fn compile(source: &'a SensorImage, edits: &'a Edits) -> Result<Self> {
        edits.validate()?;
        ensure!(
            source.cfa.is_none(),
            "Joint reconstruction needs its prepared camera RGB source"
        );
        let geometry = Geometry::for_image(source, edits)?;
        let calibration = crate::calibration::matrix(&source.metadata, &edits.scene)?;
        let luma_strength = if source.luma_offset.is_some() && edits.raw.original_luma_percent > 0.
        {
            let neutral = source.metadata.as_shot.map(|v| 1. / v);
            color::luminance(color::apply(calibration, neutral))
                * (0.01 * edits.raw.original_luma_percent)
        } else {
            0.
        };
        let (s, c) = edits.scene.graduated.angle.to_radians().sin_cos();
        let mut retouch_index = vec![Vec::new(); 64 * 64];
        for (i, brush) in edits.display.retouch.iter().enumerate() {
            let rx = brush.radius / geometry.crop[2];
            let ry = brush.radius / (geometry.crop[3] * geometry.aspect);
            let cell = |x: f32| (x * 64.).floor().clamp(0., 63.) as usize;
            for y in cell(brush.target[1] - ry)..=cell(brush.target[1] + ry) {
                for x in cell(brush.target[0] - rx)..=cell(brush.target[0] + rx) {
                    retouch_index[y * 64 + x].push(i);
                }
            }
        }
        let agx_formation = (edits.tone.mapper == ToneMapper::AgxSdr
            && !edits.tone.agx.uses_lattice())
        .then(|| crate::agx::Formation::compile(&edits.tone.agx))
        .transpose()?;
        let mut pipeline = Self {
            source,
            edits,
            geometry,
            calibration,
            luma_strength,
            curve: color::curve_lut(&edits.display.curve, 4096),
            gradient: [s, c],
            retouch_index,
            heal_offsets: Vec::new(),
            agx_formation,
            agx_reference_peak: crate::agx::MID_GRAY * (edits.tone.agx.pivot_ev + 1.).exp2(),
        };
        pipeline.heal_offsets = edits
            .display
            .retouch
            .iter()
            .map(|brush| {
                if brush.mode != RetouchMode::Heal {
                    return [0.; 3];
                }
                let target = pipeline.base(brush.target);
                let source = pipeline.base(brush.source);
                std::array::from_fn(|i| target[i] - source[i])
            })
            .collect();
        Ok(pipeline)
    }

    pub(crate) fn sample_scene(&self, uv: [f32; 2]) -> Option<SceneSample> {
        let p = self.geometry.map(uv, 1)?;
        let mut rgb = self.source.sample(p, &self.edits.raw)?;
        let recovering = self.edits.raw.recover_highlights && self.source.raw_integer;
        let mut positions = [p; 3];
        let displaced_channels =
            self.geometry.ca != [0.; 2] || self.geometry.lens.chromatic_aberration;
        if displaced_channels {
            for channel in [0, 2] {
                let p = self.geometry.map(uv, channel)?;
                let sample = self.source.sample(p, &self.edits.raw)?;
                rgb[channel] = sample[channel];
                positions[channel] = p;
            }
        }
        let camera = rgb;
        if recovering && rgb.iter().any(|v| *v >= crate::highlights::MASK_THRESHOLD) {
            let clipping = std::array::from_fn(|c| {
                self.source.clipping_weights(positions[c], &self.edits.raw)[c]
            });
            rgb = crate::highlights::recover(rgb, clipping, self.source.metadata.as_shot);
        }
        let r2 = self.geometry.radius2(p);
        let scene = &self.edits.scene;
        let grad = &scene.graduated;
        let dist = (uv[0] - grad.center[0]) * self.gradient[0]
            + (uv[1] - grad.center[1]) * self.gradient[1];
        let transition = (0.5 + dist / grad.width).clamp(0., 1.);
        let transition = transition * transition * (3. - 2. * transition);
        let camera_gain = if self.geometry.lens.channel_vignette && displaced_channels {
            for (value, point) in rgb.iter_mut().zip(positions) {
                *value *= self.geometry.lens.lookup(self.geometry.radius2(point), 1);
            }
            1.
        } else if self.geometry.lens.vignette {
            self.geometry.lens.lookup(r2, 1)
        } else {
            1.
        };
        let gain = (scene.exposure
            + scene.vignette[0] * r2
            + scene.vignette[1] * r2 * r2
            + grad.exposure * transition)
            .exp2()
            * camera_gain;
        let mut working = color::apply(self.calibration, rgb);
        if self.luma_strength != 0.
            && let Some(offset) = self.source.luma_offset
        {
            let mut delta = self.luma_strength * self.source.luma_residual(p, offset);
            if self.geometry.lens.channel_vignette && displaced_channels {
                delta *= self.geometry.lens.lookup(r2, 1);
            }
            working = working.map(|v| v + delta);
        }
        Some(SceneSample {
            rgb: working.map(|x| x * gain),
            camera,
        })
    }

    fn base(&self, uv: [f32; 2]) -> [f32; 4] {
        let Some(SceneSample { rgb, camera }) = self.sample_scene(uv) else {
            return [0.; 4];
        };
        let rgb = match self.edits.tone.mapper {
            ToneMapper::Agx => color::agx_legacy(rgb),
            ToneMapper::AgxSdr => {
                let mut amount = self.edits.tone.agx.highlight_purity;
                if amount > 0. && self.source.raw_integer {
                    amount *=
                        crate::highlights::purity_confidence(camera, self.source.metadata.as_shot);
                }
                let form = |scene| match &self.agx_formation {
                    Some(formation) => formation.map(scene),
                    None => color::agx(scene),
                };
                crate::agx::map_highlight(rgb, amount, self.agx_reference_peak, form)
            }
            ToneMapper::Linear => rgb,
        };
        let luma = color::luminance(rgb);
        let rgb = rgb.map(|x| luma + (x - luma) * self.edits.tone.saturation);
        [rgb[0], rgb[1], rgb[2], 1.]
    }

    pub fn sample(&self, uv: [f32; 2]) -> [f32; 4] {
        let mut out = self.base(uv);
        let cell = |x: f32| (x * 64.).floor().clamp(0., 63.) as usize;
        for &index in &self.retouch_index[cell(uv[1]) * 64 + cell(uv[0])] {
            let brush = &self.edits.display.retouch[index];
            let dx = (uv[0] - brush.target[0]) * self.geometry.crop[2];
            let dy = (uv[1] - brush.target[1]) * self.geometry.crop[3] * self.geometry.aspect;
            let d = (dx * dx + dy * dy).sqrt() / brush.radius;
            if d >= 1. {
                continue;
            }
            let weight = if brush.feather <= 0. {
                1.
            } else {
                let t = ((1. - d) / brush.feather).clamp(0., 1.);
                t * t * (3. - 2. * t)
            } * brush.opacity;
            let source_uv = [
                uv[0] + brush.source[0] - brush.target[0],
                uv[1] + brush.source[1] - brush.target[1],
            ];
            let mut clone = self.base(source_uv);
            if clone[3] == 0. {
                continue;
            }
            if brush.mode == RetouchMode::Heal {
                for (i, value) in clone[..3].iter_mut().enumerate() {
                    *value += self.heal_offsets[index][i];
                }
            }
            for i in 0..4 {
                out[i] += weight * (clone[i] - out[i]);
            }
        }
        let e = &self.edits.display;
        let identity_curve = e.curve == [[0., 0.], [1., 1.]];
        if !identity_curve {
            for v in &mut out[..3] {
                *v = color::srgb_decode(color::lookup(&self.curve, color::srgb_encode(*v)));
            }
        }
        let l = color::luminance([out[0], out[1], out[2]]).clamp(0., 1.);
        for (i, v) in out[..3].iter_mut().enumerate() {
            *v *= 1. + e.split_strength * ((1. - l) * e.shadows[i] + l * e.highlights[i] - 1.);
        }
        out
    }

    pub fn dimensions(&self, max_edge: Option<usize>) -> (usize, usize) {
        let (w, h) = (self.geometry.width, self.geometry.height);
        let ratio = max_edge.map_or(1., |m| (m as f64 / w.max(h) as f64).min(1.));
        (
            ((w as f64 * ratio).round() as usize).max(1),
            ((h as f64 * ratio).round() as usize).max(1),
        )
    }

    pub fn render(&self, max_edge: Option<usize>) -> Result<Rendered> {
        let (width, height) = self.dimensions(max_edge);
        self.render_region([0., 0., 1., 1.], width, height)
    }

    /// Viewport rendering reads the original at every zoom level, including 1:1.
    pub fn render_region(&self, region: [f32; 4], width: usize, height: usize) -> Result<Rendered> {
        if self.edits.detail.enabled() {
            let plan = crate::detail::Plan::new(
                &self.edits.detail,
                region,
                [width, height],
                [self.geometry.width, self.geometry.height],
            )?;
            return crate::detail::render(&plan, region, width, height, |region, width, height| {
                self.render_composed_region(region, width, height)
            });
        }
        self.render_composed_region(region, width, height)
    }

    pub(crate) fn render_composed_region(
        &self,
        region: [f32; 4],
        width: usize,
        height: usize,
    ) -> Result<Rendered> {
        let count = pixel_count(width, height, 1)?;
        let step = [region[2] / width as f32, region[3] / height as f32];
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(count)?;
        pixels.resize(count, [0.; 4]);
        pixels
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, p) in row.iter_mut().enumerate() {
                    *p = self.sample([
                        step[0].mul_add(x as f32 + 0.5, region[0]),
                        step[1].mul_add(y as f32 + 0.5, region[1]),
                    ]);
                }
            });
        Ok(Rendered {
            width,
            height,
            pixels,
        })
    }
}

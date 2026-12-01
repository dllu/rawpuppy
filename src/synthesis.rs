//! Cached generated layers, recipe identity, context crops, and exact mask composition.
use crate::{edits::Edits, input::pixel_count, models, pipeline::Rendered};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

pub mod harmonization;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Harmonization {
    #[default]
    None,
    BoundaryPoissonV1,
}
impl Harmonization {
    fn is_none(&self) -> bool {
        *self == Self::None
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MaskDab {
    pub center: [f32; 2],
    pub radius: f32,
}

/// Parameters not exposed by the editor's step/seed controls. Defaults describe
/// existing layers whose recipes predate explicit parameter recording.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct SamplingParameters {
    pub guidance: f64,
    pub strength: f64,
    pub noise_offset: f64,
}
impl Default for SamplingParameters {
    fn default() -> Self {
        Self {
            guidance: 2.,
            strength: 0.99,
            noise_offset: 0.0357,
        }
    }
}
impl SamplingParameters {
    fn is_legacy(&self) -> bool {
        *self == Self::default()
    }
    pub fn validate(&self, steps: usize) -> Result<()> {
        ensure!(
            self.guidance.is_finite() && (0.0..=30.0).contains(&self.guidance),
            "Invalid diffusion guidance"
        );
        ensure!(
            self.strength.is_finite() && self.strength > 0. && self.strength <= 1.,
            "Diffusion strength must be in (0,1]"
        );
        ensure!(
            (steps as f64 * self.strength).floor() >= 1.,
            "Diffusion strength must permit at least one step"
        );
        ensure!(
            self.noise_offset.is_finite() && self.noise_offset.abs() <= 1.,
            "Invalid diffusion noise offset"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GeneratedFill {
    pub region: [f32; 4],
    pub dabs: Vec<MaskDab>,
    pub fill_gaps: bool,
    /// Fraction of brush radius blended inward; zero preserves historical layers.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub feather: f32,
    /// Baked into the saved asset; absent in historical layers.
    #[serde(default, skip_serializing_if = "Harmonization::is_none")]
    pub harmonization: Harmonization,
    pub steps: usize,
    pub seed: i64,
    #[serde(default, skip_serializing_if = "SamplingParameters::is_legacy")]
    pub sampling: SamplingParameters,
    pub asset: String,
    pub sha256: String,
    pub source_sha256: String,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub source_color_revision: u32,
    pub recipe_sha256: String,
    pub model: String,
}

pub struct FillContext {
    pub region: [f32; 4],
    pub dabs: Vec<MaskDab>,
    pub fill_gaps: bool,
}

/// Replan saved selections for the current canvas, adding each current gap once.
pub fn regeneration_contexts(
    fills: &[GeneratedFill],
    width: usize,
    height: usize,
    gap_regions: &[[f32; 4]],
) -> Result<Vec<FillContext>> {
    let mut contexts = Vec::new();
    let mut gaps_added = false;
    for fill in fills {
        if !fill.dabs.is_empty() || !fill.fill_gaps {
            contexts.push(FillContext {
                region: brush_context(&fill.dabs, width, height)?,
                dabs: fill.dabs.clone(),
                fill_gaps: false,
            });
        }
        if fill.fill_gaps && !gaps_added {
            contexts.extend(gap_regions.iter().map(|region| FillContext {
                region: *region,
                dabs: vec![],
                fill_gaps: true,
            }));
            gaps_added = true;
        }
    }
    Ok(contexts)
}

pub fn asset_directory(original: &Path) -> PathBuf {
    let mut path = original.as_os_str().to_os_string();
    path.push(".rawpuppy-assets");
    PathBuf::from(path)
}
pub fn recipe_hash(edits: &Edits) -> Result<String> {
    let mut base = edits.clone();
    base.display.synthesis.clear();
    base.geometry.guides.clear();
    base.geometry.camera = None;
    base.geometry.crop_aspect = None;
    base.detail = Default::default();
    if base.tone.mapper != crate::edits::ToneMapper::AgxSdr {
        base.tone.agx = Default::default();
    } else {
        base.tone.agx.range_margin = crate::agx::AgxEdits::default().range_margin;
    }
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(&base)?)))
}
pub fn valid_hash(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}
fn is_zero(value: &u32) -> bool {
    *value == 0
}
fn is_zero_f32(value: &f32) -> bool {
    *value == 0.
}

impl GeneratedFill {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.feather.is_finite() && (0.0..=1.0).contains(&self.feather),
            "Invalid synthesis edge blend"
        );
        ensure!(
            self.source_color_revision >> 16 <= crate::input::BAYER_RECONSTRUCTION_VERSION
                && self.source_color_revision & 0xffff <= 3,
            "Unsupported source color decoding revision"
        );
        ensure!(
            self.region.iter().all(|v| v.is_finite()) && self.region[2] > 0. && self.region[3] > 0.,
            "Invalid synthesis region"
        );
        ensure!(
            valid_hash(&self.sha256)
                && valid_hash(&self.source_sha256)
                && valid_hash(&self.recipe_sha256),
            "Invalid synthesis identity"
        );
        ensure!(
            self.asset == format!("{}.exr", self.sha256),
            "Synthesis assets must use their content identity"
        );
        ensure!(
            self.model == "moebius-scene-2026-v1",
            "Unsupported synthesis model version"
        );
        ensure!(
            (2..=1000).contains(&self.steps),
            "Invalid synthesis sampling steps"
        );
        self.sampling.validate(self.steps)?;
        for dab in &self.dabs {
            ensure!(
                dab.center.iter().all(|v| v.is_finite())
                    && dab.radius.is_finite()
                    && dab.radius > 0.,
                "Invalid synthesis mask"
            );
        }
        Ok(())
    }
}

pub struct Layers {
    original: PathBuf,
    source_hash: Option<String>,
    color_revision: Option<u32>,
    loaded: HashMap<String, Arc<Rendered>>,
}

#[cfg(feature = "gpu")]
pub(crate) struct ResolvedLayer<'a> {
    pub fill: &'a GeneratedFill,
    pub image: Arc<Rendered>,
}

pub(crate) struct LayerCoverage<'a> {
    layers: Vec<(&'a GeneratedFill, Arc<Rendered>)>,
    aspect: f32,
}
impl LayerCoverage<'_> {
    pub(crate) fn alpha(&self, uv: [f32; 2], mut alpha: f32) -> f32 {
        for (fill, image) in &self.layers {
            let local = [
                (uv[0] - fill.region[0]) / fill.region[2],
                (uv[1] - fill.region[1]) / fill.region[3],
            ];
            if local.iter().all(|v| (0.0..=1.0).contains(v)) {
                let weight = target_weight(fill, uv, self.aspect, alpha);
                if weight > 0. {
                    alpha += weight
                        * sample_layer(image, local[0], local[1])[3].clamp(0., 1.)
                        * (1. - alpha);
                }
            }
        }
        alpha
    }
}

fn target_weight(fill: &GeneratedFill, uv: [f32; 2], aspect: f32, alpha: f32) -> f32 {
    // Missing geometry must remain fully filled, independently of brush edges.
    if fill.fill_gaps && alpha < 1. {
        return 1.;
    }
    let mut weight = 0f32;
    for dab in &fill.dabs {
        let dx = uv[0] - dab.center[0];
        let dy = (uv[1] - dab.center[1]) * aspect;
        let distance2 = dx * dx + dy * dy;
        if distance2 <= dab.radius * dab.radius {
            if fill.feather == 0. {
                return 1.;
            }
            let t = ((1. - distance2.sqrt() / dab.radius) / fill.feather).clamp(0., 1.);
            weight = weight.max(t * t * (3. - 2. * t));
            if weight == 1. {
                return 1.;
            }
        }
    }
    weight
}

impl Layers {
    pub fn new(original: PathBuf) -> Self {
        Self {
            original,
            source_hash: None,
            color_revision: None,
            loaded: HashMap::new(),
        }
    }
    pub fn source_hash(&mut self) -> Result<&str> {
        if self.source_hash.is_none() {
            self.source_hash = Some(models::sha256(&self.original)?);
        }
        Ok(self.source_hash.as_deref().unwrap())
    }
    pub fn store(&mut self, image: &Rendered) -> Result<(String, String)> {
        let directory = asset_directory(&self.original);
        std::fs::create_dir_all(&directory)?;
        let temporary = tempfile::Builder::new()
            .suffix(".exr")
            .tempfile_in(&directory)?
            .into_temp_path();
        // Export atomically replaces this staging path. Close its initial file
        // handle first: Windows cannot replace an open destination file.
        crate::export::write(
            &temporary,
            image,
            crate::color::OutputSpace::LinearSrgb,
            true,
        )?;
        let hash = models::sha256(&temporary)?;
        let name = format!("{hash}.exr");
        let path = directory.join(&name);
        if path.is_file() {
            ensure!(
                models::sha256(&path)? == hash,
                "Existing synthesis asset is corrupt"
            );
        } else {
            temporary.persist_noclobber(path)?;
        }
        self.cache(
            hash.clone(),
            Arc::new(Rendered {
                width: image.width,
                height: image.height,
                pixels: image.pixels.clone(),
            }),
        );
        Ok((name, hash))
    }
    fn cache(&mut self, hash: String, image: Arc<Rendered>) {
        if self.loaded.len() >= 16 && !self.loaded.contains_key(&hash) {
            self.loaded.clear();
        }
        self.loaded.insert(hash, image);
    }
    fn load(&mut self, fill: &GeneratedFill) -> Result<Arc<Rendered>> {
        if let Some(image) = self.loaded.get(&fill.sha256) {
            return Ok(image.clone());
        }
        let path = asset_directory(&self.original).join(&fill.asset);
        ensure!(
            models::sha256(&path).context("Reading saved generated pixels")? == fill.sha256,
            "Synthesis asset checksum mismatch"
        );
        // Decode directly into the owned pixel vector. The image adapter's
        // default allocation budget and full-raster intermediate are unnecessary
        // for our immutable EXR assets.
        let decoded = exr::prelude::read_first_rgba_layer_from_file(
            path,
            |size, _| -> Result<Rendered> {
                let count = pixel_count(size.width(), size.height(), 1)?;
                let mut pixels = Vec::new();
                pixels
                    .try_reserve_exact(count)
                    .context("Allocating saved generated pixels")?;
                pixels.resize(count, [0.; 4]);
                Ok(Rendered {
                    width: size.width(),
                    height: size.height(),
                    pixels,
                })
            },
            |image: &mut Result<Rendered>, position, (r, g, b, a): (f32, f32, f32, f32)| {
                if let Ok(image) = image {
                    image.pixels[position.y() * image.width + position.x()] = [r, g, b, a];
                }
            },
        )?;
        let image = decoded.layer_data.channel_data.pixels?;
        ensure!(
            image.pixels.iter().flatten().all(|v| v.is_finite()),
            "Invalid synthesis asset samples"
        );
        let image = Arc::new(image);
        self.cache(fill.sha256.clone(), image.clone());
        Ok(image)
    }
    fn validate_layers(&mut self, edits: &Edits) -> Result<()> {
        if edits.display.synthesis.is_empty() {
            return Ok(());
        }
        let recipe = recipe_hash(edits)?;
        let source = self.source_hash()?.to_owned();
        let color_revision = match self.color_revision {
            Some(revision) => revision,
            None => *self
                .color_revision
                .insert(crate::input::color_revision(&self.original)?),
        };
        for fill in &edits.display.synthesis {
            fill.validate()?;
            ensure!(
                fill.source_sha256 == source,
                "Generated fill belongs to a different original"
            );
            ensure!(
                fill.source_color_revision == color_revision,
                "Generated fills need regeneration after source decoding or reconstruction changed"
            );
            ensure!(
                fill.recipe_sha256 == recipe,
                "Generated fills need regeneration after changing the preceding edits"
            );
        }
        Ok(())
    }
    /// Validate all identities and resolve visible assets before GPU composition.
    #[cfg(feature = "gpu")]
    pub(crate) fn resolved<'a>(
        &mut self,
        edits: &'a Edits,
        viewport: [f32; 4],
    ) -> Result<Vec<ResolvedLayer<'a>>> {
        self.validate_layers(edits)?;
        let mut resolved = Vec::new();
        resolved.try_reserve(edits.display.synthesis.len())?;
        for fill in &edits.display.synthesis {
            if fill.region[0] + fill.region[2] < viewport[0]
                || fill.region[1] + fill.region[3] < viewport[1]
                || fill.region[0] > viewport[0] + viewport[2]
                || fill.region[1] > viewport[1] + viewport[3]
            {
                continue;
            }
            resolved.push(ResolvedLayer {
                fill,
                image: self.load(fill)?,
            });
        }
        Ok(resolved)
    }
    /// Resolve immutable alpha coverage once for sparse output sampling.
    pub(crate) fn coverage<'a>(
        &mut self,
        edits: &'a Edits,
        viewport: [f32; 4],
        aspect: f32,
    ) -> Result<LayerCoverage<'a>> {
        self.validate_layers(edits)?;
        let mut layers = Vec::new();
        layers.try_reserve(edits.display.synthesis.len())?;
        for fill in &edits.display.synthesis {
            if fill.region[0] + fill.region[2] < viewport[0]
                || fill.region[1] + fill.region[3] < viewport[1]
                || fill.region[0] > viewport[0] + viewport[2]
                || fill.region[1] > viewport[1] + viewport[3]
            {
                continue;
            }
            layers.push((fill, self.load(fill)?));
        }
        Ok(LayerCoverage { layers, aspect })
    }
    /// Resolve all visible immutable layer snapshots before changing any output pixel.
    pub fn apply(&mut self, edits: &Edits, image: &mut Rendered, viewport: [f32; 4]) -> Result<()> {
        if edits.display.synthesis.is_empty() {
            return Ok(());
        }
        self.validate_layers(edits)?;
        let mut prepared = Vec::new();
        prepared.try_reserve(edits.display.synthesis.len())?;
        for fill in &edits.display.synthesis {
            let x0 = ((fill.region[0] - viewport[0]) / viewport[2] * image.width as f32)
                .floor()
                .clamp(0., image.width as f32) as usize;
            let y0 = ((fill.region[1] - viewport[1]) / viewport[3] * image.height as f32)
                .floor()
                .clamp(0., image.height as f32) as usize;
            let x1 = ((fill.region[0] + fill.region[2] - viewport[0]) / viewport[2]
                * image.width as f32)
                .ceil()
                .clamp(0., image.width as f32) as usize;
            let y1 = ((fill.region[1] + fill.region[3] - viewport[1]) / viewport[3]
                * image.height as f32)
                .ceil()
                .clamp(0., image.height as f32) as usize;
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            let layer = self.load(fill)?;
            prepared.push((fill, [x0, y0, x1, y1], layer));
        }
        // No fallible asset operation remains once compositing begins. Only
        // visible context snapshots are retained, never a rollback photo raster.
        for (fill, [x0, y0, x1, y1], layer) in prepared {
            let width = image.width;
            let height = image.height;
            let aspect = (height as f32 / viewport[3]) / (width as f32 / viewport[2]);
            // Pixels within one layer are independent. Finish it before starting
            // the next so overlap and evolving gap coverage retain recipe order.
            image.pixels[y0 * width..y1 * width]
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(row, pixels)| {
                    let y = y0 + row;
                    for (column, pixel) in pixels[x0..x1].iter_mut().enumerate() {
                        let x = x0 + column;
                        let uv = [
                            viewport[0] + viewport[2] * (x as f32 + 0.5) / width as f32,
                            viewport[1] + viewport[3] * (y as f32 + 0.5) / height as f32,
                        ];
                        let u = (uv[0] - fill.region[0]) / fill.region[2];
                        let v = (uv[1] - fill.region[1]) / fill.region[3];
                        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                            continue;
                        }
                        let weight = target_weight(fill, uv, aspect, pixel[3]);
                        if weight == 0. {
                            continue;
                        }
                        let sample = sample_layer(&layer, u, v);
                        let alpha = sample[3].clamp(0., 1.);
                        if alpha == 0. {
                            continue;
                        }
                        let alpha = alpha * weight;
                        for c in 0..3 {
                            pixel[c] += alpha * (sample[c] - pixel[c]);
                        }
                        pixel[3] += alpha * (1. - pixel[3]);
                    }
                });
        }
        Ok(())
    }
}

fn sample_layer(image: &Rendered, u: f32, v: f32) -> [f32; 4] {
    let x = (u * image.width as f32 - 0.5).clamp(0., (image.width - 1) as f32);
    let y = (v * image.height as f32 - 0.5).clamp(0., (image.height - 1) as f32);
    let ix = x.floor() as usize;
    let iy = y.floor() as usize;
    let tx = x - ix as f32;
    let ty = y - iy as f32;
    let a = image.pixels[iy * image.width + ix];
    let b = image.pixels[iy * image.width + (ix + 1).min(image.width - 1)];
    let c = image.pixels[(iy + 1).min(image.height - 1) * image.width + ix];
    let d =
        image.pixels[(iy + 1).min(image.height - 1) * image.width + (ix + 1).min(image.width - 1)];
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

/// Square in image pixels, with context around the brush bounds and no aspect stretching.
pub fn brush_context(dabs: &[MaskDab], width: usize, height: usize) -> Result<[f32; 4]> {
    ensure!(!dabs.is_empty(), "Paint an inpainting mask first");
    let w = width as f64;
    let h = height as f64;
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for dab in dabs {
        let r = dab.radius as f64 * w;
        for i in 0..2 {
            let p = dab.center[i] as f64 * if i == 0 { w } else { h };
            min[i] = min[i].min(p - r);
            max[i] = max[i].max(p + r);
        }
    }
    let side = ((max[0] - min[0]).max(max[1] - min[1]) * 1.6).max(128.);
    Ok(fit_context_to_canvas([
        ((min[0] + max[0] - side) * 0.5 / w) as f32,
        ((min[1] + max[1] - side) * 0.5 / h) as f32,
        (side / w) as f32,
        (side / h) as f32,
    ]))
}

fn fit_context_to_canvas(mut region: [f32; 4]) -> [f32; 4] {
    // Keep the physical square intact, shifting it onto known content on each
    // axis where it fits. Oversized contexts still extend outside the canvas.
    for axis in 0..2 {
        if region[axis + 2] <= 1. {
            region[axis] = region[axis].clamp(0., 1. - region[axis + 2]);
        }
    }
    region
}

pub fn context_mask(
    image: &Rendered,
    region: [f32; 4],
    dabs: &[MaskDab],
    fill_gaps: bool,
    aspect: f32,
) -> Vec<f32> {
    image
        .pixels
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let uv = [
                region[0] + region[2] * ((i % image.width) as f32 + 0.5) / image.width as f32,
                region[1] + region[3] * ((i / image.width) as f32 + 0.5) / image.height as f32,
            ];
            let painted = dabs.iter().any(|dab| {
                let dx = uv[0] - dab.center[0];
                let dy = (uv[1] - dab.center[1]) * aspect;
                dx * dx + dy * dy <= dab.radius * dab.radius
            });
            if painted || (fill_gaps && p[3] < 1.) {
                1.
            } else {
                0.
            }
        })
        .collect()
}

/// Clip target membership while leaving the separate model context mask intact.
pub fn clip_mask_to_canvas(mask: &mut [f32], size: [usize; 2], region: [f32; 4]) -> Result<()> {
    ensure!(
        mask.len() == pixel_count(size[0], size[1], 1)?,
        "Invalid target mask dimensions"
    );
    for (i, value) in mask.iter_mut().enumerate() {
        let uv = [
            region[0] + region[2] * ((i % size[0]) as f32 + 0.5) / size[0] as f32,
            region[1] + region[3] * ((i / size[0]) as f32 + 0.5) / size[1] as f32,
        ];
        if !uv.iter().all(|v| (0.0..=1.0).contains(v)) {
            *value = 0.;
        }
    }
    Ok(())
}

/// Inspect a coarse interior and every output perimeter pixel without a photo raster.
pub fn gap_contexts(
    width: usize,
    height: usize,
    mut alpha: impl FnMut([f32; 2]) -> f32,
) -> Vec<[f32; 4]> {
    if width == 0 || height == 0 {
        return vec![];
    }
    let mut bounds: [Option<[usize; 4]>; 4] = [None; 4];
    let mut include = |cell: [usize; 4], pixel: [usize; 2]| {
        if alpha(output_uv(pixel, width, height)) >= 1. {
            return;
        }
        let quadrant = usize::from(pixel[1] >= height.div_ceil(2)) * 2
            + usize::from(pixel[0] >= width.div_ceil(2));
        if let Some(b) = &mut bounds[quadrant] {
            b[0] = b[0].min(cell[0]);
            b[1] = b[1].min(cell[1]);
            b[2] = b[2].max(cell[2]);
            b[3] = b[3].max(cell[3]);
        } else {
            bounds[quadrant] = Some(cell);
        }
    };
    let (cols, rows) = (width.min(128), height.min(128));
    for y in 0..rows {
        for x in 0..cols {
            // Wider intermediates avoid an artificial image dimension limit.
            let cell = [
                (x as u128 * width as u128 / cols as u128) as usize,
                (y as u128 * height as u128 / rows as u128) as usize,
                (((x + 1) as u128 * width as u128).div_ceil(cols as u128)) as usize,
                (((y + 1) as u128 * height as u128).div_ceil(rows as u128)) as usize,
            ];
            include(
                cell,
                [
                    cell[0] + (cell[2] - cell[0]) / 2,
                    cell[1] + (cell[3] - cell[1]) / 2,
                ],
            );
        }
    }
    for [x, y] in boundary_pixels(width, height) {
        include([x, y, x + 1, y + 1], [x, y]);
    }
    bounds
        .into_iter()
        .flatten()
        .map(|b| {
            let side = ((b[2] - b[0]).max(b[3] - b[1]) as f64 * 1.6).max(128.);
            fit_context_to_canvas([
                ((b[0] as f64 + b[2] as f64 - side) * 0.5 / width as f64) as f32,
                ((b[1] as f64 + b[3] as f64 - side) * 0.5 / height as f64) as f32,
                (side / width as f64) as f32,
                (side / height as f64) as f32,
            ])
        })
        .collect()
}

fn output_uv(pixel: [usize; 2], width: usize, height: usize) -> [f32; 2] {
    [
        (pixel[0] as f32 + 0.5) / width as f32,
        (pixel[1] as f32 + 0.5) / height as f32,
    ]
}

fn boundary_pixels(width: usize, height: usize) -> impl Iterator<Item = [usize; 2]> {
    (0..width)
        .flat_map(move |x| [[x, 0], [x, height - 1]])
        .chain((0..height).flat_map(move |y| [[0, y], [width - 1, y]]))
}

/// Carry narrow output-edge gaps into Moebius's 8-pixel latent mask cells.
pub fn cover_boundary_gaps(
    mask: &mut [f32],
    size: [usize; 2],
    region: [f32; 4],
    canvas: [usize; 2],
    mut alpha: impl FnMut([f32; 2]) -> f32,
) -> Result<()> {
    const STRIDE: usize = 8;
    ensure!(
        mask.len() == pixel_count(size[0], size[1], 1)?,
        "Invalid gap mask dimensions"
    );
    ensure!(
        size.iter().all(|n| n.is_multiple_of(STRIDE)),
        "Gap mask must match latent cells"
    );
    ensure!(canvas.iter().all(|n| *n > 0), "Invalid output dimensions");
    ensure!(
        region.iter().all(|v| v.is_finite()) && region[2] > 0. && region[3] > 0.,
        "Invalid gap context"
    );
    for pixel in boundary_pixels(canvas[0], canvas[1]) {
        let uv = output_uv(pixel, canvas[0], canvas[1]);
        let local = [
            (uv[0] - region[0]) / region[2],
            (uv[1] - region[1]) / region[3],
        ];
        if !local.iter().all(|v| (0.0..=1.0).contains(v)) || alpha(uv) >= 1. {
            continue;
        }
        let cell = std::array::from_fn::<_, 2, _>(|axis| {
            ((local[axis] * size[axis] as f32) as usize).min(size[axis] - 1) / STRIDE * STRIDE
        });
        for y in cell[1]..cell[1] + STRIDE {
            mask[y * size[0] + cell[0]..y * size[0] + cell[0] + STRIDE].fill(1.);
        }
    }
    Ok(())
}

#[cfg(test)]
mod native_asset_tests {
    use super::*;

    #[test]
    fn cold_exr_asset_load_preserves_signed_hdr_and_straight_alpha() {
        let directory = tempfile::tempdir().unwrap();
        let original = directory.path().join("photo.raw");
        std::fs::write(&original, b"owned original").unwrap();
        let mut layers = Layers::new(original.clone());
        let generated = Rendered {
            width: 3,
            height: 2,
            pixels: vec![
                [10., -0.125, 0.625, 0.],
                [1.5, 0.25, 2., 0.25],
                [-0.5, 2., 0.125, 0.5],
                [0.18, 0.25, 0.3, 1.],
                [3., 2., 1., 1.],
                [0., 0., 0., 0.],
            ],
        };
        let (asset, sha256) = layers.store(&generated).unwrap();
        let fill = GeneratedFill {
            region: [0., 0., 1., 1.],
            dabs: vec![MaskDab {
                center: [0.5; 2],
                radius: 1.,
            }],
            fill_gaps: false,
            feather: 0.,
            harmonization: Default::default(),
            steps: 2,
            seed: 0,
            asset,
            sha256,
            source_sha256: layers.source_hash().unwrap().into(),
            source_color_revision: 0,
            recipe_sha256: recipe_hash(&Edits::default()).unwrap(),
            sampling: Default::default(),
            model: "moebius-scene-2026-v1".into(),
        };
        drop(layers);
        let mut fresh = Layers::new(original.clone());
        let loaded = fresh.load(&fill).unwrap();
        assert_eq!((loaded.width, loaded.height), (3, 2));
        assert_eq!(loaded.pixels, generated.pixels);
        let again = fresh.load(&fill).unwrap();
        assert!(Arc::ptr_eq(&loaded, &again));
        assert_eq!(std::fs::read(original).unwrap(), b"owned original");
    }
}

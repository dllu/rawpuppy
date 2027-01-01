//! Backend selection, conservative CPU fallback, and one rendering interface for CLI and GUI.
use crate::{
    edits::{Edits, ReconstructionPreset},
    input::SensorImage,
    pipeline::{Pipeline, Rendered},
};
use anyhow::Result;
use std::sync::Arc;

mod resize;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Backend {
    #[default]
    Auto,
    Cpu,
    Vulkan,
    Metal,
    Cuda,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CudaMemoryMode {
    #[default]
    Auto,
    Copy,
    System,
}

struct PreparedSource {
    original: std::sync::Weak<SensorImage>,
    hot: bool,
    iso: u32,
    preset: ReconstructionPreset,
    ca_seed: Option<crate::lens::CaSeed>,
    pixels: Arc<SensorImage>,
}

pub struct Renderer {
    backend: Backend,
    #[cfg(feature = "gpu")]
    cuda_memory: CudaMemoryMode,
    export: bool,
    initialized: bool,
    #[cfg(feature = "gpu")]
    gpu: Option<crate::gpu::GpuRenderer>,
    label: String,
    layers_on_gpu: bool,
    layers: Option<crate::synthesis::Layers>,
    #[cfg(feature = "moebius")]
    moebius: Option<crate::moebius::Moebius>,
    reconstructed: Option<PreparedSource>,
}
impl Renderer {
    pub fn new(backend: Backend) -> Self {
        Self::with_cuda_memory(backend, CudaMemoryMode::Auto)
    }
    /// File exports verify coherent CUDA output and antialias reductions.
    /// Interactive previews continue to sample directly at the requested size.
    pub fn for_export(backend: Backend) -> Self {
        Self {
            export: true,
            ..Self::new(backend)
        }
    }
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn with_test_gpu(backend: Backend, gpu: crate::gpu::GpuRenderer) -> Self {
        Self {
            initialized: true,
            gpu: Some(gpu),
            ..Self::new(backend)
        }
    }
    pub fn with_cuda_memory(backend: Backend, cuda_memory: CudaMemoryMode) -> Self {
        #[cfg(not(feature = "gpu"))]
        let _ = cuda_memory;
        Self {
            backend,
            #[cfg(feature = "gpu")]
            cuda_memory,
            export: false,
            initialized: false,
            #[cfg(feature = "gpu")]
            gpu: None,
            label: "CPU".into(),
            layers_on_gpu: false,
            layers: None,
            #[cfg(feature = "moebius")]
            moebius: None,
            reconstructed: None,
        }
    }
    pub fn label(&self) -> &str {
        &self.label
    }
    /// Whether the last completed full rendering composed saved layers in its GPU kernel.
    pub fn layers_on_gpu(&self) -> bool {
        self.layers_on_gpu
    }
    pub fn prepare_source(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
    ) -> Result<Arc<SensorImage>> {
        self.prepare_source_with_progress(image, edits, |_| {})
    }
    pub(crate) fn prepare_source_with_progress(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        progress: impl FnMut(crate::corpus::Progress),
    ) -> Result<Arc<SensorImage>> {
        if image.cfa.is_none() {
            return Ok(image);
        }
        let iso = edits.raw.denoise_iso.or(image.metadata.iso).unwrap_or(100);
        let hot = edits.raw.hot_pixels;
        let preset = edits.raw.reconstruction_preset;
        let ca_seed = if preset == ReconstructionPreset::DirectCa {
            image
                .metadata
                .lens_profile
                .as_ref()
                .unwrap_or(&Default::default())
                .ca_seed(&edits.lens)?
        } else {
            None
        };
        let source = Arc::downgrade(&image);
        let cached = self.reconstructed.as_ref().is_some_and(|prepared| {
            prepared.original.ptr_eq(&source)
                && prepared.hot == hot
                && prepared.iso == iso
                && prepared.preset == preset
                && prepared.ca_seed == ca_seed
        });
        if !cached {
            self.reconstructed = None;
            let pixels = crate::corpus::reconstruct_with_progress(
                &image,
                hot,
                iso,
                preset,
                ca_seed.as_ref(),
                progress,
            )?;
            self.reconstructed = Some(PreparedSource {
                original: source,
                hot,
                iso,
                preset,
                ca_seed,
                pixels: Arc::new(pixels),
            });
        }
        let pixels = &mut self.reconstructed.as_mut().unwrap().pixels;
        if edits.raw.original_luma_percent > 0. && pixels.luma_offset.is_none() {
            crate::original_luma::prepare(&image, Arc::make_mut(pixels), hot)?;
        }
        Ok(pixels.clone())
    }
    pub(crate) fn estimate_agx(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        region: [f32; 4],
        pick: crate::agx::Pick,
    ) -> Result<crate::agx::AgxEdits> {
        let image = self.prepare_source(image, edits)?;
        crate::agx::estimate(&image, edits, region, pick)
    }
    pub fn dimensions(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        max_edge: Option<usize>,
    ) -> Result<(usize, usize)> {
        let image = self.prepare_source(image, edits)?;
        Ok(Pipeline::compile(&image, edits)?.dimensions(max_edge))
    }
    pub fn set_document(&mut self, path: std::path::PathBuf) {
        self.reconstructed = None;
        self.layers = Some(crate::synthesis::Layers::new(path));
    }
    fn layer_coverage<'a>(
        &mut self,
        edits: &'a Edits,
        region: [f32; 4],
        aspect: f32,
    ) -> Result<Option<crate::synthesis::LayerCoverage<'a>>> {
        if edits.display.synthesis.is_empty() {
            return Ok(None);
        }
        Ok(Some(
            self.layers
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("Saved fills need the original document path"))?
                .coverage(edits, region, aspect)?,
        ))
    }
    /// Plan corners using sparse interior samples and exact output perimeter pixels.
    pub fn gap_contexts(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
    ) -> Result<Vec<[f32; 4]>> {
        let image = self.prepare_source(image, edits)?;
        let pipeline = Pipeline::compile(&image, edits)?;
        let (w, h) = pipeline.dimensions(None);
        let coverage = self.layer_coverage(edits, [0., 0., 1., 1.], h as f32 / w as f32)?;
        Ok(crate::synthesis::gap_contexts(w, h, |uv| {
            let alpha = pipeline.sample(uv)[3];
            coverage
                .as_ref()
                .map_or(alpha, |layers| layers.alpha(uv, alpha))
        }))
    }
    /// Keep output-edge gaps represented when a bounded inference crop misses them.
    pub fn cover_gap_mask(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        region: [f32; 4],
        mask: &mut [f32],
        size: [usize; 2],
    ) -> Result<()> {
        let image = self.prepare_source(image, edits)?;
        let pipeline = Pipeline::compile(&image, edits)?;
        let (w, h) = pipeline.dimensions(None);
        let coverage = self.layer_coverage(edits, region, h as f32 / w as f32)?;
        crate::synthesis::cover_boundary_gaps(mask, size, region, [w, h], |uv| {
            let alpha = pipeline.sample(uv)[3];
            coverage
                .as_ref()
                .map_or(alpha, |layers| layers.alpha(uv, alpha))
        })
    }
    fn initialize(&mut self) -> Result<()> {
        if self.initialized || self.backend == Backend::Cpu {
            return Ok(());
        }
        self.initialized = true;
        #[cfg(feature = "gpu")]
        {
            let result = std::panic::catch_unwind(|| {
                crate::gpu::GpuRenderer::with_cuda_memory(self.backend, self.cuda_memory)
            })
            .map_err(|_| anyhow::anyhow!("GPU initialization failed"))?;
            match result {
                Ok(gpu) => {
                    self.label = gpu.name().into();
                    self.gpu = Some(gpu);
                    #[cfg(feature = "cuda")]
                    if self.export
                        && let Some(crate::gpu::GpuRenderer::CudaSystem(session)) = &mut self.gpu
                    {
                        session.verify_output = true;
                    }
                }
                Err(e) if self.backend == Backend::Auto => self.label = format!("CPU ({e})"),
                Err(e) => {
                    self.initialized = false;
                    return Err(e);
                }
            }
            Ok(())
        }
        #[cfg(not(feature = "gpu"))]
        {
            if self.backend != Backend::Auto {
                self.initialized = false;
                anyhow::bail!("GPU backends require the gpu Cargo feature");
            }
            Ok(())
        }
    }
    pub fn render(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        max_edge: Option<usize>,
    ) -> Result<Rendered> {
        self.render_with_progress(image, edits, max_edge, |_| {})
    }

    pub(crate) fn render_with_progress(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        max_edge: Option<usize>,
        progress: impl FnMut(f32),
    ) -> Result<Rendered> {
        let image = self.prepare_source(image, edits)?;
        let native = Pipeline::compile(&image, edits)?.dimensions(None).into();
        let size = crate::geometry::fit_size(native, max_edge);
        if self.export && size != native {
            return resize::render(
                native,
                size,
                |region, w, h| self.render_region(image.clone(), edits, region, w, h),
                progress,
            );
        }
        self.render_region(image, edits, crate::geometry::FULL_FRAME, size[0], size[1])
    }
    pub fn render_region(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        region: [f32; 4],
        width: usize,
        height: usize,
    ) -> Result<Rendered> {
        if edits.detail.enabled() {
            edits.validate()?;
            let m = &image.metadata;
            let source = crate::geometry::cropped_size(m.width, m.height, edits.geometry.crop);
            let plan = crate::detail::Plan::new(&edits.detail, region, [width, height], source)?;
            return crate::detail::render(&plan, region, width, height, |region, width, height| {
                self.render_composed_region(image.clone(), edits, region, width, height)
            });
        }
        self.render_composed_region(image, edits, region, width, height)
    }
    fn render_composed_region(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        region: [f32; 4],
        width: usize,
        height: usize,
    ) -> Result<Rendered> {
        self.layers_on_gpu = false;
        #[cfg(feature = "gpu")]
        if !edits.display.synthesis.is_empty() {
            let prepared = self.prepare_source(image.clone(), edits)?;
            let resolved = self
                .layers
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("Saved fills need the original document path"))?
                .resolved(edits, region)?;
            if let Err(error) = self.initialize() {
                if self.backend != Backend::Auto {
                    return Err(error);
                }
                self.label = format!("CPU ({error})");
            }
            if let Some(gpu) = &mut self.gpu {
                match gpu
                    .render_region_with_layers(prepared, edits, region, width, height, &resolved)
                {
                    Ok(rendered) => {
                        self.label = gpu.name().into();
                        self.layers_on_gpu = true;
                        return Ok(rendered);
                    }
                    Err(error) => self.label = format!("CPU ({error})"),
                }
            }
        }
        let mut rendered = self.render_before_synthesis(image, edits, region, width, height)?;
        if !edits.display.synthesis.is_empty() {
            self.layers
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("Saved fills need the original document path"))?
                .apply(edits, &mut rendered, region)?;
        }
        Ok(rendered)
    }
    pub fn render_before_synthesis(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        region: [f32; 4],
        width: usize,
        height: usize,
    ) -> Result<Rendered> {
        let image = self.prepare_source(image, edits)?;
        self.render_prepared_before_synthesis(image, edits, region, width, height)
    }
    fn render_prepared_before_synthesis(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        region: [f32; 4],
        width: usize,
        height: usize,
    ) -> Result<Rendered> {
        if let Err(e) = self.initialize() {
            if self.backend != Backend::Auto {
                return Err(e);
            }
            self.label = format!("CPU ({e})");
        }
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut self.gpu {
            match gpu.render_composed_region(image.clone(), edits, region, width, height) {
                Ok(image) => {
                    self.label = gpu.name().into();
                    return Ok(image);
                }
                Err(e) if self.backend == Backend::Auto => self.label = format!("CPU ({e})"),
                Err(e) => return Err(e),
            }
        }
        Pipeline::compile(&image, edits)?.render_composed_region(region, width, height)
    }

    #[cfg(feature = "moebius")]
    /// Generate current canvas targets, or skip a geometric region already covered.
    pub fn generate_fill(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        region: [f32; 4],
        dabs: Vec<crate::synthesis::MaskDab>,
        fill_gaps: bool,
        settings: &crate::moebius::Sampling,
    ) -> Result<Option<crate::synthesis::GeneratedFill>> {
        ensure_region(region)?;
        settings.validate()?;
        let image = self.prepare_source(image, edits)?;
        let (w, h) = Pipeline::compile(&image, edits)?.dimensions(None);
        let color_revision = image.metadata.color_revision;
        let mut context_edits = edits.clone();
        context_edits.detail = Default::default();
        let hash = crate::synthesis::recipe_hash(edits)?;
        context_edits.display.synthesis.retain(|fill| {
            fill.recipe_sha256 == hash && fill.source_color_revision == color_revision
        });
        let context = self.render_region(image.clone(), &context_edits, region, 512, 512)?;
        let mut mask =
            crate::synthesis::context_mask(&context, region, &dabs, fill_gaps, h as f32 / w as f32);
        let mut targets = mask.clone();
        crate::synthesis::clip_mask_to_canvas(&mut targets, [512, 512], region)?;
        if fill_gaps {
            self.cover_gap_mask(image, &context_edits, region, &mut targets, [512, 512])?;
        }
        if !targets.iter().any(|v| *v > 0.) && fill_gaps {
            return Ok(None);
        }
        anyhow::ensure!(
            targets.iter().any(|v| *v > 0.),
            "No painted pixels or geometric gaps in this region"
        );
        for (mask, target) in mask.iter_mut().zip(targets) {
            *mask = mask.max(target);
        }
        if self.moebius.is_none() {
            let path = crate::models::cache_dir()?.join("models/moebius/torchscript");
            self.moebius = Some(crate::moebius::Moebius::open(
                &path,
                crate::moebius::InferenceDevice::Auto,
            )?);
        }
        let mut generated = self
            .moebius
            .as_ref()
            .unwrap()
            .inpaint_512(&context, &mask, settings)?;
        let harmonization = if fill_gaps {
            crate::synthesis::Harmonization::None
        } else {
            crate::synthesis::harmonization::match_background_v1(&context, &mut generated, &mask)?
        };
        // Exact target membership is evaluated at output resolution when applying
        // the layer. Keep context opaque so subpixel gaps and brush boundaries
        // can interpolate known/generated colors without leaving alpha holes.
        for pixel in &mut generated.pixels {
            pixel[3] = 1.;
        }
        let layers = self
            .layers
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Set the original path before generating a fill"))?;
        let source = layers.source_hash()?.to_owned();
        let (asset, sha256) = layers.store(&generated)?;
        Ok(Some(crate::synthesis::GeneratedFill {
            region,
            dabs,
            fill_gaps,
            feather: 0.15,
            harmonization,
            steps: settings.steps,
            seed: settings.seed,
            sampling: settings.parameters(),
            asset,
            sha256,
            source_sha256: source,
            source_color_revision: color_revision,
            recipe_sha256: crate::synthesis::recipe_hash(edits)?,
            model: "moebius-scene-2026-v1".into(),
        }))
    }
}

#[cfg(feature = "moebius")]
fn ensure_region(region: [f32; 4]) -> Result<()> {
    anyhow::ensure!(
        region.iter().all(|v| v.is_finite()) && region[2] > 0. && region[3] > 0.,
        "Invalid synthesis context"
    );
    Ok(())
}

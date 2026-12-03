//! Persistent sensor residency, bounded output tiles, and a shared composed Rust kernel.
mod kernel;
mod synthesis;
#[cfg(feature = "cuda")]
mod system_cuda;

#[cfg(feature = "cuda")]
pub(crate) fn advise_sensor_allocation(spare: &[std::mem::MaybeUninit<f32>]) {
    system_cuda::advise_owned(spare, false);
}
use crate::synthesis::ResolvedLayer;
use crate::{
    edits::{Edits, ToneMapper},
    input::{SensorImage, pixel_count},
    pipeline::{Pipeline, Rendered},
};
use anyhow::{Context, Result, ensure};
use cubecl::{prelude::*, server::Handle};
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy)]
struct View {
    region: [f32; 4],
    width: usize,
    height: usize,
    tile_bytes: usize,
}

#[cfg(any(feature = "cuda", test))]
fn prefer_gpu<T>(
    preferred: impl FnOnce() -> Result<T>,
    native: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(preferred))
        .unwrap_or_else(|_| Err(anyhow::anyhow!("CUDA initialization panicked")));
    match attempt {
        Ok(gpu) => Ok(gpu),
        Err(cuda) => {
            let fallback = std::panic::catch_unwind(std::panic::AssertUnwindSafe(native))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("Native GPU initialization panicked")));
            fallback.map_err(|native| {
                anyhow::anyhow!("CUDA unavailable: {cuda:#}; native GPU unavailable: {native:#}")
            })
        }
    }
}

pub use crate::render::{Backend, CudaMemoryMode};

pub enum GpuRenderer {
    Wgpu(Session<cubecl::wgpu::WgpuRuntime>),
    #[cfg(feature = "cuda")]
    Cuda(Session<cubecl::cuda::CudaRuntime>),
    #[cfg(feature = "cuda")]
    CudaSystem(Box<system_cuda::SystemCuda>),
}

pub struct Session<R: Runtime> {
    client: ComputeClient<R>,
    workgroup_size: u32,
    source: Option<Arc<SensorImage>>,
    input: Option<Handle>,
    agx_lattice: Option<Handle>,
    layer_atlas: synthesis::Atlas,
    layer_pixels: Option<Handle>,
}

fn wgpu_client(backend: Backend) -> Result<ComputeClient<cubecl::wgpu::WgpuRuntime>> {
    // CubeCL registers a server per device globally. Register its default device
    // once, including Auto, and give each renderer an independent session on it.
    static CLIENT: OnceLock<ComputeClient<cubecl::wgpu::WgpuRuntime>> = OnceLock::new();
    let client = CLIENT.get_or_init(|| {
        let device = cubecl::wgpu::WgpuDevice::default();
        match backend {
            Backend::Vulkan => {
                cubecl::wgpu::init_setup::<cubecl::wgpu::Vulkan>(&device, Default::default());
            }
            Backend::Metal => {
                cubecl::wgpu::init_setup::<cubecl::wgpu::Metal>(&device, Default::default());
            }
            _ => {}
        }
        cubecl::wgpu::WgpuRuntime::client(&device)
    });
    let matches = match backend {
        Backend::Vulkan => {
            *client.info() == <cubecl::wgpu::Vulkan as cubecl::wgpu::GraphicsApi>::backend()
        }
        Backend::Metal => {
            *client.info() == <cubecl::wgpu::Metal as cubecl::wgpu::GraphicsApi>::backend()
        }
        _ => true,
    };
    ensure!(
        matches,
        "Requested {backend:?}, but shared wgpu device uses {:?}",
        client.info()
    );
    Ok(client.clone())
}

impl GpuRenderer {
    pub fn new(backend: Backend) -> Result<Self> {
        Self::with_cuda_memory(backend, CudaMemoryMode::Auto)
    }
    pub fn with_cuda_memory(backend: Backend, mode: CudaMemoryMode) -> Result<Self> {
        match backend {
            Backend::Cpu => anyhow::bail!("CPU is not a GPU backend"),
            Backend::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    // SAFETY: these probes only load the CUDA libraries through the
                    // configured system loader; no device calls occur before checking.
                    ensure!(
                        unsafe { cudarc::driver::sys::is_culib_present() },
                        "CUDA driver library is unavailable"
                    );
                    ensure!(
                        unsafe { cudarc::nvrtc::sys::is_culib_present() },
                        "CUDA runtime compiler (NVRTC) is unavailable"
                    );
                    ensure!(
                        cubecl::cuda::install::cuda_path()
                            .is_some_and(|path| path.join("include/cuda_runtime.h").is_file()),
                        "CUDA toolkit headers are unavailable; set CUDA_PATH to the toolkit directory"
                    );
                    ensure!(
                        std::env::var("RUST_MIN_STACK")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                            .is_some_and(|n| n >= 32 * 1024 * 1024),
                        "CUDA compilation needs RUST_MIN_STACK=33554432 for the compiler worker; the Rawpuppy executable configures this at startup"
                    );
                    if mode != CudaMemoryMode::Copy {
                        if let Some(session) = system_cuda::SystemCuda::try_new()? {
                            return Ok(Self::CudaSystem(Box::new(session)));
                        }
                        ensure!(
                            mode != CudaMemoryMode::System,
                            "This CUDA device lacks coherent integrated system-memory access"
                        );
                    }
                    Ok(Self::Cuda(Session::new(cubecl::cuda::CudaRuntime::client(
                        &Default::default(),
                    ))))
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = mode;
                    anyhow::bail!("CUDA support requires cargo build --release --features cuda")
                }
            }
            Backend::Auto => {
                #[cfg(feature = "cuda")]
                {
                    prefer_gpu(
                        || Self::with_cuda_memory(Backend::Cuda, mode),
                        || Ok(Self::Wgpu(Session::new(wgpu_client(Backend::Auto)?))),
                    )
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = mode;
                    Ok(Self::Wgpu(Session::new(wgpu_client(backend)?)))
                }
            }
            Backend::Vulkan | Backend::Metal => Ok(Self::Wgpu(Session::new(wgpu_client(backend)?))),
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Self::Wgpu(s) => cubecl::wgpu::WgpuRuntime::name(&s.client),
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => "cuda",
            #[cfg(feature = "cuda")]
            Self::CudaSystem(_) => "cuda (system memory)",
        }
    }
    pub fn render(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        max_edge: Option<usize>,
    ) -> Result<Rendered> {
        let pipeline = Pipeline::compile(&image, edits)?;
        let (w, h) = pipeline.dimensions(max_edge);
        self.render_region(image, edits, [0., 0., 1., 1.], w, h)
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
            let pipeline = Pipeline::compile(&image, edits)?;
            let plan = crate::detail::Plan::new(
                &edits.detail,
                region,
                [width, height],
                [pipeline.geometry.width, pipeline.geometry.height],
            )?;
            return crate::detail::render(&plan, region, width, height, |r, w, h| {
                self.render_composed_region(image.clone(), edits, r, w, h)
            });
        }
        self.render_composed_region(image, edits, region, width, height)
    }
    pub(crate) fn render_composed_region(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        region: [f32; 4],
        width: usize,
        height: usize,
    ) -> Result<Rendered> {
        self.render_region_tiled(image, edits, region, width, height, 64 * 1024 * 1024)
    }
    fn render_region_tiled(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        region: [f32; 4],
        width: usize,
        height: usize,
        tile_bytes: usize,
    ) -> Result<Rendered> {
        self.render_layered(
            image,
            edits,
            View {
                region,
                width,
                height,
                tile_bytes,
            },
            &[],
        )
    }
    pub(crate) fn render_region_with_layers(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        region: [f32; 4],
        width: usize,
        height: usize,
        layers: &[ResolvedLayer<'_>],
    ) -> Result<Rendered> {
        self.render_layered(
            image,
            edits,
            View {
                region,
                width,
                height,
                tile_bytes: 64 * 1024 * 1024,
            },
            layers,
        )
    }
    fn render_layered(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        view: View,
        layers: &[ResolvedLayer<'_>],
    ) -> Result<Rendered> {
        match self {
            Self::Wgpu(s) => s.render(image, edits, view, layers),
            #[cfg(feature = "cuda")]
            Self::Cuda(s) => s.render(image, edits, view, layers),
            #[cfg(feature = "cuda")]
            Self::CudaSystem(s) => s.render(image, edits, view, layers),
        }
    }
}

fn output_tile_pixels(bytes: usize) -> Result<usize> {
    let pixels = bytes.min(64 * 1024 * 1024) / 16;
    ensure!(pixels > 0, "GPU output binding cannot hold one RGBA pixel");
    Ok(pixels)
}

fn output_tile_dimensions(
    dims: &mut [u32],
    width: usize,
    height: usize,
    start: usize,
    count: usize,
) {
    dims[19] = width as u32;
    dims[20] = height as u32;
    dims[25] = (start % width) as u32;
    dims[26] = (start / width) as u32;
    dims[27] = count as u32;
}

fn check_empty_frame(pipeline: &Pipeline<'_>, view: View, pixels: &[[f32; 4]]) -> Result<()> {
    if pixels.iter().any(|p| p[3] > 0.) {
        return Ok(());
    }
    // A viewport can legitimately contain only gaps. Check the same center
    // pixel as the shader before sending a fully transparent result to the UI.
    let [left, top, width, height] = view.region;
    let center = [
        (width / view.width as f32).mul_add((view.width / 2) as f32 + 0.5, left),
        (height / view.height as f32).mul_add((view.height / 2) as f32 + 0.5, top),
    ];
    ensure!(
        pipeline.sample(center)[3] == 0.,
        "GPU returned a transparent frame where the photo is visible"
    );
    Ok(())
}

struct ShaderArguments {
    params: Vec<f32>,
    dims: Vec<u32>,
    layer_info: Vec<f32>,
    index: Vec<u32>,
}
impl ShaderArguments {
    fn new(
        pipeline: &Pipeline<'_>,
        edits: &Edits,
        view: View,
        layers: &[ResolvedLayer<'_>],
        offsets: &[u32],
        max_bytes: usize,
    ) -> Result<Self> {
        let View {
            region,
            width,
            height,
            ..
        } = view;
        let image = pipeline.source;
        let g = &pipeline.geometry;
        let s = &edits.scene;
        let display = &edits.display;
        let mut params: Vec<f32> = g
            .homography
            .into_iter()
            .flatten()
            .chain(pipeline.calibration.into_iter().flatten())
            .collect();
        params.extend(g.crop);
        params.push(g.aspect);
        params.extend(g.distortion);
        params.extend(g.ca);
        params.push(s.exposure);
        params.extend(s.vignette);
        params.extend([
            s.graduated.exposure,
            pipeline.gradient[0],
            pipeline.gradient[1],
            s.graduated.center[0],
            s.graduated.center[1],
            s.graduated.width,
            edits.tone.saturation,
            pipeline.luma_strength,
            display.split_strength,
        ]);
        params.extend(display.shadows);
        params.extend(display.highlights);
        // Match the CPU's once-computed pixel steps. Device floating-point
        // division otherwise introduces subpixel drift on very wide outputs.
        params.extend([
            region[0],
            region[1],
            region[2] / width as f32,
            region[3] / height as f32,
        ]);
        params.extend(crate::agx::TO_REC2020.into_iter().flatten());
        params.extend(crate::agx::TO_SRGB.into_iter().flatten());
        assert_eq!(params.len(), 67);
        params.extend([
            (g.lens.distortion || g.lens.chromatic_aberration) as u8 as f32,
            if g.lens.channel_vignette {
                2.
            } else {
                g.lens.vignette as u8 as f32
            },
            g.lens.chromatic_aberration as u8 as f32,
        ]);
        params.extend(image.metadata.as_shot);
        params.extend(g.lens.lut.iter().flatten().copied());
        let (transpose, fx, fy) = image.orientation.to_flips();
        let mut dims = vec![
            image.metadata.sensor_width as u32,
            image.metadata.sensor_height as u32,
            image.cpp as u32,
            image.origin[0] as u32,
            image.origin[1] as u32,
            image.active[0] as u32,
            image.active[1] as u32,
            transpose as u32,
            fx as u32,
            fy as u32,
            2,
            2,
        ];
        for y in 0..2 {
            for x in 0..2 {
                dims.push(image.cfa.as_ref().map_or(0, |c| c.color_at(y, x)) as u32);
            }
        }
        dims.extend([
            edits.raw.hot_pixels as u32,
            match edits.tone.mapper {
                ToneMapper::Linear => 0,
                ToneMapper::Agx => 1,
                ToneMapper::AgxSdr if pipeline.agx_formation.is_some() => 3,
                ToneMapper::AgxSdr => 2,
            },
            (display.curve != [[0., 0.], [1., 1.]]) as u32,
            width as u32,
            0,
            edits.raw.recover_highlights as u32,
            image.raw_integer as u32,
            image.clipping_offset.is_some() as u32,
            image.clipping_offset.unwrap_or(0) as u32,
            0,
            0,
            0,
        ]);
        let mut brushes: Vec<f32> = Vec::new();
        for (i, b) in display.retouch.iter().enumerate() {
            brushes.extend(b.source);
            brushes.extend(b.target);
            brushes.extend([b.radius, b.feather, b.opacity]);
            brushes.extend(pipeline.heal_offsets[i]);
        }
        if brushes.is_empty() {
            brushes.push(0.);
        }
        let mut index = vec![0u32; 4097];
        let mut references = Vec::new();
        for (i, cell) in pipeline.retouch_index.iter().enumerate() {
            index[i] = u32::try_from(references.len())?;
            references.extend(cell.iter().map(|i| *i as u32));
        }
        index[4096] = u32::try_from(references.len())?;
        index.extend(references);
        let curve_offset = u32::try_from(params.len())?;
        params.extend_from_slice(&pipeline.curve);
        let brush_offset = u32::try_from(params.len())?;
        params.extend_from_slice(&brushes);
        let metadata_offset = u32::try_from(index.len())?;
        let layer_info = synthesis::arguments(
            layers, offsets, region, width, height, &mut index, max_bytes,
        )?;
        let agx_offset = u32::try_from(params.len())?;
        params.extend([edits.tone.agx.highlight_purity, pipeline.agx_reference_peak]);
        if let Some(formation) = &pipeline.agx_formation {
            params.extend(formation.input.into_iter().flatten());
            params.extend(formation.output.into_iter().flatten());
            params.extend([
                formation.black_ev,
                formation.inv_range,
                formation.preserve_hue,
            ]);
            params.extend_from_slice(&formation.curve);
        }
        dims.extend([
            curve_offset,
            brush_offset,
            u32::try_from(layers.len())?,
            metadata_offset,
            agx_offset,
            u32::try_from(image.luma_offset.unwrap_or(0))?,
        ]);
        ensure!(
            params.len() * 4 <= max_bytes,
            "Combined parameters exceed GPU storage binding; use CPU"
        );
        Ok(Self {
            params,
            dims,
            layer_info,
            index,
        })
    }
}

impl<R: Runtime> Session<R> {
    fn new(client: ComputeClient<R>) -> Self {
        let hardware = &client.properties().hardware;
        let workgroup_size = 256
            .min(hardware.max_units_per_cube)
            .min(hardware.max_cube_dim.0);
        Self {
            client,
            workgroup_size,
            source: None,
            input: None,
            agx_lattice: None,
            layer_atlas: Default::default(),
            layer_pixels: None,
        }
    }
    fn render(
        &mut self,
        image: Arc<SensorImage>,
        edits: &Edits,
        view: View,
        layers: &[ResolvedLayer<'_>],
    ) -> Result<Rendered> {
        let View {
            region: _,
            width,
            height,
            tile_bytes,
        } = view;
        let pipeline = Pipeline::compile(&image, edits)?;
        let source_bytes = image
            .data
            .len()
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("Sensor buffer size overflow"))?;
        let page = self.client.properties().memory.max_page_size as usize;
        ensure!(
            source_bytes <= page,
            "Sensor allocation exceeds this GPU's storage binding size; use CPU"
        );
        ensure!(
            image.data.len() <= u32::MAX as usize
                && image.metadata.sensor_width < i32::MAX as usize
                && image.metadata.sensor_height < i32::MAX as usize,
            "Sensor indexing exceeds this GPU kernel's addressing range; use CPU"
        );
        let count = pixel_count(width, height, 1)?;
        ensure!(
            width <= u32::MAX as usize && height <= u32::MAX as usize,
            "Output dimensions exceed GPU addressing; use CPU"
        );
        if self
            .source
            .as_ref()
            .is_none_or(|source| !Arc::ptr_eq(source, &image))
        {
            self.input = None;
            self.source = None;
            self.input = Some(
                self.client
                    .create_from_slice(bytemuck::cast_slice(&image.data)),
            );
            self.source = Some(image.clone());
        }
        let changed = self.layer_atlas.update(layers, page)?;
        ensure!(
            self.layer_atlas.data().len() * 4 <= page,
            "Generated pixels exceed this GPU storage binding; use CPU"
        );
        if changed || self.layer_pixels.is_none() {
            self.layer_pixels = Some(
                self.client
                    .create_from_slice(bytemuck::cast_slice(self.layer_atlas.data())),
            );
        }
        let ShaderArguments {
            params,
            mut dims,
            layer_info,
            index,
        } = ShaderArguments::new(
            &pipeline,
            edits,
            view,
            layers,
            &self.layer_atlas.offsets,
            page,
        )?;
        let (agx_lattice, agx_len) =
            if edits.tone.mapper == ToneMapper::AgxSdr && pipeline.agx_formation.is_none() {
                let data = crate::agx::lattice();
                ensure!(
                    data.len() * 4 <= page,
                    "AgX lattice exceeds this device's binding size"
                );
                let handle = self.agx_lattice.get_or_insert_with(|| {
                    self.client.create_from_slice(bytemuck::cast_slice(data))
                });
                (handle.clone(), data.len())
            } else {
                (self.client.create_from_slice(&[0; 4]), 1)
            };
        let info_buffer = self
            .client
            .create_from_slice(bytemuck::cast_slice(&layer_info));
        let index_buffer = self.client.create_from_slice(bytemuck::cast_slice(&index));
        let tile_pixels = output_tile_pixels(tile_bytes.min(page))?;
        let mut pixels: Vec<[f32; 4]> = Vec::new();
        pixels.try_reserve_exact(count)?;
        for start in (0..count).step_by(tile_pixels) {
            let tile_count = tile_pixels.min(count - start);
            ensure!(
                tile_count <= u32::MAX as usize / 4,
                "GPU tile indexing overflow"
            );
            output_tile_dimensions(&mut dims, width, height, start, tile_count);
            let parameters = self.client.create_from_slice(bytemuck::cast_slice(&params));
            let dimensions = self.client.create_from_slice(bytemuck::cast_slice(&dims));
            let output = self.client.empty(tile_count * 16);
            let groups = (tile_count as u32).div_ceil(self.workgroup_size);
            let gx = groups.min(65535);
            let gy = groups.div_ceil(gx);
            // SAFETY: all arrays remain live through readback; input/metadata lengths are
            // validated and the kernel guards every output index. Grid overshoot is expected.
            unsafe {
                kernel::render::launch_unchecked::<R>(
                    &self.client,
                    CubeCount::Static(gx, gy, 1),
                    CubeDim::new_1d(self.workgroup_size),
                    ArrayArg::from_raw_parts(
                        self.input.as_ref().unwrap().clone(),
                        image.data.len(),
                    ),
                    ArrayArg::from_raw_parts(dimensions.clone(), dims.len()),
                    ArrayArg::from_raw_parts(parameters.clone(), params.len()),
                    ArrayArg::from_raw_parts(
                        self.layer_pixels.as_ref().unwrap().clone(),
                        self.layer_atlas.data().len(),
                    ),
                    ArrayArg::from_raw_parts(agx_lattice.clone(), agx_len),
                    ArrayArg::from_raw_parts(info_buffer.clone(), layer_info.len()),
                    ArrayArg::from_raw_parts(index_buffer.clone(), index.len()),
                    ArrayArg::from_raw_parts(output.clone(), tile_count * 4),
                );
            }
            let bytes = self.client.read_one(output)?;
            // wgpu readback submits the copy but leaves kernel launch errors queued.
            // Check the same stream before accepting a correctly sized, unwritten tile.
            self.client.flush().context("GPU photo kernel failed")?;
            let values = bytemuck::try_cast_slice::<u8, [f32; 4]>(&bytes)
                .map_err(|e| anyhow::anyhow!("GPU output alignment: {e}"))?;
            ensure!(
                values.len() == tile_count,
                "GPU returned an incomplete tile"
            );
            pixels.extend_from_slice(values);
        }
        check_empty_frame(&pipeline, view, &pixels)?;
        Ok(Rendered {
            width,
            height,
            pixels,
        })
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;

    #[test]
    fn empty_gpu_frame_is_valid_only_when_the_reference_pixel_is_a_gap() {
        let source = SensorImage::from_rgb(3, 2, vec![0.; 18]).unwrap();
        let edits = Edits::default();
        let pipeline = Pipeline::compile(&source, &edits).unwrap();
        let view = View {
            region: crate::geometry::FULL_FRAME,
            width: 3,
            height: 2,
            tile_bytes: 96,
        };
        let empty = [[0.; 4]; 6];
        assert!(check_empty_frame(&pipeline, view, &empty).is_err());
        assert!(check_empty_frame(&pipeline, view, &[[0., 0., 0., 1.]; 6]).is_ok());
        let gap = View {
            region: [1.1, 0., 0.1, 1.],
            ..view
        };
        assert!(check_empty_frame(&pipeline, gap, &empty).is_ok());
    }

    #[test]
    #[ignore = "requires a working native Vulkan or Metal compute device"]
    fn rejected_photo_dispatch_falls_back_in_auto_and_errors_in_explicit_mode() {
        use crate::render::Renderer;

        let client = wgpu_client(Backend::Auto).unwrap();
        let rejected = || {
            let mut session = Session::new(client.clone());
            // Have the runtime reject this dispatch before it can write any pixels.
            session.workgroup_size = client.properties().hardware.max_cube_dim.0 + 1;
            GpuRenderer::Wgpu(session)
        };
        let source = Arc::new(
            SensorImage::open(std::path::Path::new(
                "docs/images/standard-london-before.jpg",
            ))
            .unwrap(),
        );
        let edits = Edits::default();
        let native = if cfg!(target_os = "macos") {
            Backend::Metal
        } else {
            Backend::Vulkan
        };
        let mut explicit = Renderer::with_test_gpu(native, rejected());
        let error = explicit
            .render(source.clone(), &edits, Some(48))
            .unwrap_err();
        assert!(error.to_string().contains("photo kernel"), "{error:#}");

        let mut auto = Renderer::with_test_gpu(Backend::Auto, rejected());
        let actual = auto.render(source.clone(), &edits, Some(48)).unwrap();
        let cpu = Renderer::new(Backend::Cpu)
            .render(source, &edits, Some(48))
            .unwrap();
        assert_eq!(actual.pixels, cpu.pixels);
        assert!(actual.pixels.iter().all(|p| p[3] == 1.));
        assert!(auto.label().starts_with("CPU"), "{}", auto.label());
    }

    #[test]
    fn automatic_selection_keeps_cuda_and_reports_both_failures() {
        assert_eq!(
            prefer_gpu(|| Ok(1), || panic!("Native must not replace working CUDA")).unwrap(),
            1
        );
        let failed = prefer_gpu::<()>(
            || anyhow::bail!("no CUDA device"),
            || anyhow::bail!("no native adapter"),
        )
        .unwrap_err()
        .to_string();
        assert!(failed.contains("no CUDA device") && failed.contains("no native adapter"));
    }

    #[test]
    #[ignore = "requires a working native Vulkan or Metal compute device"]
    fn unavailable_or_panicking_cuda_still_renders_on_native_gpu() {
        let source = Arc::new(SensorImage::from_rgb(13, 17, vec![0.2; 13 * 17 * 3]).unwrap());
        let mut edits = Edits::default();
        edits.tone.mapper = ToneMapper::Linear;
        let expected = Pipeline::compile(&source, &edits)
            .unwrap()
            .render(None)
            .unwrap();
        let native = if cfg!(target_os = "macos") {
            Backend::Metal
        } else {
            Backend::Vulkan
        };
        for panics in [false, true] {
            let mut selected = prefer_gpu(
                || {
                    if panics {
                        panic!("simulated CUDA driver failure");
                    }
                    anyhow::bail!("simulated missing CUDA device")
                },
                || GpuRenderer::new(native),
            )
            .unwrap();
            assert!(selected.name().starts_with("wgpu"));
            let actual = selected.render(source.clone(), &edits, None).unwrap();
            assert!(
                actual
                    .pixels
                    .iter()
                    .zip(&expected.pixels)
                    .all(|(a, b)| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6))
            );
        }
        assert!(source.data.iter().all(|v| *v == 0.2));
    }
}

#[cfg(test)]
mod tile_tests {
    use super::*;
    #[test]
    fn output_budgets_are_strict_and_support_rows_larger_than_a_tile() {
        assert_eq!(
            output_tile_pixels(64 * 1024 * 1024 + 16).unwrap(),
            4 * 1024 * 1024
        );
        assert_eq!(output_tile_pixels(35 * 16 + 7).unwrap(), 35);
        assert!(output_tile_pixels(15).is_err());
        let mut dims = vec![0; 28];
        output_tile_dimensions(&mut dims, 100_003, 17, 100_003 + 91, 35);
        assert_eq!(
            (dims[19], dims[20], dims[25], dims[26], dims[27]),
            (100_003, 17, 91, 1, 35)
        );
    }

    #[test]
    #[ignore = "requires a working Vulkan/Metal/CUDA compute device"]
    fn tiny_output_bindings_preserve_global_coordinates_and_composed_edits() {
        use crate::edits::{Retouch, RetouchMode};
        let modes = if std::env::var_os("RAWPUPPY_TEST_CUDA").is_some() {
            vec![
                (Backend::Cuda, CudaMemoryMode::Copy),
                (Backend::Cuda, CudaMemoryMode::System),
            ]
        } else {
            vec![(Backend::Auto, CudaMemoryMode::Auto)]
        };
        for (backend, memory) in modes {
            let mut gpu = GpuRenderer::with_cuda_memory(backend, memory).unwrap();
            for monochrome in [false, true] {
                let mut source = SensorImage::from_rgb(
                    19,
                    23,
                    (0..19 * 23)
                        .flat_map(|i| [i as f32 / 400. - 0.1, (i % 31) as f32 / 31., 0.4])
                        .collect(),
                )
                .unwrap();
                if monochrome {
                    source.data = source
                        .data
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|p| p[1])
                        .collect();
                    source.cpp = 1;
                }
                let source = Arc::new(source);
                let original = source.data.clone();
                let mut edits = Edits::default();
                edits.tone.mapper = ToneMapper::Linear;
                edits.raw.hot_pixels = true;
                edits.geometry.rotation = 3.;
                edits.geometry.pitch = 4.;
                edits.geometry.crop = [0.05, 0.02, 0.9, 0.95];
                edits.scene.exposure = 0.7;
                edits.scene.graduated.exposure = -0.5;
                edits.display.retouch.push(Retouch {
                    source: [0.2, 0.3],
                    target: [0.7, 0.6],
                    radius: 0.15,
                    feather: 0.4,
                    opacity: 0.8,
                    mode: RetouchMode::Clone,
                });
                let region = [0.03, 0.04, 0.91, 0.88];
                let expected = Pipeline::compile(&source, &edits)
                    .unwrap()
                    .render_region(region, 73, 41)
                    .unwrap();
                let actual = gpu
                    .render_region_tiled(source.clone(), &edits, region, 73, 41, 64 * 16)
                    .unwrap();
                let untiled = gpu
                    .render_region_tiled(source.clone(), &edits, region, 73, 41, 64 * 1024 * 1024)
                    .unwrap();
                assert!(
                    actual.pixels == untiled.pixels,
                    "Output tile layout changed composed RGB/Bayer pixels"
                );
                assert_eq!((actual.width, actual.height), (73, 41));
                for (a, b) in actual.pixels.iter().zip(&expected.pixels) {
                    assert!(
                        a.iter().zip(b).all(|(a, b)| (*a - b).abs() < 0.0003),
                        "{} pixel mismatch {a:?} vs {b:?}",
                        gpu.name()
                    );
                    assert_eq!(a[3], b[3]);
                }
                assert_eq!(source.data, original);
            }
            let source = Arc::new(
                SensorImage::from_rgb(
                    100_003,
                    3,
                    (0..100_003 * 3)
                        .flat_map(|i| [(i % 257) as f32 / 256., 0.18, 0.4])
                        .collect(),
                )
                .unwrap(),
            );
            let mut edits = Edits::default();
            edits.tone.mapper = ToneMapper::Linear;
            let expected = Pipeline::compile(&source, &edits)
                .unwrap()
                .render(None)
                .unwrap();
            let actual = gpu
                .render_region_tiled(
                    source.clone(),
                    &edits,
                    [0., 0., 1., 1.],
                    100_003,
                    3,
                    8192 * 16,
                )
                .unwrap();
            let untiled = gpu
                .render_region_tiled(
                    source.clone(),
                    &edits,
                    [0., 0., 1., 1.],
                    100_003,
                    3,
                    64 * 1024 * 1024,
                )
                .unwrap();
            assert!(
                actual.pixels == untiled.pixels,
                "Output tile layout changed rendered pixels"
            );
            let mut max_error = 0f32;
            for (i, (a, b)) in actual.pixels.iter().zip(&expected.pixels).enumerate() {
                assert!(
                    a.iter().zip(b).all(|(a, b)| (*a - b).abs() < 0.0003),
                    "{} wide pixel {i}: {a:?} vs CPU {b:?}",
                    gpu.name()
                );
                for c in 0..3 {
                    max_error = max_error.max((a[c] - b[c]).abs());
                }
                assert_eq!(a[3], b[3]);
            }
            eprintln!(
                "{}: RGB/Bayer composed 64-pixel output tiles and 100003-pixel rows passed; wide max CPU error {max_error:.8}; all tile layouts pixel-identical",
                gpu.name()
            );
        }
    }
}

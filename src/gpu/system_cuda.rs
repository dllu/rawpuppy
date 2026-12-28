//! CUDA driver adapter for coherent system allocations; kernels stay in the shared Rust DSL.
use super::{ShaderArguments, View, kernel, output_tile_dimensions, output_tile_pixels};
use crate::synthesis::ResolvedLayer;
use crate::{
    edits::{Edits, ToneMapper},
    input::{SensorImage, pixel_count},
    pipeline::{Pipeline, Rendered},
};
use anyhow::{Context, Result, ensure};
use cubecl::{
    Compiler, CubeTask,
    codegen::InfoBuilder,
    cuda::{CudaCompiler, CudaRuntime},
    prelude::*,
};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg,
        sys::CUdevice_attribute::*,
    },
    nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts},
};
use sha2::{Digest, Sha256};
use std::{marker::PhantomData, sync::Arc};

pub struct SystemCuda {
    client: ComputeClient<CudaRuntime>,
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    function: Option<CudaFunction>,
    source: Option<Arc<SensorImage>>,
    lattice_advised: bool,
    layer_atlas: super::synthesis::Atlas,
    pub(crate) verify_output: bool,
}

struct HostArray<'a> {
    pointer: u64,
    length: usize,
    _allocation: PhantomData<&'a [u8]>,
}
impl<'a> HostArray<'a> {
    fn read<T: bytemuck::Pod>(slice: &'a [T]) -> Self {
        Self {
            pointer: slice.as_ptr() as usize as u64,
            length: slice.len(),
            _allocation: PhantomData,
        }
    }
    fn write(slice: &'a mut [[f32; 4]]) -> Self {
        Self {
            pointer: slice.as_mut_ptr() as usize as u64,
            length: slice.len() * 4,
            _allocation: PhantomData,
        }
    }
}

// A launch cannot outlive its CPU allocations, including while unwinding.
struct Synchronize<'a>(&'a CudaStream);
impl Drop for Synchronize<'_> {
    fn drop(&mut self) {
        let _ = self.0.synchronize();
    }
}

fn output_buffer(length: usize) -> Result<Vec<[f32; 4]>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(length)?;
    advise_owned(buffer.spare_capacity_mut(), false);
    // CPU first touch installs the page-table entries before GPU writes.
    buffer.resize(length, [0.; 4]);
    Ok(buffer)
}

fn render_tile(
    output: &mut [[f32; 4]],
    check: Option<&mut [[f32; 4]]>,
    mut dispatch: impl FnMut(&mut [[f32; 4]]) -> Result<()>,
) -> Result<()> {
    dispatch(output)?;
    if let Some(check) = check {
        // This compositor is deterministic. A transient bad sensor read can
        // produce perfectly finite colours, so compare every channel before
        // sharpening can spread an error. Each dispatch synchronizes separately.
        dispatch(check)?;
        ensure!(
            bytemuck::cast_slice::<_, u8>(output) == bytemuck::cast_slice::<_, u8>(check),
            "CUDA system-memory renders disagree. Retry with --backend cpu"
        );
    }
    Ok(())
}

pub(super) fn advise_owned<T>(slice: &[T], collapse: bool) {
    #[cfg(target_os = "linux")]
    {
        use std::sync::OnceLock;
        static HUGE: OnceLock<usize> = OnceLock::new();
        let huge = *HUGE.get_or_init(|| {
            std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|size| size.is_power_of_two() && *size >= 4096)
                .unwrap_or(2 * 1024 * 1024)
        });
        let start = slice.as_ptr() as usize;
        let Some(end) = start.checked_add(std::mem::size_of_val(slice)) else {
            return;
        };
        let Some(aligned_start) = start.checked_add(huge - 1).map(|p| p / huge * huge) else {
            return;
        };
        let aligned_end = end / huge * huge;
        if aligned_end <= aligned_start {
            return;
        }
        // SAFETY: only complete pages strictly within this owned allocation are
        // advised. Neither protection nor contents change; unsupported advice is
        // ignored. No process-wide or system-wide settings are modified.
        unsafe {
            libc::madvise(
                aligned_start as *mut _,
                aligned_end - aligned_start,
                libc::MADV_HUGEPAGE,
            );
            if collapse {
                libc::madvise(
                    aligned_start as *mut _,
                    aligned_end - aligned_start,
                    libc::MADV_COLLAPSE,
                );
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (slice, collapse);
}
fn compile<K: CubeKernel>(kernel: K) -> Result<(String, String, usize)> {
    let task = KernelTask::<CudaCompiler, _>::new(kernel);
    let mut options = <CudaCompiler as Compiler>::CompilationOptions::default();
    options.supports_features.fast_math = true;
    let compiled = task.compile(
        &mut CudaCompiler::default(),
        &options,
        ExecutionMode::Unchecked,
        AddressType::U32.unsigned_type(),
    )?;
    let shared = compiled
        .repr
        .as_ref()
        .context("CUDA compiler returned no representation")?
        .shared_memory_size();
    Ok((compiled.source, compiled.entrypoint_name, shared))
}

fn ptx_cache_path(arch: &str, source: &str) -> Option<std::path::PathBuf> {
    let mut hasher = Sha256::new();
    hasher.update(b"rawpuppy-ptx-v1\0");
    hasher.update(arch.as_bytes());
    hasher.update(b"\0");
    hasher.update(source.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Some(
        dirs::cache_dir()?
            .join("rawpuppy")
            .join("ptx")
            .join(format!("{hex}.ptx")),
    )
}

fn load_cached_ptx(arch: &str, source: &str) -> Option<Ptx> {
    let path = ptx_cache_path(arch, source)?;
    let text = std::fs::read_to_string(path).ok()?;
    (!text.is_empty()).then(|| Ptx::from_src(text))
}

fn store_cached_ptx(arch: &str, source: &str, ptx: &Ptx) -> Result<()> {
    let Some(path) = ptx_cache_path(arch, source) else {
        return Ok(());
    };
    let parent = path.parent().context("PTX cache directory missing")?;
    std::fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    use std::io::Write as _;
    temp.write_all(ptx.to_src().as_bytes())?;
    let _ = temp.persist(&path);
    Ok(())
}

impl SystemCuda {
    pub fn try_new() -> Result<Option<Self>> {
        let context = CudaContext::new(0)?;
        if std::mem::size_of::<usize>() != 8 {
            return Ok(None);
        }
        for attr in [
            CU_DEVICE_ATTRIBUTE_INTEGRATED,
            CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
            CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
            CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS,
        ] {
            if context.attribute(attr)? != 1 {
                return Ok(None);
            }
        }
        let stream = context.new_stream()?;
        Ok(Some(Self {
            client: CudaRuntime::client(&Default::default()),
            context,
            stream,
            function: None,
            source: None,
            lattice_advised: false,
            layer_atlas: Default::default(),
            verify_output: false,
        }))
    }

    fn function(&mut self) -> Result<CudaFunction> {
        if let Some(function) = &self.function {
            return Ok(function.clone());
        }
        let client = self.client.clone();
        let context = self.context.clone();
        // The composed Bayer compiler needs a larger stack than a caller's main thread.
        let function = std::thread::Builder::new()
            .name("cuda-system-compiler".into())
            .stack_size(32 * 1024 * 1024)
            .spawn(move || -> Result<CudaFunction> {
                let settings = KernelSettings::default().cube_dim(CubeDim::new_1d(256));
                let arg = ArrayCompilationArg { inplace: None };
                let (source, entry, shared) = compile(kernel::render::Render::<CudaRuntime>::new(
                    settings,
                    client,
                    arg.clone(),
                    arg.clone(),
                    arg.clone(),
                    arg.clone(),
                    arg.clone(),
                    arg.clone(),
                    arg.clone(),
                    arg,
                ))?;
                ensure!(
                    shared == 0,
                    "System-memory photo kernels must not use dynamic shared memory"
                );
                let major = context.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
                let minor = context.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
                let suffix = if major >= 9 { "a" } else { "" };
                let arch = format!("--gpu-architecture=sm_{major}{minor}{suffix}");
                if let Some(cached) = load_cached_ptx(&arch, &source)
                    && let Ok(module) = context.load_module(cached)
                    && let Ok(function) = module.load_function(&entry)
                {
                    return Ok(function);
                }
                let ptx = compile_ptx_with_opts(
                    &source,
                    CompileOptions {
                        options: vec![arch.clone()],
                        include_paths: vec![
                            cubecl::cuda::install::include_path().display().to_string(),
                            cubecl::cuda::install::cccl_include_path()
                                .display()
                                .to_string(),
                        ],
                        ..Default::default()
                    },
                )?;
                let _ = store_cached_ptx(&arch, &source, &ptx);
                Ok(context.load_module(ptx)?.load_function(&entry)?)
            })?
            .join()
            .map_err(|_| anyhow::anyhow!("CUDA system-memory compiler panicked"))??;
        self.function = Some(function.clone());
        Ok(function)
    }

    fn launch(&mut self, arrays: &[HostArray<'_>], work: usize) -> Result<()> {
        let function = self.function()?;
        let mut info = InfoBuilder::default();
        for array in arrays {
            info.metadata.register_array(
                array.length as u64,
                array.length as u64,
                AddressType::U32,
            );
        }
        let info = info.finish(AddressType::U32).data;
        let info_pointer = info.as_ptr() as usize as u64;
        let mut launch = self.stream.launch_builder(&function);
        for array in arrays {
            launch.arg(&array.pointer);
        }
        launch.arg(&info_pointer);
        let groups = u32::try_from(work)?.div_ceil(256);
        let gx = groups.min(65535);
        let gy = groups.div_ceil(gx);
        let guard = Synchronize(&self.stream);
        // SAFETY: try_new queried coherent host access on this exact CUDA device.
        // Typed allocations are naturally aligned, their lengths match metadata,
        // and all kernels guard grid overshoot. The stream is synchronized before
        // any borrowed allocation can be read, changed or freed, including on errors.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (gx, gy, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        self.stream.synchronize()?;
        drop(guard);
        Ok(())
    }

    pub(super) fn render(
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
        ensure!(
            image.data.len() <= u32::MAX as usize
                && image.metadata.sensor_width < i32::MAX as usize
                && image.metadata.sensor_height < i32::MAX as usize,
            "Sensor indexing exceeds this GPU kernel; use CPU"
        );
        ensure!(
            width <= u32::MAX as usize && height <= u32::MAX as usize,
            "Output dimensions exceed GPU addressing; use CPU"
        );
        let count = pixel_count(width, height, 1)?;
        let pipeline = Pipeline::compile(&image, edits)?;
        let changed = self.layer_atlas.update(layers, u32::MAX as usize * 4)?;
        if changed {
            advise_owned(self.layer_atlas.data(), true);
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
            u32::MAX as usize * 4,
        )?;
        if self.source.as_ref().is_none_or(|s| !Arc::ptr_eq(s, &image)) {
            self.source = Some(image.clone());
            advise_owned(&image.data, true);
        }
        // Keep the independent export buffer bounded even without detail tiles.
        let tile_pixels = output_tile_pixels(if self.verify_output {
            tile_bytes.min(4 * 1024 * 1024)
        } else {
            tile_bytes
        })?;
        let uses_lattice =
            edits.tone.mapper == ToneMapper::AgxSdr && pipeline.agx_formation.is_none();
        let lattice: &[f32] = if uses_lattice {
            crate::agx::lattice()
        } else {
            &[0.]
        };
        if uses_lattice && !self.lattice_advised {
            advise_owned(lattice, true);
            self.lattice_advised = true;
        }
        let mut pixels = output_buffer(count)?;
        let mut check = self
            .verify_output
            .then(|| output_buffer(count.min(tile_pixels)))
            .transpose()?;
        let atlas = std::mem::take(&mut self.layer_atlas);
        let result = (|| -> Result<()> {
            for start in (0..count).step_by(tile_pixels) {
                let tile_count = tile_pixels.min(count - start);
                ensure!(
                    tile_count <= u32::MAX as usize / 4,
                    "Output tile exceeds GPU addressing; use CPU"
                );
                output_tile_dimensions(&mut dims, width, height, start, tile_count);
                render_tile(
                    &mut pixels[start..start + tile_count],
                    check.as_mut().map(|scratch| &mut scratch[..tile_count]),
                    |output| {
                        self.launch(
                            &[
                                HostArray::read(&image.data),
                                HostArray::read(&dims),
                                HostArray::read(&params),
                                HostArray::read(atlas.data()),
                                HostArray::read(lattice),
                                HostArray::read(&layer_info),
                                HostArray::read(&index),
                                HostArray::write(output),
                            ],
                            tile_count,
                        )
                    },
                )?;
            }
            Ok(())
        })();
        self.layer_atlas = atlas;
        result?;
        Ok(Rendered {
            width,
            height,
            pixels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::render_tile;
    use cubecl::{
        Compiler, CubeTask,
        codegen::InfoBuilder,
        cuda::{CudaCompiler, CudaRuntime},
        prelude::*,
    };
    use cudarc::{
        driver::{CudaContext, LaunchConfig, PushKernelArg, sys::CUdevice_attribute::*},
        nvrtc::{CompileOptions, compile_ptx_with_opts},
    };

    #[test]
    fn only_verified_tiles_run_twice() {
        let mut output = [[0.; 4]; 7];
        let mut check = [[0.; 4]; 7];
        let mut calls = 0;
        let mut render = |pixels: &mut [[f32; 4]]| {
            calls += 1;
            pixels.fill([-0.1, 0.5, 1.3, 1.]);
            Ok(())
        };
        render_tile(&mut output, None, &mut render).unwrap();
        assert_eq!(check, [[0.; 4]; 7]);
        render_tile(&mut output, Some(&mut check), render).unwrap();
        assert_eq!(calls, 3);
        assert_eq!(output, check);
    }

    #[test]
    fn reject_a_finite_streak_in_either_pass() {
        for bad_pass in [1, 2] {
            let mut output = [[0.; 4]; 3 * 512];
            let mut check = output;
            let mut pass = 0;
            let error = render_tile(&mut output, Some(&mut check), |pixels| {
                pass += 1;
                pixels.fill([0.56, 0.44, 0.33, 1.]);
                if pass == bad_pass {
                    pixels[602..739].fill([0., 0.4, 1., 1.]);
                }
                Ok(())
            })
            .unwrap_err();
            assert!(error.to_string().contains("renders disagree"));
        }
    }

    #[cube(launch_unchecked)]
    fn probe(input: &Array<f32>, output: &mut Array<f32>) {
        let i = ABSOLUTE_POS;
        if i < input.len() {
            output[i] = input[i] * 2. + 1.;
        }
    }

    #[test]
    #[ignore = "requires CUDA coherent system-memory access"]
    fn cuda_reads_and_writes_ordinary_rust_allocations() {
        let context = CudaContext::new(0).unwrap();
        for attr in [
            CU_DEVICE_ATTRIBUTE_INTEGRATED,
            CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
            CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
            CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS,
        ] {
            assert_eq!(context.attribute(attr).unwrap(), 1);
        }
        let client = CudaRuntime::client(&Default::default());
        let settings = KernelSettings::default().cube_dim(CubeDim::new_1d(256));
        let arg = ArrayCompilationArg { inplace: None };
        let kernel = probe::Probe::<CudaRuntime>::new(settings, client, arg.clone(), arg);
        let task = KernelTask::<CudaCompiler, _>::new(kernel);
        let mut options = <CudaCompiler as Compiler>::CompilationOptions::default();
        options.supports_features.fast_math = true;
        let compiled = task
            .compile(
                &mut CudaCompiler::default(),
                &options,
                ExecutionMode::Unchecked,
                AddressType::U32.unsigned_type(),
            )
            .unwrap();
        let major = context
            .attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap();
        let minor = context
            .attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap();
        let ptx = compile_ptx_with_opts(
            &compiled.source,
            CompileOptions {
                options: vec![format!("--gpu-architecture=sm_{major}{minor}a")],
                include_paths: vec![
                    cubecl::cuda::install::include_path().display().to_string(),
                    cubecl::cuda::install::cccl_include_path()
                        .display()
                        .to_string(),
                ],
                ..Default::default()
            },
        )
        .unwrap();
        let module = context.load_module(ptx).unwrap();
        let function = module.load_function(&compiled.entrypoint_name).unwrap();
        let input = vec![0.25f32, -0.5, 0., 100.];
        let mut output = vec![0f32; input.len()];
        let mut info = InfoBuilder::default();
        for _ in 0..2 {
            info.metadata
                .register_array(input.len() as u64, input.len() as u64, AddressType::U32);
        }
        let info = info.finish(AddressType::U32).data;
        let input_pointer = input.as_ptr() as usize as u64;
        let output_pointer = output.as_mut_ptr() as usize as u64;
        let info_pointer = info.as_ptr() as usize as u64;
        let stream = context.default_stream();
        let mut launch = stream.launch_builder(&function);
        launch
            .arg(&input_pointer)
            .arg(&output_pointer)
            .arg(&info_pointer);
        // SAFETY: coherent host access was queried above. All naturally aligned
        // allocations outlive stream synchronization; the kernel bounds its index.
        unsafe {
            launch
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(output, [1.5, 0., 1., 201.]);
        assert_eq!(input, [0.25, -0.5, 0., 100.]);
    }
}

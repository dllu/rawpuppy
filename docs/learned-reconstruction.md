# AI joint demosaicing and denoising

Under **Sensor**, choose how Rawpuppy reconstructs a Bayer RAW into scene-linear camera RGB. The same selection applies to previews, analysis, generated layers and exports. Rawpuppy saves it in the photo’s XMP sidecar.

| Preset | When to use it |
| --- | --- |
| **Fast** (default) | Everyday editing and quick full-resolution exports. Uses the same nine-block model as earlier Rawpuppy releases. Existing sidecars open in Fast. |
| **Quality** | Large prints and photographs with fine repeating detail such as brickwork, wire mesh or foliage. Its 28-block model uses full-resolution context on every tile and takes longer. |
| **Direct CA** | Lettering, relief and other edges with lateral color fringing. The network estimates camera RGB from the original and aligned Bayer phases. Quality generally preserves more faint texture at high ISO. |

Direct CA fits red and blue displacement from patches across the active sensor. Enabling the CA calibration under **Lens corrections** gives that fit a starting field from the selected embedded, Lensfun or manual profile. With the calibration off, the fit starts at zero. The compositor applies distortion, framing, vignetting and any manual **Red fringe** or **Blue fringe** adjustment to the reconstructed image. [Rawpuppy native crop and measurements](2026-12-03-direct-ca.md)

Fast and Quality automatically reduce splotches in smooth skies. After blending the model’s tiles, Rawpuppy checks the result against the original sensor samples. Where those samples support a smooth gradient, it uses that gradient to correct the reconstruction. Agreement between the two sets of green samples protects faint contours, and isolated bright points retain their peaks. [Night-sky measurements](2026-11-30-smooth-sky-reconstruction.md)

For a one-off print, override the saved preset on the command line. Omit the flag to use the photo’s saved choice. A CLI override leaves the XMP untouched. For photos with AI removal or corner fills, select the preset before generating those layers. Switching presets changes their source pixels and requires regenerating the fills before export.

```sh
rawpuppy export photograph.raf print.tif --reconstruction quality
rawpuppy export photograph.raf detail.tif --reconstruction direct-ca
```

All three presets support RGGB, BGGR, GRBG and GBRG. RGB and monochrome inputs enter the color pipeline directly. X-Trans and other mosaics produce a diagnostic when opened. [Upstream preset guide and comparisons](https://github.com/dllu/demosaic/blob/7135aaab8d867e4bb7e52258f5cc334905abbc27/docs/current-model.md)

## Install once per user and machine

**Built with DINOv3.** Open a Bayer photo in a native package. First use installs Python and the device-specific compute libraries in your user cache and primes the installed presets. Allow an internet connection, several minutes and several GB of free space. The package includes uv, the restoration checkpoints, Meta’s ConvNeXt-Small backbone for Fast and Quality, and its license. No Hugging Face account or token is needed. [Backbone download, provenance and license](https://github.com/dllu/rawpuppy/releases/tag/dinov3-4210200)

For a source checkout, install uv on your PATH and open a Bayer RAW. The editor runs the checkout’s installer as needed. It retrieves the same publicly downloadable, SHA-256-verified weights. [Get uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
cargo build --release
target/release/rawpuppy edit photograph.raf
```

To prepare the runtime ahead of time, run `rawpuppy setup-reconstruction` with the packaged executable or `cargo run --release -- setup-reconstruction` in a checkout. Setup reuses the weights and compatible GPU plans. The first open after upgrading rebuilds the cached RGB with the saved edits. If you are upgrading from before the smooth-sky correction in version 1.2, regenerate removal and corner fills made with those earlier pixels before exporting.

Setup provisions a private Python 3.12 environment, verifies the restoration checkpoints and the Fast and Quality backbone, and runs inference with each preset. Fast and Direct CA ship in the source tree. Source setup retrieves Quality (126 MiB) and the backbone if they are missing. To supply a previously downloaded copy, pass `--quality-weights /path/to/quality.safetensors`. First-time GPU plan compilation can take several minutes. Editing and switching presets work offline after setup. Rerun setup after changing the GPU or driver. [Release weights](https://github.com/dllu/demosaic/releases/tag/models-1) · [License notices](../runtime/licenses)

| Device | Inference |
| --- | --- |
| NVIDIA CUDA | Setup compiles reusable TensorRT plans for Fast and Quality. Direct CA uses native PyTorch FP32. Fast uses adaptive context and large tiles when memory permits. Quality uses 512-pixel tiles with 64-pixel overlap and probes batches of four on larger devices. Setup can use smaller batches or native CUDA when needed. |
| Apple Silicon | PyTorch MPS on Metal. Fast and Quality use FP16 neural operations. Fast uses adaptive context on large frames. |
| AMD with ROCm or Intel with XPU | The installed PyTorch wheel’s native accelerator. The installer accepts uv’s `--torch-backend` argument. |
| Other Vulkan GPUs | ncnn runs the Fast and Quality networks on Vulkan. Direct CA uses CPU on these devices. Setup converts the graphs with pnnx. Physical input and output operations run on the host. |
| CPU | PyTorch FP32 inference with the selected release weights. |

Setup tests each preset on a full production tile with shadows and clipped highlights. TensorRT also processes adjacent tiles and exercises the configured batch size. If a backend fails its check, setup tries the next available backend.

If an actual photo produces invalid pixels, Rawpuppy retries the same preset. TensorRT retries on native CUDA and then CPU. Other GPU backends retry on CPU. The editor reports each retry and records the backend details in `worker.log`. To run every preset on CPU for every photo, run `rawpuppy setup-reconstruction --cpu-only`. Run setup again without the flag to recheck your accelerators.

The installer prints the backend for each preset. A cache miss also reports the preset and backend in the CLI. The Rust `--backend` option controls the downstream photo compositor.

## Hot pixels

Enable **Sensor → Correct hot pixels** to remove isolated bright specks and short clusters before demosaicing. Rawpuppy checks the capture ISO, local texture and nearby colors to distinguish defects from real highlights. The filter uses only the open photo. All three presets, Original luma and highlight recovery share the same repaired samples. For scenes with tiny unresolved lights, compare with correction off at high magnification. [Method and measurements](2026-12-26-bayer-hot-pixels.md)

## Original luma

Use **Sensor → Original luma** to bring back fine detail and grain from the Bayer samples. At **0%** (the default), Rawpuppy uses the AI reconstruction and skips the classical demosaic. At **100%**, it applies the full difference between the undenoised and AI luminance. Intermediate values mix linearly before tone mapping. The AI reconstruction supplies the color at every setting.

The first positive value prepares a single full-resolution luminance plane for the current reconstruction. Moving the slider or returning to zero reuses the prepared image. **Correct hot pixels** applies to both reconstructions. The blend is saved in XMP and works with all presets. To override it for one export, use `rawpuppy export photograph.raf print.tif --original-luma 25`. [Method and measurements](2026-12-02-original-luma.md)

## Denoising ISO

All presets use the camera ISO by default, with ISO 100 for missing metadata. In **Sensor**, enable **Override denoising ISO** and enter a positive ISO. Higher values tell the model to expect more sensor noise. Exposure and capture metadata stay intact. The editor saves the override in XMP. The CLI accepts it for one export.

```sh
rawpuppy export photograph.raf print.tif --reconstruction quality --denoise-iso 1600
```

## Shared engine and disk cache

Open each photo in its own Rawpuppy instance. Editors and CLI exports share one on-demand queue per user and release. On a Linux NVIDIA GB10 with TensorRT, up to **four different photos** can run inference at once. Additional photos wait in the queue. Each inference process keeps its last-used preset warm, and the service exits after five minutes idle. Other devices run one reconstruction at a time.

```sh
./launch.sh first.raf &
./launch.sh second.raf &
wait
```

Before admitting a GB10 photo, the worker checks available unified memory, Linux cgroup limits, sensor dimensions and outstanding requests. It budgets for the editor to read back the RGB and targets 8 GiB of system headroom. Under pressure it reduces concurrency, releases idle models if needed and reports the memory required if a single photo still cannot fit. A recoverable allocation failure gets one retry on its own. [GB10 throughput measurements](2026-11-30-parallel-reconstruction.md)

On the GB10, five minutes without inference progress triggers a Python stack dump in `stalls.log` beside `worker.log`. Only the stalled child exits. The service can retry once from the staged input if the editor is still connected. Staging and readback each have a separate five-minute timeout. [Stall investigation and recovery tests](2026-12-27-reconstruction-stalls.md)

A cache hit loads camera RGB directly in Rust, even when the worker has exited. Concurrent requests for the same uncached result share the first reconstruction.

The cache lives under `rawpuppy/corpus` in the platform cache directory. An absolute `XDG_CACHE_HOME` overrides the default. Defaults are `~/.cache` on Linux, `~/Library/Caches` on macOS and `%LOCALAPPDATA%` on Windows. Rawpuppy removes temporary sensor and RGB files after successful and failed reconstructions. Opening a Bayer photo also reclaims abandoned job data. The versioned subdirectory holds the device profiles, reusable plans, `worker.log` and completed `*.rgb` results.

Each preset retains a separate result. Direct CA also keys on the selected red and blue calibration. Their keys include the model and installed runtime, photosite values, sensor and active dimensions, CFA phase, camera gains and matrix, effective ISO, hot-pixel correction and clipping format. Upgrading the runtime can trigger a one-time reconstruction for each photo. Exposure, cropping and other later edits reuse the reconstruction. New results are written atomically with a BLAKE3 checksum. Rawpuppy evicts least-recently-used results above a shared 12 GiB budget. Removing the `*.rgb` files reclaims space and preserves the weights and compiled plans. [Fast measurements](2026-11-30-bayer-reconstruction.md) · [Quality measurements](2026-11-30-reconstruction-presets.md)

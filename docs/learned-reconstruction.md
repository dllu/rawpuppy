# Bayer reconstruction

Rawpuppy uses the Native Corpus 100k model for every Bayer preview, export, analysis and synthesized layer. It predicts scene-linear camera RGB from normalized photosites. Camera calibration, exposure, geometry, highlight recovery and display rendering follow reconstruction. Existing RGB and monochrome inputs enter the pipeline directly. The model supports RGGB, BGGR, GRBG and GBRG. X-Trans and other mosaics produce a diagnostic when opened.

## Install once per user and machine

Install uv and request access to the pinned DINOv3 ConvNeXt Small backbone. Authenticate with Hugging Face using an authorized account or supply its read token via the `HF_TOKEN` environment variable during setup. [uv installation](https://docs.astral.sh/uv/getting-started/installation/) · [DINOv3 backbone and access](https://huggingface.co/facebook/dinov3-convnext-small-pretrain-lvd1689m)

From the Rawpuppy checkout, run the following commands.

```sh
python3 tools/install_corpus.py
cargo build --release
target/release/rawpuppy edit photograph.raf
```

The installer provisions an isolated Python 3.12 environment, verifies both sets of weights, selects a device and runs a real inference probe. On NVIDIA it builds and saves TensorRT plans. First-time compilation can take several minutes. Rerun setup after updating Rawpuppy or changing the GPU or driver. Ordinary editing runs offline. The restoration checkpoint ships with Rawpuppy. The backbone is fetched from Meta's pinned release and used under the DINOv3 license. [License notices](../runtime/licenses)

| Device | Inference |
| --- | --- |
| NVIDIA CUDA | TensorRT 11 FP16 trunk and full/half DINO plans, with Triton physical kernels where available. Setup checks a smaller tile if the larger profile fails and can select native PyTorch CUDA. |
| Apple Silicon | PyTorch MPS on Metal, with FP16 neural operations and adaptive DINO previews for large frames. |
| AMD with ROCm or Intel with XPU | PyTorch's native device backend when available in the installed wheel. The installer accepts uv's `--torch-backend` argument. |
| Other hardware Vulkan GPU | ncnn runs the restoration and DINO graph on Vulkan. Conversion with pnnx happens during setup. Physical input and output operations run on the host. |
| CPU | PyTorch FP32 using the same checkpoint. |

The Rust `--backend` option selects the downstream photo compositor. The model installer independently selects the inference accelerator. The setup command prints its selection, and a reconstruction cache miss reports the backend in the CLI.

## Denoising ISO

Automatic conditioning uses the camera's recorded ISO, with ISO 100 for missing metadata. In the editor, enable **Override denoising ISO** under **Sensor** and enter a positive ISO. Higher values tell the model to expect more sensor noise. This control leaves exposure and exported capture metadata intact. The editor saves the override in the photo's XMP sidecar. A CLI override applies to that export.

```sh
rawpuppy export photograph.raf result.tif --denoise-iso 1600
```

## Shared engine and disk cache

Editors and headless exports use a single on-demand worker per user and model release. The worker keeps model weights, plans and device buffers resident between requests, serializes GPU inference and exits after five minutes of idle polling. A private loopback connection carries requests and tile progress. Bulk data uses private local files. Concurrent requests for the same uncached result share the first completed reconstruction.

The cache lives under `rawpuppy/corpus` in the platform cache directory. An absolute `XDG_CACHE_HOME` overrides the default. Defaults are `~/.cache` on Linux, `~/Library/Caches` on macOS and `%LOCALAPPDATA%` on Windows. The versioned subdirectory contains the device profile, reusable plans, `worker.log` and completed `*.rgb` entries.

The cache key covers photosite values, sensor and active dimensions, CFA phase, camera gains and matrix, effective ISO, hot-pixel correction, clipping format and installed inference profile. Post-reconstruction edits reuse the same pixels. Reopening a cached photo reads and verifies the RGB data directly in Rust. Reconstruction preserves signed and above-white predictions and records clipping from the observed CFA cells after hot-pixel correction. Completed results publish atomically and carry a BLAKE3 checksum. The worker's client trims least-recently-used RGB entries to a 12 GiB budget. Removing just the `*.rgb` files reclaims that space and keeps the runtime and compiled plans.

Older RAW sidecars open with Native Corpus. Existing generated fills that depend on a previous reconstruction need regeneration. [Hardware measurements and reference comparisons](2026-11-30-native-corpus.md)

# Fast Bayer reconstruction in the editor and exporter

Rawpuppy now develops Bayer photographs with the nine-block model now released as Fast from demosaic revision `3b2e916efab53dbc3114a978bd2e48aedd9ead83`. Its 38,434,392-byte restoration checkpoint has SHA-256 `8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d`. The frozen DINOv3 ConvNeXt Small backbone is pinned to `421020015aa4266363db803b6049a529999afb1e`. The inference package runs independently of the research checkout. [Installation and operating guide](learned-reconstruction.md)

## Timing

The following measurements used release builds, precompiled plans and separate Rawpuppy CLI processes. Every cache miss reconstructed all 11,648 × 8,736 active photosites of a GFX100S RAW. The JPEG exports then rendered a 1,024 × 768 preview. Times are seconds as reported by the CLI. Render includes cache I/O, inference on misses, and downstream photo composition.

| Machine and operation | Decode | Render | Encode | Total |
| --- | ---: | ---: | ---: | ---: |
| Linux NVIDIA GB10, new worker, DSCF0027 ISO 100 | 0.51 | 10.11 | 0.03 | 10.65 |
| GB10, resident worker, different photo DSCF3901 ISO 3200 | 0.59 | 7.54 | 0.04 | 8.17 |
| GB10, reopen DSCF0027 from disk cache | 0.49 | 0.55 | 0.04 | 1.08 |
| GB10, full-resolution 16-bit TIFF, new ISO 1600 override | 0.49 | 9.28 | 0.80 | 10.57 |
| MacBook Pro M3 Pro, new Metal worker, DSCF0027 | 0.38 | 60.83 | 0.02 | 61.23 |
| M3 Pro, reopen DSCF0027 from disk cache | 0.41 | 2.28 | 0.02 | 2.71 |

The TIFF retained the original capture ISO 100. Simultaneous Linux processes requesting the same uncached ISO produced identical decoded JPEG pixels and one inference request. An X11 editor opened a copy of the GFX RAW and presented a completed frame through its normal preview path. The final installer selected TensorRT on the GB10 and MPS on the M3 Pro. The 12 GiB RGB cache budget applies separately from the installed environment and reusable plans.

## Numerical checks

The upstream reference used a 259 × 351 GRBG image, NumPy PCG64 seed 123, uniform samples in [0, 0.4), white balance [2, 1, 1.5], an identity camera matrix, and ISO 100 and 6400. Both implementations used the same tile dimensions, nominal noise coefficients and residual-grain and flat-field corrections. Each comparison covers all 272,727 camera-RGB channel values per ISO.

| Runtime | Reference | Mean absolute error, ISO 100 / 6400 | Largest absolute error |
| --- | --- | --- | ---: |
| GB10 TensorRT, 1472-pixel tiles | Upstream TensorRT FP16 | 0 / 0 | 0 |
| Linux CPU, 352-pixel tiles | Upstream PyTorch FP32 | 0 / 0 | 0 |
| M3 Pro Metal, 352-pixel tiles | Upstream PyTorch FP32 | 0.00003563 / 0.00003283 | 0.00038595 |
| ncnn Vulkan, 512-pixel tiles | Upstream PyTorch FP32 | 0.00001645 / 0.00001526 | 0.00039107 |

Vulkan ran on the GB10 with CUDA hidden. ROCm, Intel XPU, AMD/Intel Vulkan drivers and Windows hardware remain unmeasured. Apple Silicon used 768-pixel tiles with adaptive context for the full photograph. NVIDIA used the upstream 1472-pixel TensorRT profile.

The real-model Rust integration test covers all four Bayer patterns, odd active-area offsets, hot-pixel handling, clipping provenance, ISO changes and exact cache reuse. The normal Rust suite covers compatibility with older sidecars, rejection of other CFA layouts, corrupt cache entries and source revision changes for generated layers. GPU composition, HDR and the 100,003-pixel-wide render fixture also passed on Linux.

```sh
cargo test --locked
cargo test --locked --example raw_color_fixture
cargo test --locked --test sensor_cleanup -- --ignored --nocapture
```

The Native learning workflow can run the installed-model check on Linux, macOS and Windows through its `verify_corpus` dispatch input, using an authorized `CORPUS_HF_TOKEN` repository secret.

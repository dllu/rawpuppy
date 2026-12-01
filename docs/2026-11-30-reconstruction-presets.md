# Fast and Quality Bayer reconstruction

Rawpuppy follows the Fast and Quality checkpoints in the upstream `models-1` release. Fast uses the same weights as the previous Rawpuppy release. Quality uses its own 28-block restoration network, full-resolution DINO context on every tile, 64 pixels of overlap and the release’s window for blending predictions. The shared worker selects one model at a time. Each preset has a separate disk cache entry for the same photo and ISO. [Usage and installation](learned-reconstruction.md) · [Upstream release](https://github.com/dllu/demosaic/releases/tag/models-1)

## Full-photo timings

Separate release-mode CLI processes opened Fujifilm GFX 100S RAWs and reconstructed all 11,648 × 8,736 active photosites before exporting 1,200 × 900 JPEGs. GPU plans were already compiled. Linux totals below are wall times. macOS totals sum the CLI’s decode, render and encode measurements.

| Machine and operation | Time |
| --- | ---: |
| NVIDIA GB10, Fast, new worker, DSCF0027 ISO 100 | 11.79 s |
| NVIDIA GB10, Fast, resident worker, different uncached photo (DSCF3901 ISO 3200) | 8.42 s |
| NVIDIA GB10, switch to Quality, DSCF0027 cache miss | 19.77 s |
| NVIDIA GB10, reopen cached Quality from another process | 1.17 s |
| MacBook Pro M3 Pro, Quality, new Metal worker, DSCF0027 | 161.11 s |
| MacBook Pro M3 Pro, reopen cached Quality from another process | 2.88 s |

The GB10 selected TensorRT with batches of four 512-pixel tiles for Quality. Cached JPEG exports matched the original renders pixel-for-pixel on both machines. A Quality print export on Linux produced an 11,648 × 8,736 TIFF with 16 bits per channel and retained the capture ISO of 100. The CLI also reproduced a Quality sidecar’s output with an explicit Quality override. A Fast override changed the pixels and preserved the original XMP bytes. In the native Linux editor, selecting Quality under Sensor autosaved the preset to XMP, and Undo restored Fast.

A separate 1,800 × 1,800 Metal test took 4.73 s with single tiles (1.41 GiB driver allocation) and 4.55 s with four tiles (3.50 GiB). Rawpuppy uses single tiles on Metal to leave more unified memory for full-resolution frames and other open photos.

## Reference comparisons

The Quality reference came from upstream revision `1ac83215dc33d000262b7e9347757d62037a4d52`. A 993 × 527 GRBG fixture exercised overlapping tiles, odd dimensions, a four-tile TensorRT batch and the final two-tile batch. NumPy PCG64 seed 57 generated uniform photosite values from −0.01 to 0.81. The camera gains were [2.0, 1.0, 1.4], with a nonidentity camera matrix and ISO 1600. Each comparison covers all 1,569,933 camera-RGB values before rendering.

| Rawpuppy Quality backend | Mean absolute error against upstream CPU FP32 | Maximum absolute error |
| --- | ---: | ---: |
| PyTorch CPU | 0 | 0 |
| GB10 TensorRT | 0.00016104 | 0.00226700 |
| M3 Pro Metal | 0.00006570 | 0.00082064 |
| ncnn Vulkan on GB10 | 0.00000858 | 0.00015312 |

Fast on TensorRT reproduced the earlier upstream reference exactly at ISO 100 and 6400. The installed-model Rust tests on both machines switch presets on the same Bayer source, check Quality against upstream camera-RGB samples and check exact cached output when switching back. AMD, Intel and Windows hardware were not independently benchmarked for this release. [Fast reference fixture](2026-11-30-bayer-reconstruction.md)

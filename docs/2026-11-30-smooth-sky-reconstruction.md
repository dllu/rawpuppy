# Smooth skies in Fast and Quality

Both Bayer presets now apply the smooth-region correction from Demosaic 0.2.1 after tile blending and before color processing. It uses the original photosites and the selected denoising ISO to test local gradients across windows of 32 to 512 pixels. Where the two green phases trace a faint contour, the correction can adjust the local brightness while retaining the model’s detail. A four-pixel taper protects exceptional samples such as isolated lights. Rawpuppy fits overlapping regions on memory-constrained devices and applies the result in strips. [Upstream implementation](https://github.com/dllu/demosaic/blob/a19fd2d1958383702694c4129b515e2197798cf2/src/demosaic/flat_shading.py)

## Guangzhou night sky

We exported the same 102 MP Fujifilm GFX 100S frame, DSCF5964, before and after the change on a GB10 using TensorRT. Each pair used the same model weights, denoising ISO and saved edits. We measured scene-linear camera green before rendering, on a scale of 0–65,535. The sky measurement is the mean of four 512 × 512 patches. Each value is the RMS difference from a Gaussian average with a 12-pixel standard deviation, excluding 24 pixels at each border. The tower measurement uses the physical green sites in a separate 96 × 96 patch beside the façade. Those sites averaged **326.48** in Rawpuppy’s decoded RAW. [Upstream crops and visual comparisons](https://github.com/dllu/demosaic/tree/a19fd2d1958383702694c4129b515e2197798cf2/docs/comparisons/smooth-sky)

| Preset and denoising ISO | Sky RMS before | Sky RMS after | Tower patch before | Tower patch after |
| --- | ---: | ---: | ---: | ---: |
| Fast, capture ISO 2500 | 0.518 | 0.020 | 296.39 | 324.70 |
| Quality, override ISO 700 | 0.741 | 0.050 | 326.72 | 326.31 |

We also measured contrast along the faint helipad rim, using agreement between the two green phases as the reference. A response near 1 means the reconstruction retained the measured contrast in that band. Quality changed from 0.998 to 0.995. Fast changed from 0.503 to 0.501, so Quality still resolves more of the rim in this exposure. [Rim measurement method](https://github.com/dllu/demosaic/tree/a19fd2d1958383702694c4129b515e2197798cf2/docs/comparisons/guangzhou-ifc)

## Verification

Both presets exported the full Bayer frame on Linux with TensorRT and on a MacBook Pro M3 Pro with Metal. Separate Linux processes reopened each corrected reconstruction from disk and produced pixel-identical JPEGs. Both presets also passed an ncnn Vulkan smoke test on the GB10.

On a 2,187 × 539 synthetic sky with a known gradient, an injected brightness step and an isolated light, the correction matched the upstream implementation pixel-for-pixel on CPU and CUDA. The largest difference on Metal was 7.5 × 10⁻⁹ in normalized camera RGB. Regression tests cover all four Bayer layouts, faint wires, point lights, odd active-area offsets and seams between processing regions. [Upgrade and usage](learned-reconstruction.md)

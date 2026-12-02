# Original sensor luminance

The Sensor slider mixes undenoised Bayer luminance into the Fast or Quality reconstruction. With the slider at zero, old recipes retain their pixels, synthesis hashes and AI disk-cache entries.

## Reconstruction

Work in as-shot white-balanced camera units. Retain measured green at both green phases. At each red or blue site, estimate green from its four green neighbors. A binomial 3×3 guide supplies a bounded brightness-ratio correction for each estimate. One-sided gradients compare photosites of the same color, and the smoother axis gets more weight. Only the guide is low-pass filtered. Signed samples and highlights above nominal sensor white survive interpolation. This is an independent adaptation of the low-pass ratio interpolation described by Luis Sanz Rodríguez. [RCD algorithm overview](https://github.com/LuisSR/RCD-Demosaicing#brief-overview)

Estimate missing red-minus-green and blue-minus-green differences along Bayer rows, columns or diagonals. Project those differences and the reconstructed green directly onto the camera's as-shot CIE Y coefficients. Tiles reflect at the active-image boundary and read a four-pixel halo from neighboring tiles. Hot-pixel correction, when enabled, samples the same sensor neighbors as the AI path.

The resident image stores one additional float per sensor pixel, holding classical Y minus AI Y. The compositor samples that difference at the green channel's geometric position. It scales the result for the blend, exposure, vignetting and neutral calibration gain, then adds it equally to the three linear working-color channels before tone mapping. Sampling the difference once also keeps the grain neutral when lateral chromatic aberration correction displaces red and blue. Highlight recovery and AgX highlight confidence keep their original camera clipping evidence.

## Verification

A 720 × 512 native-resolution crop from a 101.8 MP GFX100S RAW at ISO 3200 was exported as float EXR with camera white balance, linear tone mapping and Fast reconstruction. Across the crop, the RMS luminance change from 0% to 100% was 0.0954 in scene-linear units. The maximum change in either R−G or B−G was 3.0 × 10⁻⁷. The 25% export matched a quarter interpolation between the endpoints within 3.0 × 10⁻⁷ per channel. At 100%, the Fast and Quality exports agreed in luminance within 6.9 × 10⁻⁷. CUDA and Vulkan exports at 100% each differed from the CPU by less than 4 × 10⁻⁷ per channel on average.

With the AI RGB in the disk cache and eight CPU threads on the GB10, the CLI reported 0.25 s to prepare and render the crop at 0% and 0.73 s at 100%. Both runs loaded the full-resolution sensor image. In an open editor, subsequent blend changes reuse the luminance plane and update only the compositor parameters.

A native editor slider drag saved the displayed 41.5% blend in the photo’s XMP. Tests cover all four Bayer layouts, signed shadows and HDR highlights, tile boundaries, odd active-area offsets, hot pixels, XMP compatibility, and cache reuse when changing the slider through zero.

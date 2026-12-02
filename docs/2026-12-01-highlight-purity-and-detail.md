# Highlight purity and adjustable detail

AgX now has a highlight purity control. For bright, chromatic pixels, it
evaluates the selected AgX transform a second time with the strongest scene
channel placed one stop above the pivot. Matching the peak of that result to
the ordinary AgX output gives a color reference even when the ordinary output
has approached white. The amount interpolates between the two in linear RGB.
The default is zero. Both the sampled lattice and the adjustable AgX curve
support the control on CPU and GPU.

The Detail panel adds a Gaussian sharpening radius in full-resolution pixels.
The filter uses neighboring log luminances, a noise threshold and a local
overshoot limit that tightens at high-contrast edges. Local contrast now uses
the difference between fine and broad edge-aware averages. The old clamp to
the innermost 3×3 neighborhood prevented broad surfaces from gaining much
contrast, even at maximum strength. Old sidecars retain the fixed-radius
filter until the user edits a detail control. [Control ranges and usage](detail-and-direct-controls.md)

## Aurora lettering

We exported the 7,240 × 5,217 DSC00190 Sony ARW with its saved Rawpuppy recipe
at +3.31 EV. The comparison changes only highlight purity, from zero to 0.70.
In the 432 × 248 crop starting at (566, 4800), 13,938 baseline pixels had
8-bit sRGB red above 245 and both other channels above 190. Their median
changed from (255, 238, 237) to (255, 106, 116). At 0.95, parts of the
lettering merged into solid red.

## London elevator and façade

We exported the 10,542 × 7,957 DSCF0027 RAF at its saved +2.93 EV, with its
Quality reconstruction. The trial used highlight purity 0.85, sharpening
amount 1.6, radius 1.4 px and local contrast 0.75. The saved edit used
fixed-radius sharpening at 1.0 and local contrast at 0.68. A second version
adds +10° red reverse rotation under AgX primaries to bring the warm elevator
paint closer to the darktable reference.

Each row below is a 432 × 248 crop at native resolution. The value is the RMS
difference between 8-bit encoded luma and a Gaussian average with sigma 1.5 px,
excluding 12 pixels at each border. It measures fine contrast, including noise.
The darktable export has different framing, exposure and processing. We matched
the architectural features locally for the visual comparison. The Rawpuppy
columns share the same pixel coordinates and the trial column uses the original
red primary settings.

| Crop | Rawpuppy origin | Saved Rawpuppy | Trial | darktable reference |
| --- | --- | ---: | ---: | ---: |
| Window frame and stone | (5030, 3900) | 3.792 | 4.385 | 5.329 |
| Shop window and tile | (4680, 6810) | 5.985 | 7.728 | 10.252 |
| Night sky | (9300, 1640) | 0.342 | 0.348 | 1.170 |

The original sidecars produced identical decoded JPEG pixels before and after
the implementation change on both photographs. All 204 enabled library and
integration tests passed on Linux, along with the CUDA composition and Vulkan
and CUDA spatial-detail checks. In 16-bit TIFF exports of the elevator crop,
99% of RGB channel differences from CPU were at most 3 codes on CUDA and 6 on
Vulkan with both AgX transforms. The largest differences were 313 and 406 codes
respectively. The synthetic step, smooth texture and tiled viewport tests also
cover halo suppression, radius response and seams.

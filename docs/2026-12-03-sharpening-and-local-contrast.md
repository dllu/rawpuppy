# Sharpening and local contrast on the Union Pacific 4014 sign

DSCF3689’s Rawpuppy recipe specified radius 3.05 px, amount 4 and zero local
contrast. The adjustable sharpening filter rejected dissimilar neighbors when
building its blur. It then limited the change to extrema in the immediate
neighborhood, with additional attenuation on strong edges. This prevented
many of the sign’s bright peaks and dark troughs from responding to Amount.

Sharpening now subtracts a Gaussian blur in CIE lightness, soft-thresholds
that signed residual in L* units and multiplies it by Amount. The final RGB
gain preserves chromaticity. Negative and HDR lightness excursions survive
the filter. A zoomed view above 100% samples the filtered native pixel grid.

Local contrast has a separate subsection with two processing modes. The local
Laplacian filter interpolates remapped pyramid bands by lightness at each
scale. Its coarsest grid spacing reaches 128 native pixels to keep viewport
and strip rendering bounded. The bilateral grid accumulates spatial and
lightness moments, then adds or subtracts an edge-weighted residual. Grids
are registered to the image origin. See the [controls guide](detail-and-direct-controls.md).

## Verification

Rendered 16-bit sRGB TIFFs of a 1433 × 1284 crop using the photo’s recipe
with only the crop and detail settings varied. The 140 × 108 sign patch starts
at (838, 324) within that crop. An independent calculation decoded the
sharpening-off TIFF to linear sRGB, computed L*, and applied a Gaussian with
sigma 3.05 and support ±8 pixels. The comparison used threshold 0.5 L*,
amount 4, and the 5,125 patch pixels with expected changes above 2 L* and all
corrected output channels between 0.002 and 0.998 in encoded sRGB.

| Sign edge measurement | Previous | Corrected |
| --- | ---: | ---: |
| Median absolute lightness change | 0.30 L* | 12.32 L* |
| Median absolute error against the Gaussian calculation | 11.87 L* | 0.002 L* |
| Fraction changing less than 0.1 L* | 46.0% | 0.0% |

The same crop provided the input lightness for the installed darktable CPU
local contrast filters. At 125% detail the median absolute difference in the
unclipped crop interior was 0.78 L* for local Laplacian (shadows and
highlights 1×, mid-tone range 0.5), and 0.10 L* for bilateral grid (coarseness
50, contrast 20). The spatial scales and lightness interpolation account for
some differences between the independent implementations.

The full saved recipe exported at 11,509 × 8,554 on CUDA. Regression tests
exercise the analytic step response, threshold, tone selection, grid size,
signed detail, transparency, HDR, magnification and overlapping tiles. The
native CUDA and Vulkan detail comparisons also passed on this workstation.

# Color inspection and pixel zoom

Select **Vectorscope** beside **Histogram** to inspect the visible preview. Neutral
pixels fall in the center. The six labeled targets mark the sRGB primaries and
secondaries, and a brighter trace means more samples at that chroma. The scope
uses full-range BT.709 Cb and Cr computed from SDR-encoded sRGB and skips
transparent gaps.

In **Pan**, the bottom bar shows the two linear RGB triplets for the preview
pixel under the pointer. **Raw RGB** samples the reconstructed source before
exposure, calibration, and tone mapping. **Post RGB** is the final processed
pixel in linear sRGB, including retouch, synthesis, and detail adjustments.
Values retain negatives and values above reference white. A generated pixel
outside the source footprint has a post value and a dash for raw.

The **Warnings** menu has three independent switches. In the table below,
higher rows take priority when warnings overlap.

| Warning | Color | Meaning |
| --- | --- | --- |
| Sensor clipping | Orange | An integer RAW channel reached the camera clipping threshold. The original clipping flags survive demosaicing and highlight recovery. |
| Out of gamut | Magenta | A processed channel falls outside the SDR 0–1 interval in the selected export color space. |
| Output clipping | Red or blue | A processed channel reaches the white or black limit in that space. Red takes priority if both limits are reached. |

Above 400% physical magnification, the editor renders whole output pixels and
magnifies them with nearest-neighbor sampling. Select **800% · Inspect pixels**
in the Navigator zoom menu to jump directly there. Crop and perspective tools
use the uncropped canvas grid.

A native Wayland session verified both scopes, the live readout, the output
clipping overlay, and the 800% zoom preset. The packaged Bayer DNG also
produced live reconstructed source values and a negative postprocessed blue
channel before display conversion. In an 800% screenshot, all 1,313
horizontal and 1,123 vertical color transitions measured across a window-detail
patch fell on the corresponding eight-screen-pixel grid.

The Vulkan HDR readback test also verified constant texel values across a
magnified pixel and linear filtering on a separate cropped preview.

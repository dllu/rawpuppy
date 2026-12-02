# Grid selection, zoom and capture information

The canvas Grid menu uses a submenu for guide selection. Selecting a guide
also makes it visible. The fine grid follows the crop origin in both the
normal view and the crop tool. Its square cells span powers of two in output
pixels. A new subdivision appears when the smaller cells can span at least
12 screen points. Only visible minor lines are drawn.

Before compares tones using the active reconstruction preset, hot-pixel
setting and denoising ISO. Switching views reuses the prepared sensor pixels.
The reconstruction indicator starts after both disk-cache checks miss.

The sidebar shows the lens model, aperture, exposure time and capture ISO
when available. JPEG, PNG and TIFF files with photographic EXIF also show
the recorded camera model.

## Verification

In the native editor, a 101.8 MP GFX 100S RAF displayed GF20-35mmF4 R WR,
f/5.6, 7.5 s and ISO 100. With Quality reconstruction and hot-pixel correction
enabled, a file-open trace recorded zero reconstruction file opens across a
round trip through Before. Selecting Architecture by pointer enabled the grid.
At 100% zoom the fine grid showed 38 vertical lines spaced 16 pixels apart
across a 600-pixel sample.

# Resized exports and safe closing

The arrow beside **Export** and the **Output & display** section share a
color selector and an optional long-edge limit. The readout follows the
current crop, including portrait crops and crops smaller than the limit.
The session starts at full size. Turning the limit on suggests 1800 px.
The save dialog captures the size, color, source and recipe together and
suggests a suffix such as `-1200px.jpg` for a limited export. These settings
stay out of undo history and XMP.

## Image quality and cost

The old `--max-edge` path sampled once per output pixel. On a 960 × 600
test image with alternating colored lines, reducing to 320 × 200 still
produced full-amplitude stripes. Both CLI and editor now render the
edited photograph at the native crop resolution in horizontal strips,
including synthesis and detail. A separable raised cosine averages
display-linear RGB with premultiplied alpha. The weights reach zero one
output pixel from the center. Renormalizing at the crop boundary and
returning to straight alpha after both axes protects color at transparent
edges. The same test now measures 127–128 in every interior channel on
an 8-bit linear scale. CPU and software Vulkan outputs matched exactly
in a 16-bit linear PNG comparison.

Each strip holds at most 64 MiB of full-resolution RGBA or one very wide
row. The filter carries two partial rows across strips. The final output
and the renderer’s own working memory are separate. Tests cover a
100,003-pixel row, a sharp edge on a strip boundary, fractional reductions
against direct 2-D convolution, signed HDR, partial coverage and reductions
to one pixel. Full-size exports and interactive previews retain their
existing sampling paths.

Rendering all source pixels costs more than a sparse preview. With the
GFX 100S London fixture and its saved perspective, crop and sharpening,
a 1200 × 1044 PNG took 12.90 s to render on three CPU workers with the
reconstruction cached. Peak process RSS was 1.67 GiB. Two runs produced
identical decoded pixels. ExifTool confirmed the new dimensions in both
PNG and EXIF, the camera and lens tags, and the sRGB profile. The RAW and
sidecar hashes were unchanged.

## Closing the editor

Closing now waits for an active export to finish. **Keep editing** cancels
the close request and lets the export continue. A failed export leaves the
editor open. Closing or changing photos also waits for an outstanding
sidecar write even if an undo has restored the last acknowledged recipe.
Tests exercise either completion order and check that the final sidecar
snapshot reflects the undo.

## Native check

In a private X11 window, I set the long edge to 640 px and selected
Display P3 using the toolbar. A test replacement for the Zenity chooser
recorded the suggested filename `London-640px.jpg` and returned a PNG
destination. I sent a window close request during rendering. The editor
displayed the progress dialog, wrote a 640 × 557 PNG with Display P3
primaries and matching EXIF dimensions, then exited normally. The input
JPEG remained byte-identical and there was no new sidecar.

The system X11 test required clearing the Sway-specific library path for
the test process. Mixing Sway’s libxkbcommon with the system
libxkbcommon-x11 crashed both the baseline and the updated binary during
keyboard initialization. The native SDR and HDR fallback probes passed
with the matching system libraries.

# Rawpuppy

**Built with DINOv3**

A minimal, opinionated, non-destructive RAW photo editor in Rust. One photo,
a fixed processing order, and edits saved automatically as `photo.raf.rawpuppy.xmp` independently
of other editors. Development is ongoing; current capabilities and remaining
requirements are recorded in [docs](docs).
JPEG is the default export. JPEG, PNG and TIFF preserve photographic EXIF metadata.
The CLI `save` command requires the `.rawpuppy.xmp` suffix for its output.

![Rawpuppy editing a 101.8 MP GFX photograph of The Standard, London, with exposure and color calibration controls](docs/images/editor-colour.jpg)

The Standard, London — DSCF0027, Fujifilm GFX 100S. Both images are 1200-pixel-wide
exports from the same RAW: a linear SDR preview before editing, and automatic
two-axis perspective correction, a gap-free crop, exposure, color calibration and AgX tone mapping after.
The camera calibration and embedded lens corrections are applied in both.
Color calibration supports an illuminant color picker, temperature controls,
and estimation from the whole image or a drawn neutral box.

| Before | After |
| --- | --- |
| ![Before: converging architecture and a linear SDR preview](docs/images/standard-london-before.jpg) | ![After: corrected vertical and horizontal perspective, adjusted color and AgX tone mapping](docs/images/standard-london-after.jpg) |

<details>
<summary>Crop and perspective tools</summary>

![Straighten mode with a level line and composition guides](docs/images/editor-straighten.jpg)

![Crop mode showing the projected image, crop handles, and composition guides](docs/images/editor-crop.png)

</details>

Download a native Linux or Windows package for x86_64 or arm64, or the Apple
Silicon Mac disk image. Extract the archive or drag the Mac app into Applications.
Open a Bayer RAW to start editing. The package includes the model weights. First use downloads the accelerator runtime and prepares the reconstruction models.
[Download Rawpuppy 0.1.4](https://github.com/dllu/rawpuppy/releases/tag/v0.1.4) · [Package instructions](docs/distribution.md)

Building from source requires a recent stable Rust toolchain and Little CMS 2 development libraries
(`liblcms2-dev` on Debian/Ubuntu; `brew install little-cms2` on macOS).
Linux X11 windows also require `libxkbcommon-x11-0` at runtime.

Bayer RAW editing uses AI joint demosaicing and denoising. **Fast** is the default.
Choose **Quality** under **Sensor** for fine texture at high ISO. Source builds also offer **Direct CA** for sharper edges with lateral color fringing. [Native crop comparison](docs/2026-12-03-direct-ca.md)
On a GB10, open each photo in its own editor window or launch multiple exports.
They share a memory-aware queue for up to four parallel reconstructions.
For a source build, install uv. Opening a Bayer RAW runs setup when the reconstruction runtime is missing or needs an upgrade. To prepare it ahead of time, run `cargo run --release -- setup-reconstruction`.
[Model setup and device support](docs/learned-reconstruction.md)

```sh
cargo build --release
cargo run --release
cargo run --release -- edit photo.raf
cargo run --release -- inspect photo.raf
cargo run --release -- perspective photo.raf --output corrected.png
cargo run --release -- export photo.raf print.tif --reconstruction quality
cargo run --release -- export photo.raf detail.tif --reconstruction direct-ca
cargo run --release -- export photo.raf preview.jpg --max-edge 1800 --exposure 1
cargo run --release -- recipe > edits.json
cargo run --release -- save edits.json photo.raf.rawpuppy.xmp
cargo test
```

To also build AI removal, corner filling and SAM 3 architectural masks, enable all features.

```sh
# First configure matching LibTorch 2.13; see the setup links below.
cargo build --release --all-features
cargo run --release --all-features -- edit photo.raf
```

These additional tools use [Moebius](docs/moebius.md) and [SAM 3](docs/perspective-correction.md#optional-sam-3).

PNG and TIFF export at 16 bits. JPEG exports at 8 bits, with automatic dithering
for smooth gradients in sRGB. `--color-space` selects sRGB,
Display P3, Adobe RGB, Rec.2020, or linear sRGB, with embedded ICC profiles.
TIFF automatically uses BigTIFF when its size requires 64-bit offsets.
EXR stores floating-point linear sRGB with explicit primaries
(`--color-space linear-srgb`); tagged HDR input chromaticities are respected.
Use `--overwrite` to replace an existing export. Originals are never overwritten
by export; the CLI defaults to eight CPU workers to share the workstation.
Photo compute automatically tries CUDA, then native Vulkan/Metal, then CPU when
unavailable; no backend flag is needed. CUDA is included in the default build and
loaded at runtime, so building does not require a CUDA SDK. Using CUDA requires
the NVIDIA driver and CUDA toolkit (NVRTC and headers); set `CUDA_PATH` for a
nonstandard toolkit location. `--backend auto|cpu|cuda|vulkan|metal` overrides
automatic selection. Auto also selects CPU for unsupported sources or device
limits; GPU sources stay resident between
edits. `cargo build --no-default-features` omits photo compute acceleration;
add `--features gpu` for Vulkan/Metal without CUDA.
Eligible coherent CUDA devices share the existing sensor/output allocations;
[system-memory.md](docs/system-memory.md) describes selection and GB10 measurements.

In the editor, drop a photo to open it. Scroll over the photo to zoom at the
pointer, drag to pan, press `F` to fit, `1` for actual pixels, and `B` to compare.
The sidebar follows processing order from **Sensor** to **Output & display**.
Click a module to open or close it. Double-click a slider track or label to reset it.
Click the arrow beside **Export** to choose the color space or **Limit long edge**.
The size follows the crop and never enlarges it. Reduced exports filter the full-resolution
edit in linear light. Full size is the default. Exports run in the background, and closing
the editor waits for the file to finish. Press `Esc` to cancel supported tasks.
Hover in **Pan** to read source and processed RGB in the bottom bar. Switch the
sidebar between **Histogram** and **Vectorscope**, or open **Warnings** for
sensor clipping, output clipping, and export-gamut overlays. Above 400% the
preview shows individual output pixels as squares. The **Navigator** zoom menu
includes **800% · Inspect pixels**. Edits save automatically. `Ctrl/Cmd S` flushes immediately. Undo with
`Ctrl/Cmd Z`. Clone/heal uses Alt-click to choose a source. A custom monitor ICC
can be selected in the editor or passed with `edit --display-profile monitor.icc`.
Automatic display selection and platform policies are described in [display color](docs/display-color.md).
`edit photo.exr --hdr` requests native HDR preview with automatic SDR fallback;
see [HDR presentation](docs/hdr-presentation.md) for signal and platform limits.
New RAW documents use embedded distortion, CA and vignetting corrections, with
Lensfun fallback for each missing component. Profile selection, manual coefficients
and redistribution terms are covered in [lens correction](docs/lens-correction.md).
**Crop & geometry** offers automatic perspective correction, editable guides (`P`),
and draggable crop edges (`C`). Crop fits the corrected image and allows a small
margin for later fills. The automatic crop can fit the largest gap-free area or
the selected aspect ratio. Draw a horizontal or vertical line with **Straighten** (`S`)
to level a photo, or adjust rotation in 0.1° steps. Toggle the grid independently with `G`.
Draw a graduated filter directly on the image under **Light**. Use **Highlight purity** under AgX for neon and bright colored lights.
**Detail** has separate controls for unsharp masking and local contrast, with local Laplacian and bilateral grid modes. Detailed geometry controls live under **Advanced geometry**.
See [perspective and crop](docs/perspective-correction.md) and [direct controls and detail](docs/detail-and-direct-controls.md).
**Preferences…** controls text size and the wider sidebar. New photos start with
+0.7 EV, subtle saturation and sharpening; **Save as default** in supported modules
updates the editor's [TOML preferences](docs/preferences.md).

The optional `moebius` feature adds native AI removal and corner filling, saved as
non-destructive layers. See [runtime setup](docs/moebius.md) and [model evaluation](docs/inpainting-research.md).
Bayer denoising uses camera ISO by default. Enable **Override denoising ISO** under **Sensor**
or pass `export --denoise-iso 1600` to change the model’s noise assumption.

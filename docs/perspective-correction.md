# Perspective guides and crop

**Auto vertical** fits pitch and roll to vertical edges. **Auto horizontal**
fits yaw and roll to a single family of parallel horizontal edges. Each keeps
the other camera angle at its current setting. **Auto both** fits pitch, yaw
and roll jointly to both families. All three share the **Rotation** slider.
Detection and fitting run on the photo worker.
Correction and an optional automatic crop form one undoable geometry change.
Insufficient evidence leaves the correction unchanged and exposes the detected
lines for review and manual editing.
The Rawpuppy XMP stores the pose and crop. The **After perspective** setting
is in **Crop**. It can keep the current framing, fit the largest gap-free area,
or fit the selected aspect. Each fit writes the same crop rectangle and aspect
lock as the corresponding Crop button. A full-frame crop follows the corrected
footprint when applying perspective or adjusting the geometry and lens controls.
Its bounds include the curved lens-corrected sensor edges. An explicit crop
keeps its framing.

## On-image controls

Select **Guides** above the photograph or press `P` to draw on the image.
Open **Perspective** under **Crop & geometry** for detection and fitting controls.
**Find guides** detects features for review. The automatic correction buttons also
expose the features used by their fit.
Blue segments represent vertical features, amber represents horizontal features,
and gray segments are excluded. Choose **Draw vertical** or **Draw horizontal**,
then drag on the image to add a segment. Click a line to select it, drag an
endpoint to adjust its extent, or drag its body to move it. **Use line** and the
axis buttons change its role. Right-click a line, press Delete on a selection,
or use **Remove selected line** to remove it. While editing guides, the three
buttons read **Apply vertical**, **Apply horizontal** and **Apply both**. Each
fits the enabled guides on its requested axes. Two separated segments per
requested axis suffice.
Automatic detection keeps its stricter four-line consensus requirements.

Select **Crop** or press `C` to see the full corrected image, including parts
that project outside the original frame. Drag a handle to resize or drag inside
to move the crop. Crop offers 5% of extra space on each side for framing with
transparent pixels, which can later be filled with the AI tools. **Reset crop**
returns to the corrected image bounds and clears the aspect lock.

Aspect presets include 2:1 and 65:24 XPan. **Swap width / height** switches
orientation. The aspect refers to physical output pixels. Grid guides follow
the crop, with an optional fine grid. **Done** or Escape returns to the cropped
photo. Handle drags, guide edits and aspect changes are undoable and saved in
the sidecar.

**Fit largest area** and **Fit aspect** search the full corrected image for a
gap-free crop. The search checks corners and centers on a conservative
384×384 coverage grid, including active lens correction and chromatic
aberration. Fixed ratios are retained exactly. The work and memory are
independent of RAW resolution. Generated corner fills do not affect the search.

The main camera inputs are focal length and physical sensor width/height.
**Lens corrections** includes the manual distortion and fringe adjustments.
**Straighten & rotate** controls roll. **Advanced geometry** provides pitch,
yaw, field of view and scale. Use **Crop** to move the frame. Older sidecars
retain their saved canvas translation.

## CLI and detector

```sh
rawpuppy perspective photo.raf --output corrected.png
rawpuppy perspective photo.raf --mode horizontal --output horizontal.png
rawpuppy perspective photo.raf --mode both --save-edits
rawpuppy perspective photo.raf --mask-provider classical
```

The CLI prints a JSON report with accepted segments, vanishing directions,
residual, rejection reason and proposed geometry. A declined correction returns
an error and writes neither edits nor an export. Exports default to a 1440-pixel
maximum edge; `--max-edge` controls output size. Analysis remains a bounded
preview regardless of the original's resolution.

The independent Rust detector uses four scene-linear samples per analysis pixel,
then normalizes exposure before tone mapping. Existing exposure, colour looks,
perspective, crop, retouch and generated layers do not influence its evidence.
It verifies continuous subpixel Scharr
edge support, fits the entire segment, rejects residual bow, follows the edge
beyond its endpoints to reject quantized arc tangents, and suppresses duplicate
edges. Collinear interrupted window/masonry fragments supply long baselines.
Deterministic robust consensus requires at least four agreeing edges,
spatial separation, adequate support and no comparably supported competing
direction. Apparent verticals converging inside the image, extreme poses and
inconsistent corrected lines cause abstention. Masks select photographic edges;
mask boundaries never supply line evidence.

Vanishing points initialize the camera orientation and can lie at infinity.
In automatic two-axis mode the vertical family helps identify which horizontal
edges belong to the façade. Once the detector has selected the edges, both
families contribute to the same rotation update.

For a source line $\ell$, the normal of its plane through the optical center
is $K^T \ell$. The fitter rotates that normal into the corrected camera with
$R^T$ and measures the signed image-line angle from its requested axis modulo
180°. It uses square-pixel coordinates and holds focal length fixed. The
two-axis solver takes Gauss–Newton steps on SO(3) and saves the result in the
renderer’s yaw, pitch and roll convention. Single-axis fits update the two
requested slider angles directly.

Automatic fits minimize weighted squared angular error. The weights use
the detector’s segment length, straightness and agreement with its vanishing
point. The reported error is the larger of the two per-axis 90th percentiles,
with a 1° acceptance limit. Manual fits start with length weights capped at
one quarter of the image width, then reweight the largest angular errors
to minimize the worst error among the enabled guides. The guide status reports
that worst error, with a 2° acceptance limit.

The wider cooked-reference evaluation covers 22 architectural photographs and
two non-architectural controls, including seven architecture cases reserved from
development. Results and remaining reference-alignment discrepancies are in
[the evaluation journal](2026-10-11-general-perspective-evaluation.md).

New GFX 100/100S documents use their published
[43.8×32.9 mm sensor dimensions](https://fujifilm-dsc.com/en/manual/gfx100s/technical_notes/spec/)
with the actual EXIF focal length. For other cameras, physical dimensions are
estimated when both actual and 35 mm equivalent focal lengths are present;
the dimensions remain editable. Equivalent-only metadata still supplies field
of view. The conversion uses the
[CIPA reference diagonal](https://www.cipa.jp/std/documents/e/DCG-X001-2018_E.pdf),
oriented aspect and camera lens framing scale. Existing recipes retain their
field of view. Without this metadata, enter the camera's sensor dimensions and
focal length; the existing 50° fallback remains until you set them. Portrait
orientation swaps the horizontal sensor dimension automatically. Both-axis fitting respects these intrinsics rather than
changing focal length to force unrelated line families to appear orthogonal.

## Optional SAM 3

The `sam3` feature adds native local inference from a separately installed
[Meta SAM 3 image checkpoint](https://huggingface.co/facebook/sam3), pinned to
revision `3c879f39826c281e95690f02c7821c4de09afae7`. It shares one 1008-pixel image
encoding across `building`, `wall`, `tree` and `person` prompts. Architectural
support excludes trees and people, with small boundary margins. The prepared
graph is about 1.8 GiB; it is cached across editor requests. Photographs stay local.
CPU inference is substantially slower than CUDA. The classical option remains
available for machines where running this model is impractical.

Use the same LibTorch 2.13 setup as [Moebius](moebius.md), adding `sam3` to the
feature list. Preparation requires Python, PyTorch and Transformers 5.17, and
access to Meta's checkpoint:

```sh
python tools/export_sam3.py --output /path/to/prepared-sam3 \
  --image facade.jpg --image curved-interior.jpg --image trees.jpg
cargo build --release --features sam3
# NVIDIA photo compute and SAM inference
cargo build --release --features cuda,sam3
rawpuppy install-sam3 /path/to/prepared-sam3
```

The exporter pins/checks original parameters, disables TF32, verifies eager
versus prepared masks on three distinct photographs, makes tensor factories
follow the inference device, and saves graph hashes, provenance, the SAM License
and attribution. Installation validates these files before publishing the cache.
Model access and use follow [Meta's SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE).

Auto uses the installed model when the feature and model are available;
otherwise it uses the classical detector. The editor's **Architecture mask
(SAM 3)** checkbox under **Advanced geometry** disables semantic selection for a comparison. Explicit CLI
`--mask-provider sam3` requires the feature and installed model. An installed but
invalid model reports an error instead of silently ignoring semantic selection.

Segmentation does not establish straightness or world orientation. Windows,
posts and façade edges can still be missed, and a curved roof contains genuinely
straight receding beams. Conservative abstention remains necessary. Classical
detection cannot reliably distinguish a genuinely straight tree trunk from a
building column. Multiple façades and interiors often suit vertical correction
better than forcing both axes. CUDA and CPU are tested locally; physical Metal
inference of this SAM graph remains unverified.

# Direct controls and detail

**Straighten** (`S`) measures a drawn horizontal or vertical line and adjusts
rotation only. It works on the corrected preview, including existing perspective,
crop and zoom. Draw along a horizon, jamb or other edge you want level. The nearer
image axis is selected automatically; reversing the drag gives the same result.
The angle is shown while drawing. Very short drags are ignored. Escape cancels;
a completed line is one undo step. Perspective estimates and line leveling share
the same rotation value.

Under **Crop & geometry**, **Straighten & rotate** has a fine ±5° slider and
0.1° keyboard/numeric-drag steps. Numeric entry accepts larger angles, and ±90°
buttons handle quarter turns. Viewing a precise automatic estimate preserves its
full stored precision. The other geometry angle sliders also use 0.1° steps.

**Grid** (`G`) works independently of the active tool. Open the grid menu and
select the current guide name to choose thirds, golden ratio, diagonals, center
or architecture. **Fine grid** adds square cells anchored to the crop. Zooming
in halves their spacing in image pixels, down to individual pixels. The grid
remains registered while panning. It is hidden in Before view.
Grid visibility and brush size are view settings, without photo history entries.

Under **Light**, **Draw graduated filter** places the existing graduated ND
filter directly. Drag from the unchanged side to the filtered side; the endpoints
set the transition's direction, center and width together. An inactive filter
starts at −1 EV. Drawing a new line replaces its placement while preserving an
existing exposure amount. Use the exposure slider to adjust strength. Escape
cancels an unfinished line, and undo restores the entire previous placement.
Existing direct crop handles, perspective guides and neutral-area color
calibration remain available. Shift-wheel changes the retouch/removal brush
radius on the photo, without zooming it.

## Highlight color

Under **Tone mapping → AgX**, increase **Highlight purity** to retain color in
neon, LEDs and bright reflections. Start around 0.7 for a sign with white-looking
lettering. At high values, adjacent bright red strokes can merge on an sRGB
display. Zero uses the original AgX look.

Rawpuppy evaluates the same AgX look at a lower exposure for bright, chromatic
pixels. It matches the strongest channel of that reference to the highlight,
then blends the channel ratios in display-linear RGB. The reference uses the
photo’s AgX pivot, contrast and primaries. The effect fades in with brightness
and scene chroma. On integer RAW photos, Rawpuppy also checks the camera
channels before highlight recovery and color calibration. As they approach
sensor white, a dimmer channel with headroom can still establish the color of
an LED. When all three channels saturate, the highlight follows the usual AgX
shoulder at every purity setting.

## Detail

### Sharpening

Judge edges at 100%. **Radius** sets the standard deviation of the Gaussian
blur in full-resolution pixels. **Amount** multiplies the difference between
each pixel’s CIE lightness (L*) and that blur. **Threshold** subtracts a noise
floor from the magnitude of the difference before amplification. Raising it
keeps subtle variations in smooth areas quiet. New photos start at 1.2 px,
amount 0.2 and threshold 0.5 L*.

Large radii spread the edge enhancement farther into each side of the edge.
High amounts can make those light and dark halos visible and can drive an
SDR export to black or white. At higher magnification the viewer interpolates
the filtered full-resolution pixels. [Darktable sharpen manual](https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/sharpen/)

### Local contrast

**Detail** is neutral at 100% in both modes. Lower it to soften texture or
raise it to enhance texture.

- **Local Laplacian** adjusts contrast at several spatial scales. Lower
  **Shadows** to lift dark features near bright ones, or lower **Highlights**
  to compress bright features near dark ones. Both are neutral at 1×.
  **Mid-tone range** sets the width of the lightness interval where Detail
  has the strongest influence.
- **Bilateral grid** uses **Coarseness** in full-resolution pixels to select
  the size of the features being adjusted. **Contrast** sets the lightness
  range in L*. Small values protect boundaries between dissimilar tones.

Both sets of controls retain their settings when switching modes. [Darktable local contrast manual](https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/local-contrast/)

### Rendering and saved edits

Local contrast runs before sharpening, after retouch, curves, toning and saved
fills. Both filters use a shared lightness adjustment for all three RGB
channels and preserve positive-luminance chromaticity and HDR headroom.
Preview and export use the same tiled filters. Overlapping borders and
image-aligned grids keep neighboring strips consistent. Saved fills keep
their recipe hashes when detail changes.

Existing adjustable-radius photos use the corrected filters as soon as they
open. Historical fixed-radius photos keep their original response until a
detail control is edited. Undo restores the previous settings. **Save as
default** in the Detail group saves both subsections for new photos.

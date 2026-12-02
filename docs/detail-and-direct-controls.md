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

Judge **Sharpen amount** and **Sharpen radius** at 100%. Radius is the Gaussian
standard deviation in full-resolution output pixels, from 0.4 to 4. Increasing
it emphasizes wider transitions. Amount runs from 0 to 4. New photos start at
1.2 px and 0.2 amount. The filter thresholds small luminance differences, rejects
neighbors across strong edges, and limits overshoot at edges and on flat plateaus.

**Local contrast** runs from 0 to 2 and starts at zero. It enhances structure
between a fine and a broad edge-aware average. The broad scale follows the
shorter image dimension. A threshold on this band keeps slight sky variations
quiet, and a soft limit controls the strongest changes. Both filters use a
single RGB gain derived from log luminance, including for HDR output.

Opening an older sidecar retains its original detail rendering. Changing a
detail control switches that photo to the adjustable filter. Undo restores the
previous rendering. Both detail amounts and the radius can be saved as editor
defaults.

Detail runs after retouch, curves, toning and generated fills, before output
color conversion. Preview and export share the same CPU filter on bounded tiles
with overlapping borders. Photo composition uses the selected CPU or GPU
backend. Saved fills keep their recipe hashes when detail changes. The generation
context and perspective analysis exclude this output stage. Setting both amounts
to zero skips spatial processing.

Darktable documents [line-based leveling](https://www.darktable.org/2024/12/howto-in-5.0/)
and the processing controls that informed these independent filters in its [sharpen](https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/sharpen/)
and [local contrast](https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/local-contrast/)
manuals.

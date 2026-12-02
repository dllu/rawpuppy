# Lens correction on the GFX 50R and α7R II

Rawpuppy now resolves distortion, lateral CA and vignetting individually.
The CPU and GPU compile the embedded or Lensfun calibration into their existing
radial lookup. The database is pinned with the Rust library. The editor exposes
the effective higher-order coefficients and stores manual overrides in the XMP
recipe. The redistribution terms and model equations are in the
[lens correction reference](lens-correction.md).

## Straight edges in the RAW files

| File | Edge measured in a 2,000 px wide export | Off | Embedded | Lensfun |
| --- | --- | ---: | ---: | ---: |
| DSCF2536, GF 45 mm F2.8 at f/2.8 | Lower rail | 11.0 px | 0.8 px | 0.6 px |
| DSC08752, Samyang AF 35 mm F2.8 at f/5 | Lower edge of the bottom brick band | 4.7 px | 0.2 px | 0.6 px |

The values are the absolute bow at midspan measured from the chord between the
ends of a fitted quadratic. On the Fuji, the rail highlight was localized at
seven-column averages from x = 100 through 1900, with subpixel peak refinement.
On the Sony, the same measurement used the downward luminance step from x = 110
through 1895. Fitting the chord removes the tilt of each edge.

The Fuji stores eight knots in each curve and omits the repeated header found in
the GFX100S CA table. All three components now decode. The Lensfun export used
Automatic on a temporary byte copy with only the three TIFF tag IDs changed.
The unmodified copy selected embedded data. For the Sony comparison, each
recipe changed only distortion and its automatic frame and field of view.
The α7R II stores all three components in its raw SubIFD, even when the camera's
JPEG distortion correction setting is Off.

## Batis 18 mm and automatic vertical perspective

DSC08969 at f/3.5 identifies the Zeiss Batis with two names. EXIF records
“ZEISS Batis 2.8/18” and the decoder reports “Batis 18mm F2.8.” Lensfun supplies
PTLens distortion and Poly3 CA. The RAW supplies distortion, CA and shading.
Before automatic framing, the embedded backward radial scale reaches 0.9664
around radius 0.84 and rises to 0.9698 at the corner. Lensfun reaches 0.9751
around radius 0.81 and returns to 0.9835. Both capture the change of direction
in the moustache distortion.

We ran Auto Vertical with the launcher's all-features build and installed SAM 3
model. In each series we varied distortion and its field of view, keeping the
remaining edits fixed. The second series used a private copy of the saved XMP,
including its Quality reconstruction, manual fringe and display settings.

| Starting edits | Distortion | Pitch | Roll | Vertical inliers | Inlier residual |
| --- | --- | ---: | ---: | ---: | ---: |
| Fresh, Fast reconstruction | Off | 15.32° | −2.56° | 8 | 0.66° |
| Fresh, Fast reconstruction | Embedded | 14.40° | −1.81° | 7 | 0.32° |
| Fresh, Fast reconstruction | Lensfun | 14.99° | −2.18° | 11 | 0.48° |
| Saved, Quality reconstruction | Off | 15.31° | −2.55° | 5 | 0.28° |
| Saved, Quality reconstruction | Embedded | 15.14° | −2.32° | 8 | 0.54° |
| Saved, Quality reconstruction | Lensfun | 15.00° | −2.33° | 10 | 0.61° |

The solver selects different segments in each run, so the residuals measure
agreement within different sets of edges. The saved photograph's fitted pitch
moved by at most 0.31° across these choices. This scene supports a change in
the selected architectural evidence, with little change in the overall tilt.
It provides no independent ground truth for the camera pose.

## Automated checks

The shared LUT was checked against Lensfun's modifier for the GF45, PowerShot
G12 zoom, Sony E 24 mm and Schneider Xenotar 80 mm, including an intermediate
focal length and different capture/calibration crop factors. The regression
test compares all three channel coordinates to within 0.001 px and source-space
vignetting gain to within 0.00002. Other cases cover partial profiles, missing
aperture, unknown and ambiguous lenses, legacy sidecar hashes and manual
coefficient round trips. CUDA and Vulkan passed the composed CPU parity test.

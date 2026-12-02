# Black cores in saturated ornament lights

On the GFX 100S DSCF3929 RAF, the saved Quality edit at +1.62 EV produced
black centers in blue and violet bulbs. One bulb reached AgX with scene-linear
sRGB of (−0.44, −1.51, 10.78). Its computed luminance was −0.39. Projecting
that color to the Rec.2020 boundary at constant luminance collapsed it to black.

AgX now projects out-of-gamut colors toward neutral at the strongest positive
channel value. The peak survives, the lowest channel reaches zero and the
intermediate channel retains its relative position between them. Both the
lattice and adjustable AgX transforms use this projection on CPU and GPU.

We matched the reported screenshot to the saved edit and rendered its
1767 × 1587 viewport with the same cached camera RGB and sharpening on both
runs. The region in normalized output coordinates was (0.49966243, 0.7818539,
0.028503178, 0.022667995), in left, top, width, height order. In 8-bit sRGB,
the original CUDA render had 2,983 all-black pixels. The corrected CPU, CUDA
and Vulkan renders each had zero. At viewport pixel (561, 142), all three
rendered the previously black bulb center as (223, 222, 255). In the full
9758 × 11020 JPEG export, the same bulb at (4964, 8638) went from (1, 1, 0)
to (224, 223, 255).

The regression test uses calibrated rim and core samples from this bulb and
exercises both AgX transforms. The GPU parity fixture also includes a blue
gradient that crosses zero luminance.

# White globe lamps under AgX highlight purity

In the Sony DSC09641 cityscape, the saved +3.71 EV edit with highlight purity
at 0.78 turned two rows of white lamps magenta. At the lamp centered on
(3050, 4292) in the 7580 × 5461 export, all 16 photosites of a 4 × 4 Bayer
patch recorded the same maximum code, 1.06843 after normalization. The
reconstructed camera RGB was (1.064, 1.074, 1.062). White balance, calibration
and exposure turned that into scene RGB (39.59, 6.07, 44.56). The old purity
control interpreted the low green as evidence of magenta.

Purity now checks reconstructed integer RAW channels before highlight recovery.
In the last half stop below nominal sensor white, each channel progressively
loses its ability to establish a color difference. A channel with headroom
that measures low relative to the as-shot white-balanced peak supports a
colored highlight. When all channels reach the ceiling, purity falls back to
ordinary AgX. Both the lattice and adjustable AgX use this rule on CPU and GPU.

## Photo checks

We compared full-resolution CUDA exports using the saved edit. Across the lamp
rows (x = 2838–3287, y = 4168–4186 and 4284–4302), we counted pixels where red
and blue both exceeded 170 and both exceeded green by more than 50 in 8-bit sRGB.

| Purity | Lamp center before | Lamp center after | Magenta pixels before | Magenta pixels after |
| ---: | --- | --- | ---: | ---: |
| 0 | (255, 249, 241) | (255, 249, 241) | 0 | 0 |
| 0.78 | (223, 149, 246) | (255, 248, 251) | 494 | 1 |
| 1 | (223, 104, 246) | (255, 250, 246) | 663 | 6 |

At zero purity, the decoded JPEGs matched across the frame. We also rendered
the reported 1443 × 1050 viewport on CPU, CUDA and Vulkan. At (674, 641) all
three gave (255, 251, 244) at saved purity and (255, 252, 245) at maximum.
Some mixed pixels at lamp edges still carry a pink tint.

In the DSC00190 Aurora sign, the red strokes have measured low green and blue.
Across the same 13,938 bright lettering pixels used in the earlier comparison,
the median at purity 0.70 stayed (255, 106, 116). At zero purity their median
was (255, 238, 237). [Aurora comparison method](2026-12-01-highlight-purity-and-detail.md)

In the corresponding DSCF0027 elevator crop, 59,440 pixels in the earlier
purity 0.85 export had red above 200 and at least 81 levels above both green and
blue. Those same pixels had a median of (255, 78, 56) in both exports.

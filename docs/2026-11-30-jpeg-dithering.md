# Dithering dark gradients in sRGB JPEGs

The exporter now dithers when it rounds high-precision sRGB values to the JPEG encoder’s 8-bit RGB input. A value a quarter of the way between two codes rounds up about a quarter of the time. Each 2×2 patch uses one threshold across all three channels. This keeps neutral grays neutral and gives the variation enough spatial extent to survive quality-95 JPEG compression. The threshold depends only on the output coordinates, so independently rendered stripes and repeated exports agree.

## Decoded-image checks

Two 2,048 × 256 RGB16 PNG gradients went through the CLI with a linear tone curve and CPU rendering. The neutral ramp spanned sRGB codes 4 through 16. The second ramp varied diagonally with a dark blue cast. The metric below compares the decoded JPEG against the original 16-bit ramp. It averages the error over each 32×32 region and reports the RMS across those regions, using BT.601 luma in 8-bit code units.

| Gradient | Previous export | Dithered export |
| --- | ---: | ---: |
| Neutral | 0.241 | 0.051 |
| Blue | 0.328 | 0.252 |

Single-pixel dithering was also tested at quality 95. On a 1,024 × 256 neutral ramp it gave a local error of 0.115 codes. The 2×2 patches gave 0.043 codes. The exporter regression decodes a JPEG and checks its local error and channel neutrality. Additional checks cover exact 8-bit input levels, black and white clipping, stripe boundaries and the maximum JPEG width.

The blue CLI export decoded identically with one and eight worker threads. A full-resolution GFX 100S export at 11,648 × 8,736 grew from 17.47 MB to 18.70 MB. The export stage took 1.34 s and 1.48 s respectively in single runs on the GB10 workstation.

The export regression suite passed on Linux and an M3 Pro Mac. The full Linux all-features suite and strict Clippy checks also passed.

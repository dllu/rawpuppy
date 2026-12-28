# Horizontal streaks in a GFX 100S export

DSCF6648 at ISO 2000 showed short black, violet and cyan lines in a smooth area
of rice. The saved recipe used Quality, hot-pixel repair, lens calibration,
perspective correction, +0.7 EV, AgX and sharpening. The evidence points to
a transient error reading reconstructed pixels during compositing. The original
fault did not recur on demand, so the driver, hardware and exact trigger remain
unconfirmed.

## Locating the error

All coordinates below start at zero. The active Bayer image starts at (8, 7)
in a 11808 × 8754 RGGB sensor buffer. The first active cell is GBRG.

1. Capture Rawpuppy's staged Bayer floats twice, with repair enabled and
   disabled. The detector changed 5,531 sites overall and none in the
   1200 × 300 active rectangle starting at (6400, 5100).
2. Repeat Quality on CPU in FP32 at the saved ISO with each input. Use the
   three 512 × 512 tiles starting at x = 6272, 6720 and 7168 on y = 4928,
   preserving the 64-pixel overlaps. Three repairs elsewhere in those tiles
   change the context. Across the 1000 × 100 region at (6500, 5200), the largest
   absolute channel difference was 0.0000224 in normalized linear camera RGB.
   The repaired result differed from the original TensorRT cache by at most
   0.000173. Both reconstructions were clean.
3. Reuse a checksum-verified copy of that cache with the unchanged edits.
   CPU and CUDA renders of the 1440 × 416 crop at output (4320, 4432) agreed
   within one 8-bit level before JPEG compression. The decoded full-size CUDA
   re-export matched the original JPEG exactly outside x = 4608…5631 and
   y = 4608…4663. All 5,495 changed pixels were in two neighboring detail
   tiles. The full CPU and CUDA JPEGs differed by at most 10 levels after
   compression, compared with 199 between the damaged and clean CUDA exports.

## Memory layout

Three streaks start where the nearest green-grid sample falls at the beginning
of a 4096-byte page in the interleaved camera RGB allocation. The measured
allocation began 16 bytes into a page. For active coordinates (x, y), the byte
offset including that prefix is `16 + 12 * ((y + 7) * 11808 + x + 8)`.

| Export pixel | Nearest active pixel | Offset modulo 4096 |
| --- | --- | ---: |
| (4703, 4619) | (6540, 5239) | 0 |
| (5021, 4617) | (6860, 5229) | 0 |
| (5210, 4647) | (7052, 5255) | 0 |

In a disposable copy, zeroing the first two pages reproduced the dark lines
and sharpening halos. Substituting the preceding page at the third location
reproduced the cyan line. A 4096-byte displacement shifts interleaved RGB
by one channel as well as moving along the row. For the 205 pixels in
[5210, 5346) × [4647, 4651) with a channel error above 55 levels, this
substitution reduced the mean absolute difference from the damaged JPEG
from 79.3 to 1.5 levels. Whole-page substitutions make longer lines than
the observed partial streaks. This experiment identifies a plausible failure
mechanism without establishing how the bad reads arose.

## Export protection

On the CUDA system-memory path, file exports now compare two independently
synchronized outputs of the same deterministic compositor before any detail
filtering. The second output is bounded to 4 MiB. A mismatch discards the
rendered region and follows the existing backend error path. Auto can finish
on CPU. This adds work to export only, leaves model inference and interactive
previews alone, and cannot catch an identical error on both passes.

Two regression tests check dispatch counts and inject a finite cyan streak
in either pass. In a separate test build on the GB10, forcing a mismatch
after the second CUDA launch produced exactly the CPU result in Auto, both
with sharpening disabled and at 1.8. Explicit CUDA returned an error. The
interactive renderer continued to use CUDA with one pass.

The checked 8575 × 7623 JPEG decoded identically to the clean single-pass
CUDA re-export. With two CPU workers, the cache warm and training active,
the CLI reported 5.28 s for the original render stage and 6.59 s with
verification. Peak resident sizes were 2.69 GiB in both runs. Concurrent
workloads could affect the timing of either run.

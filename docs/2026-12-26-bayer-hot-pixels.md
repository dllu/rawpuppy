# Hot pixels in Bayer shadows and highlights

The previous detector required a sample to exceed four times the median of its four axial neighbors plus 0.02 in normalized RAW units. That left visible colored specks in lifted shadows. A defect affecting three consecutive samples on one Bayer phase could also raise the median enough to hide its center.

## Repair

Use the median of up to eight nearby samples at the same Bayer phase. Require a positive excess of six times the nominal noise standard deviation, using capture ISO and a floor for quantization near black. Check local texture against the same threshold using the RMS deviation from that median in a wider 5 × 5 window on the same phase. Exclude the center and trim the two largest deviations so short clusters can still qualify.

Check for a corresponding rise in other colors one sensor pixel away. A neighboring peak normally protects a real highlight. A pair can still qualify if each point independently passes the same-phase tests and each is the other's only bright neighbor. Unresolved lights confined to one or two samples can resemble defects. Strong texture can also hide a defect.

The Rust client stages the corrected mosaic in parallel strips on a cache miss. All reads come from the immutable source, including reads across strip boundaries. The estimate excludes masked margins. The worker receives the corrected samples with its legacy filter disabled, so installed runtimes still work. Original luma and sensor clipping use the same detector. Only corrected cache entries get a new key, which includes the capture ISO even with a denoising override.

## Flight photo check

On a GFX 100S RAF at ISO 640, the new filter changed 2,039 sites. To check the result against moving scenery, flag isolated sites in the active interior whose value exceeds the brightest of eight same-phase neighbors by more than six estimated noise standard deviations. Require a spike at the same sensor coordinates in at least two of four nearby frames, using a four-standard-deviation excess above the local median in those frames. This is a repeatability check on one burst. The editor needs only the current frame.

| Repeatable isolated peaks | Sites | Previous filter repaired | New filter repaired |
| --- | ---: | ---: | ---: |
| Active interior | 1,494 | 121 | 1,487 |
| Subset with a local median below 0.04 | 158 | 25 | 155 |

In the full Quality reconstruction, 337 isolated bright peaks fell to two. This diagnostic counts a peak when a camera RGB channel exceeds twice the brightest sample of that channel five pixels away along the four axes, plus 0.005. It counts only the strongest peak within a six-pixel radius on each axis. Real highlights can also pass this test. The two peaks left after correction were near the sensor margin and in a row of small bright aircraft details. The 9,808 × 7,052 export kept that row intact.

Regression tests cover all four Bayer layouts, signed shadows, odd active-area offsets, high-ISO noise, diagonal lines, point highlights, adjacent defects of different colors and three-site clusters. The installed model test checks that the repaired mosaic reconstructs identically to the clean control, including clipping flags.

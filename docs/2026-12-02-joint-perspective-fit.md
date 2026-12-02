# Joint perspective fitting

DSCF0374 exposed a bias in the two-axis solve. Fitting the vertical vanishing
point first and fixing the resulting horizon left ten of eleven enabled
horizontal guides leaning in the same direction. The highlighted guide missed
horizontal by 1.71°, and the worst guide missed by 2.17°.

The new fit updates a single rotation using the corrected angles of all enabled
guides. At the saved 97.42787° horizontal field of view, the same three
verticals and eleven horizontals give 0.513° pitch, 7.976° yaw and 0.049° roll.
The selected guide misses by 0.237° and the worst by 0.961°. A portable
regression projects the saved endpoints through the renderer to check both
errors.

The classical detector also ran on the original DSCF0027 RAF used for the
README. Errors below are the 90th percentile for the requested axis or the
larger per-axis percentile for Both.

| Mode | Vertical edges | Horizontal edges | Pitch | Yaw | Rotation | Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vertical | 40 | — | −11.136° | 0° | −0.803° | 0.48° |
| Horizontal | — | 21 | 0° | −3.366° | −0.000° | 0.33° |
| Both | 40 | 21 | −11.167° | −2.781° | −0.257° | 0.49° |

The previous build gave 0.49° for Both on the same RAF. Compared with the
published README framing, the new two-axis result differs by at most 0.06°
on two verticals spanning the façade and 0.31° on two horizontals. The local
fixture test reruns detection and checks these axes separately from the
detector’s own inliers.

Run the portable regressions with `cargo test --test framing --test perspective`.
With the London RAF in `.local-fixtures/DSCF0027.raf` or its path in
`RAWPUPPY_TEST_LONDON`, run the photo regressions with
`cargo test --test framing london_ -- --ignored --test-threads=1`.

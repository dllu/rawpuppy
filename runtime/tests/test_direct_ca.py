import unittest

import numpy as np
from rawpuppy_corpus.ca_field import RadialCA, fit_field, nominal_field, rectified_flags
from rawpuppy_corpus.engine import Engine


class DirectCATests(unittest.TestCase):
    def test_detector_magnification_estimated_without_a_profile(self):
        h, w = 320, 400
        y, x = np.mgrid[:h, :w]
        colors = [2, 1, 1, 0]
        channel = np.array(colors).reshape(2, 2)[y % 2, x % 2]
        scale = np.array([1.005, 1, 0.995])[channel]
        x = w / 2 + (x - w / 2) / scale
        y = h / 2 + (y - h / 2) / scale
        raw = (
            0.45
            + 0.07 * np.sin((x + 0.35 * y) * 0.62)
            + 0.09 * np.sin((y - 0.4 * x) * 0.39)
            + 0.08 * np.sin((x + y) * 0.22)
        )
        field = fit_field(raw.astype("f"), colors, None, 2e-5, 1.6e-9)
        for c, expected in [(0, 0.75), (2, -0.75)]:
            np.testing.assert_allclose(
                field.offset(350, 160, (h, w), c), (expected, 0), atol=0.04
            )

    def test_embedded_table_units_and_clipping_on_the_green_grid(self):
        # The active half-diagonal is 250 px. Each first knot is at detector radius 100.
        shape = (300, 400)
        seed = {
            "embedded": [
                {"radius_pixels": 200, "knots": [[0.5, 0.02], [1, 0.02]]},
                {"radius_pixels": 100, "knots": [[1, -0.02]]},
            ]
        }
        field = nominal_field(seed, shape)
        np.testing.assert_allclose(field.offset(250, 150, shape, 0), (0.5, 0))
        cells = np.zeros((152, 201), dtype=np.uint8)
        # Active (300,150) lies in global (301,153). The red sample is two
        # columns to its right and blue two to its left. Green stays in place.
        cells[76, 149:152] = [4, 2, 1]
        flags = rectified_flags(
            cells, np.array([301]), np.array([153]), (1, 3), shape, field
        )
        self.assertEqual(flags.item(), 7)

    def test_tiled_odd_gbrg_frame_matches_upstream_cpu_checkpoint(self):
        engine = Engine(None, preset="direct-ca", cpu_only=True)
        y, x = np.mgrid[:173, :241]
        raw = ((x * 39 + y * 17 + x * y * 3) % 193).astype("f") / 230
        field = RadialCA((0, 1), (0.002, 0.004), (-0.001, -0.005))
        args = (raw, [1, 2, 0, 1], [1.9, 1, 1.5], None, 500)
        full = engine.restore(*args, ca_field=field)
        engine.tile = 96
        updates = []
        tiled = engine.restore(
            *args, ca_field=field, progress=lambda n, total: updates.append((n, total))
        )
        self.assertEqual(updates[-1], (6, 6))
        np.testing.assert_allclose(tiled, full, atol=3e-5, rtol=1e-5)
        # From upstream 7135aaab, with the same field, gains and shot/read noise.
        expected = [
            [0.064384, 0.050642, 0.146179],
            [0.800299, 0.320283, 0.770265],
            [0.408935, 0.214921, 0.390507],
            [0.636001, 0.765885, 0.595812],
            [0.241688, 0.253207, 0.240257],
        ]
        np.testing.assert_allclose(
            tiled[[0, 86, 100, 66, 172], [0, 20, 138, 220, 240]], expected, atol=3e-5
        )

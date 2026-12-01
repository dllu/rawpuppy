import unittest

import numpy as np
import torch
from rawpuppy_corpus.flat_field import _correction_grid, restore_smooth_regions


def sky(colors, h, w):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    truth = torch.stack(
        [base + 0.000004 * x + 0.00001 * y for base in (0.02, 0.03, 0.04)]
    )
    raw = torch.empty(h, w)
    for phase, color in enumerate(colors):
        dy, dx = divmod(phase, 2)
        raw[dy::2, dx::2] = truth[color, dy::2, dx::2]
    raw += 0.0007 * torch.randn(h, w, generator=torch.Generator().manual_seed(477))
    predicted = (
        truth + 0.003 * (x < w // 2) + 0.0005 * torch.sin(x / 9 + torch.sin(y / 13))
    )
    return raw, truth, predicted


class SmoothRegionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_sky_tracks_the_sensor_and_preserves_an_isolated_light(self):
        for colors in ([0, 1, 1, 2], [1, 0, 2, 1], [1, 2, 0, 1], [2, 1, 1, 0]):
            with self.subTest(colors=colors):
                raw, truth, predicted = sky(colors, 385, 393)
                raw[180, 178] += 0.1
                predicted[:, 180, 178] += 0.1
                light = predicted[:, 180, 178].clone()
                restore_smooth_regions(
                    predicted, raw, colors, 0, 0.0007**2, device="cpu"
                )
                error = predicted - truth
                self.assertLess(
                    error[:, 64:144, 80:312].square().mean().sqrt().item(), 0.00012
                )
                torch.testing.assert_close(
                    predicted[:, 180, 178], light, atol=1e-7, rtol=0
                )

    def test_an_eight_sigma_point_keeps_its_peak_without_a_square_halo(self):
        colors = [0, 1, 1, 2]
        raw, truth, predicted = sky(colors, 384, 392)
        y, x = 176, 144
        raw[y, x] = truth[0, y, x] + 8 * 0.0007
        predicted[:, y, x] += 0.008
        peak = predicted[:, y, x].clone()
        restore_smooth_regions(predicted, raw, colors, 0, 0.0007**2, device="cpu")
        torch.testing.assert_close(predicted[:, y, x], peak, atol=1e-7, rtol=0)
        nearby = (predicted - truth)[:, y + 8 : y + 15, x - 5 : x + 6]
        self.assertLess(nearby.abs().max().item(), 0.00012)

    def test_faint_repeating_wires_survive_strong_denoising(self):
        colors = [2, 1, 1, 0]
        raw, truth, _ = sky(colors, 288, 312)
        y, x = torch.meshgrid(torch.arange(288), torch.arange(312), indexing="ij")
        wires = 0.0025 * torch.cos(0.64 * x + 0.2 * y)
        before = truth + wires
        predicted = before.clone()
        restore_smooth_regions(
            predicted, raw + wires, colors, 0.001, 0.0007**2, device="cpu"
        )
        torch.testing.assert_close(
            predicted[:, 24:-24, 24:-24], before[:, 24:-24, 24:-24], atol=1e-7, rtol=0
        )

    def test_bounded_fits_match_one_sensor_grid_across_work_blocks(self):
        colors = [1, 0, 2, 1]
        raw, _, predicted = sky(colors, 581, 1861)
        raw[510, 1025] += 0.1
        args = predicted, raw, colors, 0, 0.0007**2, "cpu"
        whole, points = _correction_grid(*args, block=2048)
        blocks, sites = _correction_grid(*args, block=512)
        torch.testing.assert_close(blocks, whole, atol=2e-7, rtol=0)
        self.assertIn((510, 1025), map(tuple, sites))
        np.testing.assert_array_equal(
            sorted(map(tuple, sites)), sorted(map(tuple, points))
        )

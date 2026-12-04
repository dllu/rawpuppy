"""End-to-end calibrated Bayer reconstruction, with no demosaiced input."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.25 * self.layers(x)


class DirectCA(nn.Module):
    """Fuse raw and rectified phases at three scales, predicting all camera RGB."""

    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(
            nn.Conv2d(30, 48, 3, padding=1), Residual(48), Residual(48)
        )
        self.mid = nn.Sequential(nn.Conv2d(48, 64, 2, 2), Residual(64), Residual(64))
        self.deep = nn.Sequential(
            nn.Conv2d(64, 96, 2, 2), Residual(96), Residual(96), Residual(96)
        )
        self.up_mid = nn.Sequential(nn.Conv2d(96, 256, 1), nn.PixelShuffle(2))
        self.up_fine = nn.Sequential(
            Residual(64), nn.Conv2d(64, 192, 1), nn.PixelShuffle(2)
        )
        self.output = nn.Sequential(
            Residual(48), Residual(48), nn.Conv2d(48, 12, 3, padding=1)
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, raw, offsets, colors, wb, shot, read):
        batch, h, w = raw.shape
        if h % 2 or w % 2:
            raise ValueError("Expected even, phase-aligned sensor window")
        packed = F.pixel_unshuffle(raw[:, None], 2)
        phase_wb = wb.gather(1, colors)
        values = ((packed * phase_wb[:, :, None, None]).clamp_min(0) + 1e-6).sqrt()
        # Pull every CFA phase separately. Standard Bayer interpolation assumes
        # these lookup positions coincide across channels.
        yy, xx = torch.meshgrid(
            torch.arange(h, device=raw.device, dtype=raw.dtype),
            torch.arange(w, device=raw.device, dtype=raw.dtype),
            indexing="ij",
        )
        zero = torch.zeros_like(offsets[:, 0])
        dx = torch.stack((offsets[:, 0], zero, offsets[:, 2]), dim=1)
        dy = torch.stack((offsets[:, 1], zero, offsets[:, 3]), dim=1)
        idx = colors[:, :, None, None].expand(-1, -1, h, w)
        phase = torch.arange(4, device=raw.device)[None, :, None, None]
        gx = (xx + dx.gather(1, idx) - phase % 2 + 1) * 2 / w - 1
        gy = (yy + dy.gather(1, idx) - phase // 2 + 1) * 2 / h - 1
        grid = torch.stack((gx, gy), dim=-1).reshape(batch * 4, h, w, 2)
        planes = F.grid_sample(
            values.reshape(batch * 4, 1, h // 2, w // 2),
            grid,
            padding_mode="border",
            align_corners=False,
        ).reshape(batch, 4, h, w)
        ordered = colors.argsort(dim=1, stable=True)[:, :, None, None].expand_as(planes)
        planes = planes.gather(1, ordered)
        base = torch.stack((planes[:, 0], planes[:, 1:3].mean(1), planes[:, 3]), dim=1)
        noise = torch.stack((shot.sqrt(), read.clamp_min(0).pow(0.25)), 1)
        signals = torch.cat(
            (
                F.pixel_unshuffle(planes, 2),
                values,
                F.avg_pool2d(offsets, 2),
                colors[:, :, None, None].expand_as(values) - 1,
                noise[:, :, None, None].expand(-1, -1, h // 2, w // 2),
            ),
            1,
        )
        correction = self.predict_correction(signals)
        restored = base + F.pixel_shuffle(correction, 2).float()
        return (restored.clamp_min(0).square() - 1e-6) / wb[:, :, None, None]

    def predict_correction(self, signals):
        h, w = signals.shape[-2:]
        signals = F.pad(signals, (0, -w % 4, 0, -h % 4), mode="replicate")
        local = self.fine(signals.contiguous(memory_format=torch.channels_last))
        mid = self.mid(local)
        mid = mid + self.up_mid(self.deep(mid))
        return self.output(local + self.up_fine(mid))[:, :, :h, :w]


def load_direct(device, expected_digest):
    path = Path(__file__).with_name("ca-direct-v1.safetensors")
    with path.open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != expected_digest:
            raise ValueError("Direct CA checkpoint checksum mismatch")
    model = DirectCA().to(device=device, memory_format=torch.channels_last).eval()
    model.load_state_dict(load_file(path))
    return model


@torch.inference_mode()
def restore_direct(model, raw, colors, wb, shot, read, profile, tile, progress):
    """Reconstruct the active mosaic using one lens field and one encoder grid."""
    height, width = raw.shape
    device = next(model.parameters()).device
    colors = torch.as_tensor(colors, device=device).reshape(1, 4)
    wb = torch.as_tensor(wb, device=device, dtype=torch.float32).reshape(1, 3)
    shot, read = (
        torch.as_tensor([v], device=device, dtype=torch.float32) for v in (shot, read)
    )
    # The network radius is below 80 sensor pixels. Include the lens lookup too.
    halo = 88 + profile.halo(raw.shape)
    rows, cols = range(0, height, tile), range(0, width, tile)
    result = np.empty((height, width, 3), dtype=np.float32)
    for row, y in enumerate(rows):
        for col, x in enumerate(cols):
            r, b = min(width, x + tile), min(height, y + tile)
            left = max(0, (x - halo) // 8 * 8)
            top = max(0, (y - halo) // 8 * 8)
            right = min(width, (r + halo + 7) // 8 * 8)
            bottom = min(height, (b + halo + 7) // 8 * 8)
            patch = raw[top:bottom, left:right]
            if patch.shape[0] % 2 or patch.shape[1] % 2:
                patch = np.pad(
                    patch,
                    ((0, patch.shape[0] % 2), (0, patch.shape[1] % 2)),
                    mode="reflect",
                )
            yy, xx = np.mgrid[top : top + patch.shape[0], left : left + patch.shape[1]]
            maps = np.stack(
                [v for c in (0, 2) for v in profile.offset(xx, yy, raw.shape, c)]
            ).astype("f")
            out = model(
                torch.as_tensor(patch, device=device)[None],
                torch.from_numpy(maps).to(device)[None],
                colors,
                wb,
                shot,
                read,
            )
            result[y:b, x:r] = (
                out[0, :, y - top : b - top, x - left : r - left]
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
            if progress is not None:
                progress(row * len(cols) + col + 1, len(rows) * len(cols))
    return result

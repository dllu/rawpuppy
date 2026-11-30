"""Suppress residual color grain in native predictions using local sensor noise."""

import importlib.util
from functools import partial

import torch
import torch.nn.functional as F

CELL = 8
VARIANCE_FRACTION = 0.008
LUMINANCE_RETAINED = 0.5


def camera_weights(wb, matrix, device):
    gains = torch.ones((1, 3), device=device) if wb is None else wb.reshape(1, 3)
    luma = gains.new_tensor([0.2126, 0.7152, 0.0722])
    if matrix is not None:
        # Each coefficient maps a white-balanced camera channel to linear sRGB Y.
        luma = (luma[:, None] * matrix.reshape(3, 3)).sum(0)
    total = luma.sum()
    if not torch.isfinite(luma).all() or total.abs() <= 1e-8:
        raise ValueError("Residual grain suppression needs a usable camera luminance transform")
    if not torch.isfinite(gains).all() or (gains <= 0).any():
        raise ValueError("Residual grain suppression needs positive finite white balance gains")
    return gains.contiguous(), (luma / total).contiguous()


def _torch_filter(rgb, gains, luma, shot, read):
    gain = gains.reshape(1, 3, 1, 1)
    balanced = rgb * gain
    values = balanced if balanced.device.type in {"mps", "xpu"} else balanced.double()
    intensity = values.mean(1, keepdim=True)
    moments = torch.cat([values, intensity.square(), values.square().mean(1, keepdim=True)], dim=1)
    height, width = rgb.shape[-2:]
    moments = F.pad(moments, (0, -width % CELL, 0, -height % CELL), mode="replicate")
    # Compute the neighborhood variances in double precision on the small grid.
    # Centering large, nearly constant channel values otherwise loses small variances.
    grid = F.avg_pool2d(moments, CELL, CELL)
    kernel = grid.new_tensor([1, 4, 6, 4, 1]) / 16
    kernel = (kernel[:, None] * kernel).expand(5, 1, -1, -1)
    grid = F.conv2d(F.pad(grid, (2, 2, 2, 2), mode="replicate"), kernel, groups=5)
    mean = grid[:, :3]
    gray = mean.mean(1, keepdim=True)
    var_gray = (grid[:, 3:4] - gray.square()).clamp_min(0)
    var_color = (grid[:, 4:5] - grid[:, 3:4] - (mean - gray).square().mean(1, True)).clamp_min(0)
    noise = VARIANCE_FRACTION * (shot * mean.clamp_min(0) * gain + read * gain.square()).mean(
        1, True
    )
    w_gray = noise / (var_gray + noise + 1e-12)
    w_color = noise / (var_color + noise + 1e-12)
    delta = w_gray - w_color
    offset = w_color * mean + delta * gray
    coeff = F.interpolate(
        torch.cat((offset, w_color, delta), 1).float(),
        scale_factor=CELL,
        mode="bilinear",
        align_corners=False,
    )[..., :height, :width]
    offset, w_color, delta = coeff.split((3, 1, 1), 1)
    adjustment = offset - w_color * balanced - delta * intensity.float()
    neutral = (adjustment * luma.reshape(1, 3, 1, 1)).sum(1, keepdim=True)
    return rgb + (adjustment - LUMINANCE_RETAINED * neutral) / gain


def prepare_grain_filter(wb, matrix, device, shot, read):
    """Prepare one camera transform for all native tiles in this frame."""
    gains, luma = camera_weights(wb, matrix, device)
    kernel = _torch_filter
    if device.type == "cuda" and torch.version.cuda and importlib.util.find_spec("triton"):
        from .residual_grain_cuda import filter_tiles

        kernel = filter_tiles
    return partial(kernel, gains=gains, luma=luma, shot=shot, read=read)

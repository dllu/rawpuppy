import numpy as np
import torch
import torch.nn.functional as F


def _flat_field(raw, colors, shot, read):
    """Fit and composite noise-consistent affine fields over 256, 512 and 1024 pixels."""
    h, w = raw.shape
    if min(h, w) < 256:
        return None
    packed = F.pixel_unshuffle(raw[None, None, : h // 2 * 2, : w // 2 * 2], 2)
    blocks = F.avg_pool2d(packed, 4, 4)
    field = _fit_field(blocks, colors, shot, read, 32)
    for n in (64, 128):
        if n > min(blocks.shape[-2:]):
            break
        large = _fit_field(blocks, colors, shot, read, n)
        field = large + field * (1 - large[:, 3:])
    return F.pad(field, (0, 1, 0, 1), mode="replicate")


def _fit_field(blocks, colors, shot, read, n):
    step = n // 2
    patches = blocks.unfold(2, n, step).unfold(3, n, step)
    z = torch.arange(n, device=blocks.device, dtype=blocks.dtype) - (n - 1) / 2
    center = patches.mean((-1, -2), keepdim=True)
    dx = (patches * z).mean((-1, -2), keepdim=True) / z.square().mean()
    dy = (patches * z[:, None]).mean((-1, -2), keepdim=True) / z.square().mean()
    fit = center + dx * z + dy * z[:, None]
    residual = patches - fit
    var = (shot * fit.clamp_min(0) + read + 1.0e-12) / 16
    valid = (fit.amin((-1, -2)) >= 0) & (fit.amax((-1, -2)) < 0.9)
    # Reject excess total or localized residual energy at three block sizes.
    for k in (1, 2, 4):
        shape = (*residual.shape[:-2], n // k, k, n // k, k)
        error = residual.reshape(shape).sum((-3, -1)).square() / var.reshape(shape).sum((-3, -1))
        dof = (n // k) ** 2 - 3
        valid &= (error.sum((-1, -2)) <= dof + 5 * (2 * dof) ** 0.5) & (error.amax((-1, -2)) <= 30)
    # Correct the half-pixel offset of each physical phase before merging greens.
    phases = torch.arange(4, device=blocks.device).reshape(1, 4, 1, 1, 1, 1)
    fit = fit - dx * ((phases % 2) - 0.5) / 8 - dy * ((phases // 2) - 0.5) / 8
    rgb = torch.stack(
        [fit[:, [i for i, c in enumerate(colors) if c == color]].mean(1) for color in range(3)], 1
    )
    taper = (torch.pi * (z + n / 2) / n).sin().square()
    weight = valid.all(1, keepdim=True)[..., None, None] * (taper * taper[:, None])
    planes = torch.cat((rgb * weight, weight), 1)
    columns = planes.permute(0, 1, 4, 5, 2, 3).reshape(1, 4 * n * n, -1)
    return F.fold(columns, blocks.shape[-2:], n, stride=step)


def correct_flat_shading(rgb, raw, colors, shot, read, *, origin, device):
    """Correct block means against RAW-supported planes while retaining native texture.

    The CPU RGB extent starts on the sensor's 8-pixel block grid. ROI callers
    supply one surrounding block for interpolation. The RAW covers the full
    visible sensor so plane admission is independent of the requested ROI.
    """
    left, top = origin
    if left % 8 or top % 8:
        raise ValueError("Flat shading requires a Bayer-aligned 8-pixel block extent")
    if shot + read == 0 or min(raw.shape) < 256:
        return 0
    field = _flat_field(raw.to(device), colors, shot, read)
    h, w = rgb.shape[-2:]
    fy, fx = top // 8, left // 8
    field = field[:, :, fy : fy + h // 8 + 1, fx : fx + w // 8 + 1]
    # The blended image normally lives on the host. Transfer the small fitted grid
    # and apply its correction there, avoiding a full RGB round trip through CUDA.
    field = field.to(rgb.device)
    support = field[0, 3].detach().cpu().numpy()
    count = int(np.count_nonzero(support))
    if not count:
        return 0
    mean = F.avg_pool2d(rgb[None], 8, 8)
    mean = F.pad(mean, (0, 1, 0, 1), mode="replicate")
    adjustment = field[:, :3] - mean * field[:, 3:]
    for y in range(0, h, 256):
        stop = min(y + 256, h)
        top_cell = max(0, y // 8 - 1)
        bottom_cell = min((stop + 7) // 8 + 1, adjustment.shape[2])
        columns = np.flatnonzero(support[top_cell:bottom_cell].any(axis=0))
        if not columns.size:
            continue
        # A neighboring zero cell supplies the same bilinear endpoints as the full grid.
        # Use whole 256-pixel blocks so narrow admitted bands keep a vectorizable width.
        grid_width = adjustment.shape[3]
        left_cell = max(0, min((int(columns[0]) - 1) // 32 * 32, grid_width - 32))
        right_cell = min(grid_width, (int(columns[-1]) + 33) // 32 * 32)
        left = 8 * left_cell
        right = min(w, 8 * right_cell)
        stripe = F.interpolate(
            adjustment[:, :, top_cell:bottom_cell, left_cell:right_cell],
            scale_factor=8,
            mode="bilinear",
            align_corners=False,
        )
        first_row = y - 8 * top_cell
        rgb[:, y:stop, left:right].add_(
            stripe[0, :, first_row : first_row + stop - y, : right - left]
        )
    return count

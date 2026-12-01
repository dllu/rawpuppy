"""Fit smooth shading to noise-consistent regions of the native Bayer frame."""

import numpy as np
import torch
import torch.nn.functional as F


def _fit_field(blocks, colors, shot, read, n, measured_variance):
    step = n // 2
    patches = blocks.unfold(2, n, step).unfold(3, n, step)
    z = torch.arange(n, device=blocks.device, dtype=blocks.dtype) - (n - 1) / 2
    center = patches.mean((-1, -2), keepdim=True)
    dx = (patches * z).mean((-1, -2), keepdim=True) / z.square().mean()
    dy = (patches * z[:, None]).mean((-1, -2), keepdim=True) / z.square().mean()
    fit = center + dx * z + dy * z[:, None]
    residual = patches - fit
    var = (shot * fit.clamp_min(0) + read + 1.0e-12) / 16
    measured = measured_variance.unfold(2, n, step).unfold(3, n, step)
    var = torch.minimum(var, measured / 16).clamp_min(1e-12)
    valid = (fit.amin((-1, -2)) >= 0) & (fit.amax((-1, -2)) < 0.9)
    # Reject excess total or localized residual energy at three block sizes.
    for k in (1, 2, 4):
        if n // k < 2:
            break
        shape = (*residual.shape[:-2], n // k, k, n // k, k)
        error = residual.reshape(shape).sum((-3, -1)).square() / var.reshape(shape).sum(
            (-3, -1)
        )
        dof = (n // k) ** 2 - 3
        valid &= (error.sum((-1, -2)) <= dof + 5 * (2 * dof) ** 0.5) & (
            error.amax((-1, -2)) <= 30
        )
    # Correct the half-pixel offset of each physical phase before merging greens.
    phases = torch.arange(4, device=blocks.device).reshape(1, 4, 1, 1, 1, 1)
    fit = fit - dx * ((phases % 2) - 0.5) / 8 - dy * ((phases // 2) - 0.5) / 8
    rgb = torch.stack(
        [
            fit[:, [i for i, c in enumerate(colors) if c == color]].mean(1)
            for color in range(3)
        ],
        1,
    )
    taper = (torch.pi * (z + n / 2) / n).sin().square()
    weight = valid.all(1, keepdim=True)[..., None, None] * (taper * taper[:, None])
    planes = torch.cat((rgb * weight, weight), 1)
    columns = planes.permute(0, 1, 4, 5, 2, 3).reshape(1, 4 * n * n, -1)
    return F.fold(columns, blocks.shape[-2:], n, stride=step)


def _smooth_sensor_field(raw, colors, shot, read):
    """Fit affine radiance only where independent Bayer measurements support it."""
    h, w = raw.shape
    # Each grid cell contains sixteen observations of each Bayer phase.
    phases = F.pixel_unshuffle(raw[None, None, : h // 8 * 8, : w // 8 * 8], 2)
    means = F.avg_pool2d(phases, 4)
    # A diagonal Haar difference annihilates a plane, including its slope.
    haar = (
        phases[..., ::2, ::2]
        - phases[..., 1::2, ::2]
        - phases[..., ::2, 1::2]
        + phases[..., 1::2, 1::2]
    ) * 0.5
    local_variance = F.avg_pool2d(haar.square(), 2)
    measured_variance = F.avg_pool2d(local_variance, 5, 1, 2, count_include_pad=False)
    # The local estimate averages 100 squared noise samples. Allow sampling error.
    variance = (1.4 * measured_variance).clamp_min(1e-12)
    # A single bright point, or repeated sub-cell structure common to the two
    # green phases, can disappear in the block means. Keep the neural output there.
    g1, g2 = [i for i, c in enumerate(colors) if c == 1]
    g = phases[:, g1 : g1 + 1]
    other = phases[:, g2 : g2 + 1]
    covariance = (
        F.avg_pool2d(g * other, 4) - means[:, g1 : g1 + 1] * means[:, g2 : g2 + 1]
    )
    coherence = F.avg_pool2d(covariance, 5, 1, 2, count_include_pad=False)
    noise = torch.minimum(variance, shot * means.clamp_min(0) + read).clamp_min(1e-12)
    green_noise = (noise[:, g1 : g1 + 1] + noise[:, g2 : g2 + 1]) / 2
    peaks = torch.maximum(
        F.max_pool2d(phases, 4) - means, means + F.max_pool2d(-phases, 4)
    )
    protected = coherence.abs() > 0.22 * green_noise
    # Faint extended contours can be individually insignificant in a small
    # window. Independent greens should trace the same contour across cells.
    # Remove a local plane's DC and slope with a centered symmetric filter.
    greens = means[:, [g1, g2]]
    smooth = F.avg_pool2d(greens, 7, 1, 3, count_include_pad=False)
    band = greens - smooth
    cross = F.avg_pool2d(band[:, :1] * band[:, 1:], 5, 1, 2, count_include_pad=False)
    safe = 1 - F.max_pool2d(protected.float(), 3, 1, 1)
    # A single noisy cell can look coherent by chance. Require agreement in
    # the wider neighbourhood as well, and feather the transition in evidence.
    ratio = cross / (green_noise / 16)
    wider = F.avg_pool2d(ratio, 9, 1, 4, count_include_pad=False)
    contours = ((ratio - 0.35) / 0.6).clamp(0, 1) * ((wider - 0.22) / 0.35).clamp(0, 1)
    contours = F.avg_pool2d(
        F.max_pool2d(contours, 3, 1, 1), 3, 1, 1, count_include_pad=False
    )
    del haar, g, other

    field = _fit_field(means, colors, shot, read, 4, variance)
    broad = torch.zeros_like(field[:, 3:])
    for n in (8, 16, 32, 64):
        if n > min(means.shape[-2:]):
            break
        larger = _fit_field(means, colors, shot, read, n, variance)
        if n >= 16:
            broad = torch.maximum(broad, larger[:, 3:])
        field = larger + field * (1 - larger[:, 3:])
    # Where a nearby edge rejects some windows, trust the surviving planes
    # once their combined taper has substantial interior support.
    alpha = field[:, 3:]
    # A few small plane fits can pass by chance within fine mesh. Only extend
    # them near a window with at least 128x128 pixels of consistent evidence.
    broad = F.max_pool2d(broad, (1, 25), 1, (0, 12))
    broad = F.max_pool2d(broad, (25, 1), 1, (12, 0))
    broad = F.avg_pool2d(broad, 5, 1, 2, count_include_pad=False).clamp_max(1)
    field = field * (broad * safe / alpha.clamp_min(0.25))
    # Locate exceptional samples at their actual Bayer sites. Vetoing a whole
    # 8-pixel cell around one light produces small square islands in dark skies.
    candidates = (peaks.square() > 36 * noise) & (
        F.max_pool2d(field[:, 3:], 3, 1, 1) > 0
    )
    phase, cy, cx = candidates[0].nonzero(as_tuple=True)
    samples = phases[0].unfold(1, 4, 4).unfold(2, 4, 4)[phase, cy, cx]
    outlier = (samples - means[0, phase, cy, cx, None, None]).square() > 36 * noise[
        0, phase, cy, cx, None, None
    ]
    cell, dy, dx = outlier.nonzero(as_tuple=True)
    points = torch.stack(
        (
            8 * cy[cell] + 2 * dy + phase[cell] // 2,
            8 * cx[cell] + 2 * dx + phase[cell] % 2,
        ),
        1,
    )
    return torch.cat(
        (field * (1 - contours), field[:, 3:] * contours), 1
    ), points.cpu().numpy()


def _contour_bias(rgb, raw, colors, shot, read, device):
    """Estimate only the low-frequency error of the prediction at real CFA sites."""
    h, w = (n // 8 * 8 for n in raw.shape)
    errors = []
    for phase, color in enumerate(colors):
        dy, dx = divmod(phase, 2)
        measured = raw[dy:h:2, dx:w:2]
        prediction = rgb[color, dy:h:2, dx:w:2]
        errors.append(F.avg_pool2d((measured - prediction)[None, None].to(device), 4))
    delta = torch.cat(
        [
            torch.stack([e for e, c in zip(errors, colors) if c == color]).mean(0)
            for color in range(3)
        ],
        1,
    )
    # A 5x5 neighbourhood has 400 samples per physical phase. Bound the
    # influence of bright edges and soft-threshold small offsets at one SEM.
    signal = F.avg_pool2d(raw[None, None, :h, :w].to(device), 8)
    sigma = (signal.clamp_min(0) * shot + read + 1e-12).sqrt()
    dc = F.avg_pool2d(
        delta.clamp(-2 * sigma, 2 * sigma), 5, 1, 2, count_include_pad=False
    )
    dc = dc.sign() * (dc.abs() - sigma / 20).clamp_min(0)
    return dc


def _protect_points(stripe, points, top, left):
    """Taper restoration over four native pixels around each exceptional sample."""
    _, h, w = stripe.shape
    y, x = points.T
    take = (y >= top - 4) & (y < top + h + 4) & (x >= left - 4) & (x < left + w + 4)
    if not take.any():
        return
    dy, dx = np.mgrid[-4:5, -4:5].reshape(2, -1)
    distance = np.hypot(dy, dx)
    keep = distance < 4
    yy = y[take, None] - top + dy[keep]
    xx = x[take, None] - left + dx[keep]
    inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    indices, inverse = np.unique((yy * w + xx)[inside], return_inverse=True)
    # Overlapping point-spread functions use the nearest point's taper.
    weight = np.ones(len(indices), dtype="float32")
    tapers = np.sin(distance[keep] * (np.pi / 8)) ** 2
    np.minimum.at(weight, inverse, np.broadcast_to(tapers, yy.shape)[inside])
    stripe[:, indices // w, indices % w] *= torch.as_tensor(
        weight, device=stripe.device
    )


def _correction_grid(rgb, raw, colors, shot, read, device, block):
    # Fit all fields against the original prediction before modifying any pixels.
    # Cores and halos are multiples of the largest plane's 256-pixel stride.
    h, w = (n // 8 * 8 for n in raw.shape)
    grid = torch.empty((1, 5, h // 8, w // 8), dtype=raw.dtype, device=device)
    points = []
    for top in range(0, h, block):
        bottom = min(top + block, h)
        for left in range(0, w, block):
            right = min(left + block, w)
            y0, y1 = max(0, top - 768), min(h, bottom + 768)
            x0, x1 = max(0, left - 768), min(w, right + 768)
            observed = raw[y0:y1, x0:x1]
            field, sites = _smooth_sensor_field(observed.to(device), colors, shot, read)
            rows = slice((top - y0) // 8, (bottom - y0) // 8)
            columns = slice((left - x0) // 8, (right - x0) // 8)
            core = field[:, :, rows, columns]
            if core[:, 4:].any():
                dc = _contour_bias(
                    rgb[:, y0:y1, x0:x1], observed, colors, shot, read, device
                )
                core[:, :3] += core[:, 4:] * dc[:, :, rows, columns]
            grid[:, :, top // 8 : bottom // 8, left // 8 : right // 8] = core
            sites += np.array([y0, x0])
            y, x = sites.T
            points.append(sites[(y >= top) & (y < bottom) & (x >= left) & (x < right)])
    return F.pad(grid, (0, 2, 0, 2), mode="replicate"), np.concatenate(points)


def restore_smooth_regions(rgb, raw, colors, shot, read, *, device):
    """Anchor smooth regions of the blended camera RGB to the full active Bayer image."""
    h, w = raw.shape
    if min(h, w) < 128 or shot + read == 0:
        return
    device = torch.device(device)
    # Consumer GPUs share memory with the model. Bound the FP32 fitting
    # workspace there, while allowing a 100 MP frame in one pass on a large GPU.
    block = 2048
    if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] >= 16 * 1024**3:
        block = 16384
    field, points = _correction_grid(rgb, raw, colors, shot, read, device, block)
    support = (field[0, 3] + field[0, 4]).cpu().numpy()
    if not support.any():
        return
    field = field[:, :4]
    for y in range(0, h, 256):
        stop = min(y + 256, h)
        first = max(0, y // 8 - 1)
        last = min(field.shape[2], (stop + 7) // 8 + 1)
        live = np.flatnonzero(support[first:last].any(axis=0))
        if not live.size:
            continue
        a = max(0, int(live[0]) - 1)
        b = min(field.shape[3], int(live[-1]) + 2)
        start_x, stop_x = a * 8, min(w, b * 8)
        if start_x >= stop_x:
            continue
        stripe = F.interpolate(
            field[:, :, first:last, a:b],
            scale_factor=8,
            mode="bilinear",
            align_corners=False,
        )[0]
        i = y - first * 8
        stripe = stripe[:, i : i + stop - y, : stop_x - start_x]
        _protect_points(stripe, points, y, start_x)
        patch = rgb[:, y:stop, start_x:stop_x]
        result = patch.to(device) * (1 - stripe[3:]) + stripe[:3]
        patch.copy_(result)

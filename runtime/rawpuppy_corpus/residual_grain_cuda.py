"""Native linear RGB grain attenuation from low-resolution local moments."""

import torch
import triton
import triton.language as tl

from .residual_grain import LUMINANCE_RETAINED, VARIANCE_FRACTION


@triton.jit
def _cells(
    rgb,
    gains,
    cells,
    height: tl.constexpr,
    width: tl.constexpr,
    stride: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
    group: tl.constexpr,
):
    cell = tl.program_id(0) * group + tl.arange(0, group)
    batch = tl.program_id(1)
    i = tl.arange(0, 64)
    y = tl.minimum((cell // cols)[:, None] * 8 + i[None, :] // 8, height - 1)
    x = tl.minimum((cell % cols)[:, None] * 8 + i[None, :] % 8, width - 1)
    base = rgb + batch * stride[0] + y * stride[2] + x * stride[3]
    red = tl.load(base) * tl.load(gains)
    green = tl.load(base + stride[1]) * tl.load(gains + 1)
    blue = tl.load(base + 2 * stride[1]) * tl.load(gains + 2)
    mean_r, mean_g, mean_b = tl.sum(red, 1) / 64, tl.sum(green, 1) / 64, tl.sum(blue, 1) / 64
    delta_r, delta_g, delta_b = (
        red - mean_r[:, None],
        green - mean_g[:, None],
        blue - mean_b[:, None],
    )
    luma = (delta_r + delta_g + delta_b) / 3
    # Center before squaring to resolve faint variation on bright backgrounds.
    var_gray = tl.sum(luma * luma, 1) / 64
    delta_r, delta_g, delta_b = delta_r - luma, delta_g - luma, delta_b - luma
    var_color = tl.sum(delta_r * delta_r + delta_g * delta_g + delta_b * delta_b, 1) / 192
    area = rows * cols
    out = cells + batch * 5 * area + cell
    valid = cell < area
    tl.store(out, mean_r, valid)
    tl.store(out + area, mean_g, valid)
    tl.store(out + 2 * area, mean_b, valid)
    tl.store(out + 3 * area, var_gray, valid)
    tl.store(out + 4 * area, var_color, valid)


@triton.jit
def _coefficients(
    cells,
    gains,
    coeff,
    shot,
    read,
    strength: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
    group: tl.constexpr,
):
    cell = tl.program_id(0) * group + tl.arange(0, group)
    batch = tl.program_id(1)
    area = rows * cols
    base = cells + batch * 5 * area
    valid = cell < area
    center_r, center_g, center_b = (
        tl.load(base + cell, valid, 0.0),
        tl.load(base + cell + area, valid, 0.0),
        tl.load(base + cell + 2 * area, valid, 0.0),
    )
    offset_r, offset_g, offset_b = (
        tl.full((group,), 0, tl.float32),
        tl.full((group,), 0, tl.float32),
        tl.full((group,), 0, tl.float32),
    )
    var_gray, var_color = tl.full((group,), 0, tl.float32), tl.full((group,), 0, tl.float32)
    # Combine within-cell variance and variation between neighboring cell means.
    for iy in tl.static_range(5):
        sy = tl.minimum(tl.maximum(cell // cols + iy - 2, 0), rows - 1)
        for ix in tl.static_range(5):
            sx = tl.minimum(tl.maximum(cell % cols + ix - 2, 0), cols - 1)
            pos = base + sy * cols + sx
            tap = ((1, 4, 6, 4, 1)[iy] * (1, 4, 6, 4, 1)[ix]) / 256.0
            delta_r, delta_g, delta_b = (
                tl.load(pos) - center_r,
                tl.load(pos + area) - center_g,
                tl.load(pos + 2 * area) - center_b,
            )
            gray = (delta_r + delta_g + delta_b) / 3.0
            offset_r += tap * delta_r
            offset_g += tap * delta_g
            offset_b += tap * delta_b
            var_gray += tap * (tl.load(pos + 3 * area) + gray * gray)
            var_color += tap * (
                tl.load(pos + 4 * area)
                + (
                    (delta_r - gray) * (delta_r - gray)
                    + (delta_g - gray) * (delta_g - gray)
                    + (delta_b - gray) * (delta_b - gray)
                )
                / 3.0
            )
    gray = (offset_r + offset_g + offset_b) / 3.0
    var_gray = tl.maximum(var_gray - gray * gray, 0.0)
    var_color = tl.maximum(
        var_color
        - (
            (offset_r - gray) * (offset_r - gray)
            + (offset_g - gray) * (offset_g - gray)
            + (offset_b - gray) * (offset_b - gray)
        )
        / 3.0,
        0.0,
    )
    mean_r, mean_g, mean_b = center_r + offset_r, center_g + offset_g, center_b + offset_b
    wr, wg, wb = tl.load(gains), tl.load(gains + 1), tl.load(gains + 2)
    noise = (
        strength
        / 3.0
        * (
            shot
            * (
                tl.maximum(mean_r, 0.0) * wr
                + tl.maximum(mean_g, 0.0) * wg
                + tl.maximum(mean_b, 0.0) * wb
            )
            + read * (wr * wr + wg * wg + wb * wb)
        )
    )
    w_gray = noise / (var_gray + noise + 1e-12)
    w_color = noise / (var_color + noise + 1e-12)
    common = (w_gray - w_color) * (mean_r + mean_g + mean_b) / 3.0
    out = coeff + batch * 5 * area + cell
    tl.store(out, w_color * mean_r + common, valid)
    tl.store(out + area, w_color * mean_g + common, valid)
    tl.store(out + 2 * area, w_color * mean_b + common, valid)
    tl.store(out + 3 * area, w_color, valid)
    tl.store(out + 4 * area, w_gray - w_color, valid)


@triton.jit
def _apply(
    rgb,
    gains,
    coeff,
    result,
    y_weight,
    fraction: tl.constexpr,
    height: tl.constexpr,
    width: tl.constexpr,
    stride: tl.constexpr,
    dest: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
    group: tl.constexpr,
):
    pixel = tl.program_id(0) * group + tl.arange(0, group)
    batch = tl.program_id(1)
    y, x = pixel // width, pixel % width
    sy, sx = (y + 0.5) / 8.0 - 0.5, (x + 0.5) / 8.0 - 0.5
    y0 = tl.floor(sy).to(tl.int32)
    x0 = tl.floor(sx).to(tl.int32)
    fy, fx = sy - y0, sx - x0
    low_y = tl.minimum(tl.maximum(y0, 0), rows - 1) * cols
    high_y = tl.minimum(tl.maximum(y0 + 1, 0), rows - 1) * cols
    low_x = tl.minimum(tl.maximum(x0, 0), cols - 1)
    high_x = tl.minimum(tl.maximum(x0 + 1, 0), cols - 1)
    valid = pixel < height * width
    rgb0 = rgb + batch * stride[0] + y * stride[2] + x * stride[3]
    out = result + batch * dest[0] + y * dest[2] + x * dest[3]
    r, g, blue = (
        tl.load(rgb0, valid, 0),
        tl.load(rgb0 + stride[1], valid, 0),
        tl.load(rgb0 + 2 * stride[1], valid, 0),
    )
    wr, wg, wb = tl.load(gains), tl.load(gains + 1), tl.load(gains + 2)
    gray = (r * wr + g * wg + blue * wb) / 3
    values = ()
    # Interpolate the affine transform at native pixel centers.
    for channel in tl.static_range(5):
        base = coeff + (batch * 5 + channel) * rows * cols
        p = tl.load(base + low_y + low_x)
        q = tl.load(base + low_y + high_x)
        s = tl.load(base + high_y + low_x)
        t = tl.load(base + high_y + high_x)
        u = tl.fma(q - p, fx, p)
        v = tl.fma(t - s, fx, s)
        values += (tl.fma(v - u, fy, u),)
    weight = values[3]
    common = values[4] * gray
    delta_r = values[0] - weight * r * wr - common
    delta_g = values[1] - weight * g * wg - common
    delta_b = values[2] - weight * blue * wb - common
    neutral = fraction * (
        tl.load(y_weight) * delta_r
        + tl.load(y_weight + 1) * delta_g
        + tl.load(y_weight + 2) * delta_b
    )
    tl.store(out, r + (delta_r - neutral) / wr, valid)
    tl.store(out + dest[1], g + (delta_g - neutral) / wg, valid)
    tl.store(out + 2 * dest[1], blue + (delta_b - neutral) / wb, valid)


def filter_tiles(rgb, gains, luma, shot, read):
    batch, _, height, width = rgb.shape
    rows, cols = triton.cdiv(height, 8), triton.cdiv(width, 8)
    cells = torch.empty((batch, 5, rows, cols), device=rgb.device, dtype=torch.float32)
    coeff = torch.empty_like(cells)
    output = torch.empty_like(rgb)
    with torch.cuda.device(rgb.device):
        _cells[(triton.cdiv(rows * cols, 8), batch)](
            rgb, gains, cells, height, width, rgb.stride(), rows, cols, 8
        )
        _coefficients[(triton.cdiv(rows * cols, 64), batch)](
            cells, gains, coeff, shot, read, VARIANCE_FRACTION, rows, cols, 64
        )
        _apply[(triton.cdiv(height * width, 256), batch)](
            rgb,
            gains,
            coeff,
            output,
            luma,
            LUMINANCE_RETAINED,
            height,
            width,
            rgb.stride(),
            output.stride(),
            rows,
            cols,
            256,
        )
    return output

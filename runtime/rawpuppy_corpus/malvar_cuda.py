"""Fused FP32 Malvar-He-Cutler interpolation for packed Bayer inference."""

import torch
import triton
import triton.language as tl


@triton.jit
def _interpolate(
    samples,
    colors,
    balance,
    output,
    height: tl.constexpr,
    width: tl.constexpr,
    sample_strides: tl.constexpr,
    color_strides: tl.constexpr,
    balance_strides: tl.constexpr,
    block: tl.constexpr,
):
    batch = tl.program_id(1)
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < height * width
    pixel = tl.minimum(index, height * width - 1)
    y, x = pixel // width, pixel % width
    samples += batch * sample_strides[0]
    colors += batch * color_strides[0]
    color = tl.load(colors + ((y % 2) * 2 + x % 2) * color_strides[1])
    first = colors + (y % 2) * 2 * color_strides[1]
    red_row = (tl.load(first) == 0) | (tl.load(first + color_strides[1]) == 0)
    if balance is not None:
        gains = balance + batch * balance_strides[0]
        red_gain = tl.maximum(tl.load(gains), 1e-6)
        green_gain = tl.maximum(tl.load(gains + balance_strides[1]), 1e-6)
        blue_gain = tl.maximum(tl.load(gains + 2 * balance_strides[1]), 1e-6)

    center = tl.full((block,), 0, tl.float32)
    green = tl.full((block,), 0, tl.float32)
    horizontal = tl.full((block,), 0, tl.float32)
    vertical = tl.full((block,), 0, tl.float32)
    diagonal = tl.full((block,), 0, tl.float32)
    # Only thirteen sites have nonzero coefficients in the four 5x5 filters.
    # Keep the row-major FP32 accumulation order of the reference convolution.
    for dy in tl.static_range(-2, 3):
        for dx in tl.static_range(-2, 3):
            if dx * dx + dy * dy <= 4:
                yy = tl.minimum(tl.abs(y + dy), 2 * height - 2 - (y + dy))
                xx = tl.minimum(tl.abs(x + dx), 2 * width - 2 - (x + dx))
                phase = (yy % 2) * 2 + xx % 2
                sample = tl.load(
                    samples
                    + phase * sample_strides[1]
                    + (yy // 2) * sample_strides[2]
                    + (xx // 2) * sample_strides[3]
                ).to(tl.float32)
                if balance is not None:
                    label = tl.load(colors + phase * color_strides[1])
                    sample *= tl.where(
                        label == 0, red_gain, tl.where(label == 1, green_gain, blue_gain)
                    )
                if dx == 0 and dy == 0:
                    center = sample
                    green = tl.fma(sample, 0.5, green)
                    horizontal = tl.fma(sample, 0.625, horizontal)
                    vertical = tl.fma(sample, 0.625, vertical)
                    diagonal = tl.fma(sample, 0.75, diagonal)
                elif dx * dx + dy * dy == 1:
                    green = tl.fma(sample, 0.25, green)
                    if dy == 0:
                        horizontal = tl.fma(sample, 0.5, horizontal)
                    else:
                        vertical = tl.fma(sample, 0.5, vertical)
                elif dx * dx + dy * dy == 2:
                    horizontal = tl.fma(sample, -0.125, horizontal)
                    vertical = tl.fma(sample, -0.125, vertical)
                    diagonal = tl.fma(sample, 0.25, diagonal)
                else:
                    green = tl.fma(sample, -0.125, green)
                    diagonal = tl.fma(sample, -0.1875, diagonal)
                    if dy == 0:
                        horizontal = tl.fma(sample, -0.125, horizontal)
                        vertical = tl.fma(sample, 0.0625, vertical)
                    else:
                        horizontal = tl.fma(sample, 0.0625, horizontal)
                        vertical = tl.fma(sample, -0.125, vertical)

    red = tl.where(
        color == 0, center, tl.where(color == 2, diagonal, tl.where(red_row, horizontal, vertical))
    )
    blue = tl.where(
        color == 2, center, tl.where(color == 0, diagonal, tl.where(red_row, vertical, horizontal))
    )
    green = tl.where(color == 1, center, green)
    if balance is not None:
        red = tl.div_rn(red, red_gain)
        green = tl.div_rn(green, green_gain)
        blue = tl.div_rn(blue, blue_gain)
    dest = output + batch * 3 * height * width + index
    tl.store(dest, red, valid)
    tl.store(dest + height * width, green, valid)
    tl.store(dest + 2 * height * width, blue, valid)


def malvar(packed, colors, wb=None):
    """Interpolate a batch of ordinary 2×2 Bayer patterns on the input device."""
    batch, phases, cell_h, cell_w = packed.shape
    if phases != 4 or min(cell_h, cell_w) < 2:
        raise ValueError("Malvar interpolation requires four phases and at least a 4×4 mosaic")
    height, width = 2 * cell_h, 2 * cell_w
    colors = colors.reshape(-1, 4).expand(batch, -1)
    if wb is not None:
        wb = torch.as_tensor(wb, device=packed.device, dtype=torch.float32).reshape(-1, 3)
        wb = wb.expand(batch, -1)
    result = packed.new_empty((batch, 3, height, width), dtype=torch.float32)
    with torch.cuda.device(packed.device):
        _interpolate[(triton.cdiv(height * width, 128), batch)](
            packed,
            colors,
            wb,
            result,
            height,
            width,
            packed.stride(),
            colors.stride(),
            wb.stride() if wb is not None else (),
            128,
            enable_fp_fusion=False,
        )
    return result

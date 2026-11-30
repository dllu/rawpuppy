"""FP32 measurement projection for the full-resolution, physically anchored RGB trunk."""

import torch
import triton
import triton.language as tl

from .pretrained_rgb import PackedMeasurementCondition


@triton.jit
def _project(
    condition,
    weights,
    bias,
    result,
    height: tl.constexpr,
    width: tl.constexpr,
    batch_stride: tl.constexpr,
    channel_stride: tl.constexpr,
    row_stride: tl.constexpr,
    column_stride: tl.constexpr,
    block: tl.constexpr,
    rgb,
    noise,
    head_weights,
    rgb_strides: tl.constexpr,
    noise_strides: tl.constexpr,
    head_strides: tl.constexpr,
    colors,
    color_strides: tl.constexpr,
    metadata,
):
    pixels = tl.program_id(0) * block + tl.arange(0, block)
    batch = tl.program_id(1)
    channels = tl.arange(0, 64)
    valid = pixels < height * width
    source = condition + batch * batch_stride
    if colors is not None:
        y, x = pixels // width, pixels % width
        phase = (y % 2) * 2 + x % 2
        color = tl.load(colors + batch * color_strides[0] + phase * color_strides[1]).to(tl.int32)
        measured = tl.load(
            source + phase * channel_stride + (y // 2) * row_stride + (x // 2) * column_stride,
            valid,
            0,
        )
    else:
        offsets = pixels // width * row_stride + pixels % width * column_stride
        red = tl.load(source + 3 * channel_stride + offsets, valid, 0) > 0
        blue = tl.load(source + 5 * channel_stride + offsets, valid, 0) > 0
        color = tl.where(red, 0, tl.where(blue, 2, 1))
        measured = tl.load(source + color * channel_stride + offsets, valid, 0)

    # Each pixel has one observed channel and one matching unit CFA mask.
    columns = weights + channels * 21
    signal_weight = tl.load(columns[None, :] + color[:, None])
    mask_weight = tl.load(columns[None, :] + 3 + color[:, None])
    # The dense FP32 projection rounds the measurement product before adding
    # the mask. Fusing these two operations can change a downstream FP16 tile.
    accum = measured[:, None] * signal_weight + mask_weight
    # Photometric anchors, WB and camera matrix are constant across each tile.
    # Keep the dense convolution's order and add the bias last.
    for channel in tl.static_range(6, 21):
        if metadata is not None:
            value = tl.load(metadata + batch * 15 + channel - 6)
        else:
            value = tl.load(source + channel * channel_stride)
        weight = tl.load(columns + channel)
        accum = tl.fma(value, weight[None, :], accum)
    accum += tl.load(bias + channels)[None, :]
    if head_weights is not None:
        head = tl.full((block, 64), 0, tl.float32)
        for dy in tl.static_range(3):
            for dx in tl.static_range(3):
                y = pixels // width + dy - 1
                x = pixels % width + dx - 1
                inside = valid & (x >= 0) & (y >= 0) & (x < width) & (y < height)
                for c in tl.static_range(4):
                    if c == 3:
                        v = tl.load(
                            noise
                            + batch * noise_strides[0]
                            + y * noise_strides[2]
                            + x * noise_strides[3],
                            inside,
                            0,
                        )
                    else:
                        v = tl.load(
                            rgb
                            + batch * rgb_strides[0]
                            + c * rgb_strides[1]
                            + y * rgb_strides[2]
                            + x * rgb_strides[3],
                            inside,
                            0,
                        )
                    weight = tl.load(
                        head_weights
                        + channels * head_strides[0]
                        + c * head_strides[1]
                        + dy * head_strides[2]
                        + dx * head_strides[3]
                    )
                    head = tl.fma(v[:, None], weight[None, :], head)
        accum = head + accum
    destination = result + ((batch * height * width + pixels[:, None]) * 64 + channels[None, :])
    tl.store(destination, accum, valid[:, None])


def project_measurements(adapter, condition):
    """Project the anchored 21-channel condition into the native NHWC head."""
    return project_input_head(adapter, condition, None, None, None)


def project_input_head(adapter, condition, rgb, noise, head_weights):
    """Optionally add the native 3x3 input convolution, with FP32 rounding."""

    colors = metadata = None
    if isinstance(condition, PackedMeasurementCondition):
        condition, colors, metadata = condition
        batch, _, cell_h, cell_w = condition.shape
        height, width = 2 * cell_h, 2 * cell_w
    else:
        batch, _, height, width = condition.shape
    result = torch.empty(
        (batch, 64, height, width),
        dtype=torch.float32,
        device=condition.device,
        memory_format=torch.channels_last,
    )
    block = 32
    with torch.cuda.device(condition.device):
        _project[(triton.cdiv(height * width, block), batch)](
            condition,
            adapter.weight,
            adapter.bias,
            result,
            height,
            width,
            *condition.stride(),
            block,
            rgb,
            noise,
            head_weights,
            rgb.stride() if rgb is not None else (),
            noise.stride() if noise is not None else (),
            head_weights.stride() if head_weights is not None else (),
            colors,
            colors.stride() if colors is not None else (),
            metadata,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return result

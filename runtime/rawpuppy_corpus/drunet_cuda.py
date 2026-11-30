"""Native RGB output convolution for the TensorRT DRUNet."""

import torch
import triton
import triton.language as tl


@triton.jit
def _output_rgb(
    hidden,
    skip,
    weights,
    rgb,
    height: tl.constexpr,
    width: tl.constexpr,
    hidden_strides: tl.constexpr,
    skip_strides: tl.constexpr,
    weight_strides: tl.constexpr,
    block: tl.constexpr,
    fp16_inputs: tl.constexpr,
):
    pixel = tl.program_id(0) * block + tl.arange(0, block)
    batch = tl.program_id(1)
    channel = tl.arange(0, 64)
    out = tl.arange(0, 16)
    acc = tl.full((block, 16), 0, tl.float32)
    for tap in range(9):
        dy, dx = tap // 3, tap % 3
        y = pixel // width + dy - 1
        x = pixel % width + dx - 1
        inside = (pixel < height * width) & (y >= 0) & (y < height) & (x >= 0) & (x < width)
        fp = batch * hidden_strides[0] + y * hidden_strides[2] + x * hidden_strides[3]
        sp = batch * skip_strides[0] + y * skip_strides[2] + x * skip_strides[3]
        feature = tl.load(
            hidden + fp[:, None] + channel[None, :] * hidden_strides[1], inside[:, None], 0
        )
        native = tl.load(
            skip + sp[:, None] + channel[None, :] * skip_strides[1], inside[:, None], 0
        )
        wp = out[None, :] * weight_strides[0] + channel[:, None] * weight_strides[1]
        weight = tl.load(
            weights + wp + dy * weight_strides[2] + dx * weight_strides[3], out[None, :] < 3, 0
        )
        # Carry the FP32 accumulator through every tap. Summing separately
        # rounded per-tap convolutions would change the native RGB result.
        summed = feature.to(tl.float32) + native
        if fp16_inputs:
            acc = tl.dot(summed.to(tl.float16), weight.to(tl.float16), acc)
        else:
            acc = tl.dot(summed, weight, acc, input_precision="ieee")
    dst = (batch * height * width + pixel)[:, None] * 3 + out[None, :]
    tl.store(rgb + dst, acc, (pixel[:, None] < height * width) & (out[None, :] < 3))


def output_rgb(hidden, skip, weights, *, fp16_inputs=False):
    """Add the native skip in FP32 and convolve 64 channels into camera RGB."""
    batch, _, height, width = hidden.shape
    rgb = torch.empty(
        (batch, 3, height, width),
        device=hidden.device,
        dtype=torch.float32,
        memory_format=torch.channels_last,
    )
    block = 256
    with torch.cuda.device(hidden.device):
        _output_rgb[(triton.cdiv(height * width, block), batch)](
            hidden,
            skip,
            weights,
            rgb,
            height,
            width,
            hidden.stride(),
            skip.stride(),
            weights.stride(),
            block,
            fp16_inputs,
            num_warps=4,
            num_stages=1,
        )
    return rgb

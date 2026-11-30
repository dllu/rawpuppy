"""Fused CUDA inference for the expectation-table inverse."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _table_inverse(
    source,
    destination,
    expected,
    means,
    root_q: tl.float64,
    shot: tl.float64,
    count,
    table_size: tl.constexpr,
    block: tl.constexpr,
):
    pixels = tl.program_id(0) * block + tl.arange(0, block)
    z = tl.load(source + pixels, mask=pixels < count, other=0).to(tl.float64)

    # Find the bracketing samples, clamping to the first/last interval for extrapolation.
    low = tl.full((block,), 1, tl.int32)
    high = tl.full((block,), table_size - 1, tl.int32)
    for _ in tl.static_range((table_size - 1).bit_length()):
        mid = (low + high) // 2
        advance = tl.load(expected + mid) < z
        low = tl.where(advance, tl.minimum(mid + 1, high), low)
        high = tl.where(advance, high, mid)

    left = tl.load(expected + low - 1)
    right = tl.load(expected + low)
    mean_left = tl.load(means + low - 1)
    mean_right = tl.load(means + low)
    interpolated = mean_left + (z - left) / (right - left) * (mean_right - mean_left)

    end = tl.load(expected + table_size - 1)
    anchor = end * root_q + end * end * 0.25
    algebraic = z * root_q + z * z * 0.25
    correction = tl.load(means + table_size - 1) - anchor - 0.25
    tail = algebraic + 0.25 + correction * anchor / tl.maximum(algebraic, anchor)
    result = tl.where(z > end, tail, interpolated) * shot
    tl.store(destination + pixels, result, mask=pixels < count)


def inverse_table(transform, stabilized):
    """Input must be dense in memory order, including packed channels-last images."""
    result = torch.empty_like(stabilized, dtype=torch.float32)
    block = 256
    with torch.cuda.device(stabilized.device):
        _table_inverse[(triton.cdiv(stabilized.numel(), block),)](
            stabilized,
            result,
            transform.expected,
            transform.means,
            math.sqrt(transform.q),
            transform.shot,
            stabilized.numel(),
            transform.means.numel(),
            block,
            enable_fp_fusion=False,
        )
    return result

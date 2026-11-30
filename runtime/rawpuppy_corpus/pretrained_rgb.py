"""Pretrained RGB restoration trunk adapted to spatially conditioned Bayer data.

The weight-compatible DRUNet topology is adapted from Noise2VST's implementation
at 02b839dae08e6304441ef9e5b3452262c36c4550, inspired by KAIR/DPIR.
Copyright (c) 2025 Sebastien Herbreteau; copyright (c) 2019 Kai Zhang.
MIT notices: runtime/licenses/{Noise2VST-LICENSE,KAIR-LICENSE}.

The physical feature construction, per-image normalization, measurement/camera
adapter and DINO fusion are this project's experimental joint reconstruction.
This is a single-pass trainable model, not the frozen GAT/HQS comparator.
"""

import math
from collections import OrderedDict
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .precision import ieee_fp32


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.res = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.res(x)


def omitted_residual_blocks(retained):
    """Names keep their original DRUNet indices across pruning and serialization."""
    stages = ("m_down1", "m_down2", "m_down3", "m_body", "m_up3", "m_up2", "m_up1")
    blocks = {
        f"{stage}.{index}"
        for stage in stages
        for index in (range(1, 5) if stage.startswith("m_up") else range(4))
    }
    if retained is None:
        return set()
    if not retained or len(set(retained)) != len(retained) or set(retained) - blocks:
        raise ValueError("Expected unique DRUNet residual block names from the parent")
    return blocks.difference(retained)


class RgbRestorationTrunk(nn.Module):
    """Original RGB DRUNet tensor names/topology for strict pretrained loading.

    Inputs are already normalized and padded to multiples of eight. Noise can
    vary spatially. Optional offsets start at zero in the joint model.
    """

    def __init__(
        self, *, hidden_autocast=False, middle_skip_fp32=False, retained_blocks=None
    ):
        super().__init__()
        self.trt_engine = None
        self.fast_output_rgb = None
        self.hidden_autocast = hidden_autocast
        self.middle_skip_fp32 = middle_skip_fp32
        self.m_head = nn.Conv2d(4, 64, 3, padding=1, bias=False)
        omitted = omitted_residual_blocks(retained_blocks)

        def residuals(stage, channels, indices):
            return [
                (str(i), ResidualBlock(channels))
                for i in indices
                if f"{stage}.{i}" not in omitted
            ]

        for level, (a, b) in enumerate(zip((64, 128, 256), (128, 256, 512)), 1):
            setattr(
                self,
                f"m_down{level}",
                nn.Sequential(
                    OrderedDict(
                        residuals(f"m_down{level}", a, range(4))
                        + [("4", nn.Conv2d(a, b, 2, stride=2, bias=False))]
                    )
                ),
            )
            setattr(
                self,
                f"m_up{level}",
                nn.Sequential(
                    OrderedDict(
                        [("0", nn.ConvTranspose2d(b, a, 2, stride=2, bias=False))]
                        + residuals(f"m_up{level}", a, range(1, 5))
                    )
                ),
            )
        self.m_body = nn.Sequential(OrderedDict(residuals("m_body", 512, range(4))))
        self.m_tail = nn.Conv2d(64, 3, 3, padding=1, bias=False)

    def forward(
        self,
        rgb,
        noise,
        *,
        head_offset=None,
        middle_offset=None,
        encoder_offsets=None,
        return_features=False,
        prepared_head=None,
    ):
        # Preserve weak native RGB variations through the first skip even when
        # deep features use BF16/FP16. Absolute RGB is projected in IEEE FP32.
        x1 = prepared_head
        if x1 is None:
            with torch.autocast(rgb.device.type, enabled=False), ieee_fp32():
                x1 = self.m_head(torch.cat((rgb.float(), noise.float()), dim=1))
                if head_offset is not None:
                    x1 = x1 + head_offset.float()
        elif head_offset is not None:
            raise ValueError(
                "A prepared DRUNet head already includes its measurement offset"
            )
        if (
            self.trt_engine is not None
            and not self.training
            and encoder_offsets is not None
            and middle_offset is not None
            and self.trt_engine.accepts(x1)
        ):
            (x,) = self.trt_engine(x1, *encoder_offsets, middle_offset)
            if self.fast_output_rgb is not None and not return_features:
                return self.fast_output_rgb(x, x1, self.m_tail.weight)
        else:
            x = self.hidden(x1, middle_offset, encoder_offsets)
        with torch.autocast(rgb.device.type, enabled=False), ieee_fp32():
            features = x.float() + x1
            prediction = self.m_tail(features)
            return (prediction, features) if return_features else prediction

    def hidden(self, x1, middle_offset, encoder_offsets):
        hidden = x1
        if self.hidden_autocast and torch.is_autocast_enabled(x1.device.type):
            # Keep the original FP32 head for the final native skip. Only the
            # hidden encoder branch follows the active CNN autocast dtype.
            hidden = hidden.to(torch.get_autocast_dtype(x1.device.type))
        x2 = self.m_down1(hidden)
        if encoder_offsets is not None:
            # Keep the same hidden/skip dtype as the no-context control. In
            # particular, zero feature gates must not introduce FP32 promotion.
            x2 = x2 + encoder_offsets[0].to(x2.dtype)
        x3 = self.m_down2(x2)
        if encoder_offsets is not None:
            x3 = x3 + encoder_offsets[1].to(x3.dtype)
        x4 = self.m_down3(x3)
        if self.middle_skip_fp32:
            # Match the FP32 promotion supplied by a DINO offset, even when
            # that branch is absent. Convolutions still follow the outer AMP.
            x4 = x4.float()
        if middle_offset is not None:
            x4 = x4 + middle_offset
        x = self.m_up3(self.m_body(x4) + x4)
        x = self.m_up2(x + x3)
        x = self.m_up1(x + x2)
        return x


class PackedMeasurementCondition(NamedTuple):
    samples: torch.Tensor
    colors: torch.Tensor
    metadata: torch.Tensor


def physical_rgb_features(packed, colors, wb, matrix, rgb, vst, packed_condition):
    """Condition the trunk on stabilized measurements, Bayer phase and camera photometry."""
    with torch.autocast(packed.device.type, enabled=False), ieee_fp32():
        packed, rgb = packed.float(), rgb.float()
        batch, _, h, w = packed.shape
        offset = rgb.amin((1, 2, 3), keepdim=True)
        # The generalized Anscombe transform gives unit variance. The trained
        # normalization has an eight-sigma floor, including for constant tiles.
        span = (rgb.amax((1, 2, 3), keepdim=True) - offset).clamp_min(8)
        normalized = (rgb - offset) / span
        unit = torch.ones_like(offset)
        noise = (unit / span).expand(-1, -1, 2 * h, 2 * w)
        # Build dense measurements before the anchors to preserve backward addition order.
        if not packed_condition:
            phase_masks = F.one_hot(colors, 3).transpose(1, 2)[..., None, None].float()
            mask = F.pixel_shuffle(
                phase_masks.expand(-1, -1, -1, h, w).reshape(batch, 12, h, w), 2
            )
            measured = F.pixel_shuffle(
                (phase_masks * packed[:, None]).reshape(batch, 12, h, w), 2
            )
            measured = (measured - offset * mask) / span
        camera = torch.cat(
            (wb.float().clamp_min(1e-6).log2(), matrix.float().flatten(1)), dim=1
        )
        black = -offset / span
        white = (vst(unit) - offset) / span
        family = torch.full_like(black, math.log1p(vst.read_e) / 3)
        noise_condition = torch.cat((black.asinh(), white.asinh(), family), dim=1)
        if packed_condition:
            # In the anchored projection only one observed value and its CFA
            # label vary per pixel. Camera and photometry values are per image.
            metadata = torch.cat((noise_condition.flatten(1), camera), dim=1)
            condition = PackedMeasurementCondition(
                (packed - offset) / span, colors, metadata
            )
            return normalized, noise, condition, offset, span
        condition = torch.cat(
            (
                measured,
                mask,
                noise_condition.expand(-1, -1, 2 * h, 2 * w),
                camera[:, :, None, None].expand(-1, -1, 2 * h, 2 * w),
            ),
            dim=1,
        )
        return normalized, noise, condition, offset, span

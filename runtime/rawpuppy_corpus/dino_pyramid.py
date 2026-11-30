"""Frozen DINOv3 ConvNeXt features fused into three restoration resolutions."""

import torch
from torch import nn
from torch.nn import functional as F


class _PinnedBackbone(nn.Module):
    """Load eager ConvNeXt weights only when a validated TensorRT engine cannot serve a tile."""

    def __init__(self, config, metadata):
        super().__init__()
        from types import SimpleNamespace

        self.model_id = config.dino_model
        self.revision = config.dino_revision
        self.config = SimpleNamespace(**{**metadata, "_commit_hash": self.revision})
        self.register_buffer("_placement", torch.empty(0), persistent=False)
        self.eager = None

    def _load(self):
        if self.eager is None:
            from transformers import AutoModel

            with torch.random.fork_rng(devices=[]):
                eager = AutoModel.from_pretrained(self.model_id, revision=self.revision)
            eager.requires_grad_(False).eval().to(self._placement)
            if self._placement.is_cuda:
                eager.to(memory_format=torch.channels_last)
            self.eager = eager
        return self.eager

    @property
    def stages(self):
        # The TensorRT graph builder reads stages only on a missing or invalid plan.
        return self._load().stages

    def forward(self, *args, **kwargs):
        return self._load()(*args, **kwargs)


def pinned_inference_backbone(config):
    """Only immutable Hub snapshots with locally available configuration can be deferred."""
    import json
    import re
    from pathlib import Path

    if Path(config.dino_model).is_dir() or not re.fullmatch(
        r"[0-9a-f]{40}", config.dino_revision or ""
    ):
        return None
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(
        config.dino_model, "config.json", revision=config.dino_revision
    )
    if not isinstance(path, str):
        return None
    metadata = json.loads(Path(path).read_text())
    if (
        metadata.get("model_type") != "dinov3_convnext"
        or not {"hidden_sizes", "hidden_act"} <= metadata.keys()
    ):
        return None
    return _PinnedBackbone(config, metadata)


class DinoPyramidContext(nn.Module):
    """A small top-down pyramid around an unchanged pretrained encoder.

    Four native feature maps feed lateral projections and top-down addition.
    The first three pyramid levels provide offsets at half, quarter and eighth
    sensor resolution. Zero gates initially preserve the restoration trunk.
    Padding is removed by cropping, never by squeezing its extent into an ROI.
    """

    def __init__(self, config, *, backbone=None):
        super().__init__()
        self.trt_engine = None
        self.trt_half_engine = None
        if backbone is None:
            from transformers import AutoModel

            backbone = AutoModel.from_pretrained(
                config.dino_model, revision=config.dino_revision
            )
        self.backbone = backbone
        if getattr(self.backbone.config, "model_type", None) != "dinov3_convnext":
            raise ValueError("ConvNeXt pyramid requires a DINOv3 ConvNeXt backbone")
        widths = self.backbone.config.hidden_sizes
        if len(widths) != 4:
            raise ValueError("ConvNeXt pyramid requires four encoder stages")
        config.dino_revision = (
            getattr(self.backbone.config, "_commit_hash", None) or config.dino_revision
        )
        self.backbone.requires_grad_(False).eval()
        width = 64
        self.laterals = nn.ModuleList(nn.Conv2d(c, width, 1) for c in widths)
        self.smooth = nn.ModuleList(
            nn.Conv2d(width, width, 3, padding=1) for _ in widths[:3]
        )
        self.projections = nn.ModuleList(
            nn.Conv2d(width, c, 1) for c in (128, 256, 512)
        )
        self.gates = nn.ParameterList(
            nn.Parameter(torch.zeros(1, c, 1, 1)) for c in (128, 256, 512)
        )
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, preview, size, *, half_preview=False):
        h, w = preview.shape[-2:]
        if (size[0] * 8, size[1] * 8) != (h + -h % 8, w + -w % 8):
            raise ValueError(
                "ConvNeXt pyramid expects the native RGB trunk's padded extent"
            )
        if half_preview:
            if h % 16 or w % 16:
                raise ValueError(
                    "Half DINO previews require aligned tiles without late refinement"
                )
            preview = F.avg_pool2d(preview, 2)
            offsets = self._pyramid(
                preview, (size[0] // 2, size[1] // 2), self.trt_half_engine
            )
            return tuple(
                F.interpolate(
                    value, scale_factor=2, mode="bilinear", align_corners=False
                )
                for value in offsets
            )
        return self._pyramid(preview, size, self.trt_engine)

    def _pyramid(self, preview, size, engine):
        h, w = preview.shape[-2:]
        preview = F.pad(preview, (0, -w % 32, 0, -h % 32), mode="replicate")
        with torch.no_grad():
            pixels = (preview - self.mean) / self.std
            if engine is not None and not self.training and engine.accepts(pixels):
                features = engine(pixels)
            else:
                # HF returns the input followed by four BCHW stage outputs.
                features = self.backbone(
                    pixel_values=pixels, output_hidden_states=True
                ).hidden_states[1:]
        pyramid = [lateral(x) for lateral, x in zip(self.laterals, features)]
        for index in range(2, -1, -1):
            pyramid[index] = pyramid[index] + F.interpolate(
                pyramid[index + 1], scale_factor=2, mode="bilinear", align_corners=False
            )
        offsets = []
        for index, (smooth, projection, gate) in enumerate(
            zip(self.smooth, self.projections, self.gates)
        ):
            # Upsample in the padded coordinate system, then remove its tail.
            # Direct resize to the trunk's smaller extent would warp rectangles.
            offset = F.interpolate(
                projection(smooth(pyramid[index])),
                scale_factor=2,
                mode="bilinear",
                align_corners=False,
            )
            factor = 4 // (2**index)
            offsets.append(offset[..., : size[0] * factor, : size[1] * factor] * gate)
        return tuple(offsets)

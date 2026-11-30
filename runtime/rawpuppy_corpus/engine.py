"""Inference-only Native Corpus 100k deployment. Inputs and predictions are linear camera light."""

import hashlib
import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from torch import nn

from .cfa import malvar, pack
from .color import render
from .dino_pyramid import DinoPyramidContext, pinned_inference_backbone
from .flat_field import correct_flat_shading
from .precision import amp_context
from .pretrained_rgb import RgbRestorationTrunk, physical_rgb_features
from .residual_grain import prepare_grain_filter
from .tiles import (
    _allows_half_preview,
    _CudaTilePipeline,
    _normalize_tile_blend,
    _pad_bayer,
    positions,
)
from .vst import GeneralizedAnscombe, fused_table_inverse

CHECKPOINT = "8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d"


class Corpus(nn.Module):
    def __init__(self, use_trt):
        super().__init__()
        self.vulkan = None
        path = Path(__file__).with_name("native-corpus-100k.safetensors")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != CHECKPOINT:
                raise ValueError("Native Corpus checkpoint checksum mismatch")
        with safe_open(path, framework="pt") as archive:
            cfg = self.config = SimpleNamespace(
                **json.loads(archive.metadata()["model_config"])
            )
            self.context = DinoPyramidContext(
                cfg, backbone=pinned_inference_backbone(cfg) if use_trt else None
            )
            rgb = self.pretrained_rgb = nn.Module()
            rgb.physical_anchors, rgb.center_camera_matrix = True, False
            rgb.fast_malvar = rgb.fast_measurement_projection = rgb.fast_input_head = (
                None
            )
            rgb.network = RgbRestorationTrunk(
                middle_skip_fp32=True, retained_blocks=cfg.rgb_retained_blocks
            )
            rgb.measurement_adapter = nn.Conv2d(21, 64, 1)
            names = archive.keys()
            missing, extra = self.load_state_dict(
                {k: archive.get_tensor(k) for k in names}, strict=False
            )
            if extra or any(not k.startswith("context.backbone.") for k in missing):
                raise ValueError("Incompatible Native Corpus weights")

    def forward(self, packed, colors, wb, matrix, vst, half_preview):
        rgb = self.pretrained_rgb
        interpolate = rgb.fast_malvar or malvar
        preview = interpolate(packed, colors, wb)
        stabilized = vst(packed)
        base = interpolate(stabilized, colors, None)
        normalized, noise, condition, offset, span = physical_rgb_features(
            stabilized,
            colors,
            wb,
            matrix,
            base,
            vst,
            packed_condition=rgb.fast_measurement_projection is not None,
        )
        preview = render(preview, wb, matrix)
        if self.vulkan is not None:
            prediction = self.vulkan(normalized, noise, condition, preview)
            return vst.inverse(prediction * span + offset)
        prepared_head = head_offset = None
        with torch.autocast(packed.device.type, enabled=False):
            if rgb.fast_input_head is not None:
                prepared_head = rgb.fast_input_head(
                    rgb.measurement_adapter,
                    condition,
                    normalized,
                    noise,
                    rgb.network.m_head.weight,
                )
            elif rgb.fast_measurement_projection is not None:
                head_offset = rgb.fast_measurement_projection(
                    rgb.measurement_adapter, condition
                )
            else:
                head_offset = rgb.measurement_adapter(condition)
        offsets = self.context(
            preview,
            (normalized.shape[-2] // 8, normalized.shape[-1] // 8),
            half_preview=half_preview,
        )
        prediction = rgb.network(
            normalized,
            noise,
            head_offset=head_offset,
            middle_offset=offsets[2],
            encoder_offsets=offsets[:2],
            prepared_head=prepared_head,
        )
        return vst.inverse(prediction.float() * span + offset)


class Engine:
    def __init__(self, root, *, trt=True, trt_tile=None, vulkan=True):
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("high")
        if torch.cuda.is_available():
            device = "cuda"  # CUDA and ROCm both expose this API
        elif torch.backends.mps.is_available():
            device = "mps"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = "xpu"
        else:
            device = "cpu"
        self.device = torch.device(device)
        self.trt = bool(
            trt
            and device == "cuda"
            and torch.version.cuda
            and importlib.util.find_spec("tensorrt")
        )
        self.fused = bool(self.trt and importlib.util.find_spec("triton"))
        self.model = Corpus(self.trt).eval().to(self.device)
        self.tile = 768 if device == "mps" else 512
        if device in {"cuda", "mps"}:
            self.model.to(memory_format=torch.channels_last)
        if self.trt:
            from .trt_inference import prepare_tensorrt

            total = torch.cuda.get_device_properties(0).total_memory
            self.tile = trt_tile or (1472 if total >= 8 * 1024**3 else 512)
            prepare_tensorrt(
                self.model,
                {"loaded_sha256": CHECKPOINT},
                root / "plans",
                tile=self.tile,
                batch_size=1,
                precision="float16",
                fp16_encoder=True,
                adaptive_preview=True,
                mixed_output=self.fused,
            )
        self.label = (
            "TensorRT"
            if self.trt
            else ("ROCm" if torch.version.hip and device == "cuda" else device)
        )
        if device == "cpu" and vulkan and importlib.util.find_spec("ncnn"):
            from .vulkan import VulkanNetwork, device_index

            index = device_index()
            if index is not None:
                self.model.vulkan = VulkanNetwork(root, self.model, self.tile, index)
                self.label = "Vulkan"
                self.model.context = None
                self.model.pretrained_rgb.network = None
                self.model.pretrained_rgb.measurement_adapter = None

    @torch.inference_mode()
    def restore(self, raw, colors, wb, matrix, iso, progress=None):
        device, tile = self.device, self.tile
        # The upstream nominal ISO prior uses shot 2e-5 and read variance 1.6e-9 at ISO 100.
        shot = 2e-7 * iso
        read = (4e-7 * iso) ** 2
        vst = GeneralizedAnscombe(shot, read)
        if device.type in {"mps", "xpu"}:
            vst.float()  # Metal and some integrated Intel GPUs lack FP64
        vst.to(device)
        raw = torch.from_numpy(raw)
        h, w = raw.shape
        tile = (
            tile
            if self.trt or self.model.vulkan is not None
            else min(tile, max(32, (max(h, w) + 31) // 32 * 32))
        )
        mosaic = _pad_bayer(raw, max(tile, h + h % 2), max(tile, w + w % 2))
        adaptive = self.trt or (device.type == "mps" and min(h, w) >= tile)
        overlap = 16 if adaptive else min(64, tile // 4)
        stride = tile - overlap
        rows, cols = [positions(n, tile, stride) for n in mosaic.shape]
        coords = [(y, x) for y in rows for x in cols]
        native = {
            (y, x)
            for y, x in coords
            if adaptive
            and not _allows_half_preview([mosaic[y : y + tile, x : x + tile].numpy()])
        }
        if len(native) > 16:
            native.clear()
        edge = torch.hann_window(tile, periodic=False).clamp_min(0.02)
        dist = torch.arange(tile) + 0.5
        edge *= (
            (
                (torch.minimum(dist, dist.flip((0,))) / min(16, overlap / 2)).clamp_max(
                    1
                )
                * (torch.pi / 2)
            )
            .sin()
            .square()
        )
        weight = edge[:, None] * edge[None, :]
        accum = torch.zeros(3, *mosaic.shape)
        wb = torch.tensor(wb, device=device).reshape(1, 3)
        matrix = torch.tensor(matrix, device=device).reshape(1, 3, 3)
        phases = torch.tensor(colors, device=device).reshape(1, 4)
        grain = prepare_grain_filter(wb, matrix, device, shot, read)
        pipeline = (
            _CudaTilePipeline.allocate(1, tile, device)
            if self.trt and len(coords) > 1
            else None
        )

        def blend(ready):
            if ready is not None:
                batch, (y, x) = ready
                accum[:, y : y + tile, x : x + tile].add_(batch[0] * weight)

        if self.trt:
            self.model.trt_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.model.trt_stream) if self.trt else nullcontext():
            for number, (y, x) in enumerate(coords, 1):
                patch = mosaic[y : y + tile, x : x + tile]
                pixels = (
                    pipeline.upload([patch])
                    if pipeline
                    else patch[None, None].to(device)
                )
                packed = pack(pixels)
                if device.type == "cuda":
                    packed = packed.contiguous(memory_format=torch.channels_last)
                with (
                    amp_context(device, device.type != "cpu", dtype="float16"),
                    fused_table_inverse() if self.fused else nullcontext(),
                ):
                    output = self.model(
                        packed,
                        phases,
                        wb,
                        matrix,
                        vst,
                        adaptive and (y, x) not in native,
                    )
                output = grain(output.float())
                blend(
                    pipeline.queue(output, (y, x))
                    if pipeline
                    else (output.cpu(), (y, x))
                )
                if progress is not None:
                    progress(number, len(coords))
            if pipeline:
                blend(pipeline.receive())
        _normalize_tile_blend(accum, weight, rows, cols)
        result = accum[:, :h, :w]
        correct_flat_shading(
            result, raw, colors, shot, read, origin=(0, 0), device=device
        )
        return result.permute(1, 2, 0).numpy()

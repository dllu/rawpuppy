"""AI joint demosaicing and denoising. Inputs and predictions are linear camera light."""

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
from .flat_field import restore_smooth_regions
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
from .weights import QUALITY_HASH

CHECKPOINTS = {
    "fast": "8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d",
    "quality": QUALITY_HASH,
    "direct-ca": "288d93c4792f3050c33792cde8278afae80e9efe2335e20fd1a33c17e2ab71f7",
}


class Corpus(nn.Module):
    def __init__(self, path, preset, use_trt):
        super().__init__()
        self.vulkan = None
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != CHECKPOINTS[preset]:
                raise ValueError(f"{preset.title()} checkpoint checksum mismatch")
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
                middle_skip_fp32=True,
                retained_blocks=getattr(cfg, "rgb_retained_blocks", None),
            )
            rgb.measurement_adapter = nn.Conv2d(21, 64, 1)
            names = archive.keys()
            missing, extra = self.load_state_dict(
                {k: archive.get_tensor(k) for k in names}, strict=False
            )
            if extra or any(not k.startswith("context.backbone.") for k in missing):
                raise ValueError(f"Incompatible {preset} reconstruction weights")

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


def iso_noise(iso):
    # Nominal shot coefficient and read variance for normalized sensor samples.
    return 2e-7 * iso, (4e-7 * iso) ** 2


class Engine:
    def __init__(
        self,
        root,
        *,
        preset="fast",
        trt=True,
        trt_tile=None,
        vulkan=True,
        batch=1,
        cpu_only=False,
    ):
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision(
            "highest" if cpu_only or preset == "direct-ca" else "high"
        )
        if cpu_only:
            device = "cpu"
        elif torch.cuda.is_available():
            device = "cuda"  # CUDA and ROCm both expose this API
        elif torch.backends.mps.is_available():
            device = "mps"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = "xpu"
        else:
            device = "cpu"
        self.preset = preset
        fast = preset == "fast"
        self.device = torch.device(device)
        self.trt = bool(
            preset != "direct-ca"
            and trt
            and device == "cuda"
            and torch.version.cuda
            and importlib.util.find_spec("tensorrt")
        )
        self.fused = bool(self.trt and importlib.util.find_spec("triton"))
        self.label = (
            "TensorRT"
            if self.trt
            else ("ROCm" if torch.version.hip and device == "cuda" else device)
        )
        if preset == "direct-ca":
            from .ca_direct import load_direct

            self.model = load_direct(self.device, CHECKPOINTS[preset])
            self.tile, self.batch = 512, 1
            return
        path = (
            Path(__file__).with_name("fast.safetensors")
            if fast
            else root.parent / "models" / "quality.safetensors"
        )
        self.model = Corpus(path, preset, self.trt).eval().to(self.device)
        self.tile = 768 if fast and device == "mps" else 512
        self.batch = batch
        if device in {"cuda", "mps"}:
            self.model.to(memory_format=torch.channels_last)
        if self.trt:
            from .trt_inference import prepare_tensorrt

            total = torch.cuda.get_device_properties(0).total_memory
            self.tile = (
                (trt_tile or (1472 if total >= 8 * 1024**3 else 512)) if fast else 512
            )
            prepare_tensorrt(
                self.model,
                {"loaded_sha256": CHECKPOINTS[preset]},
                root / "plans",
                tile=self.tile,
                batch_size=self.batch,
                precision="float16",
                fp16_encoder=fast,
                adaptive_preview=fast,
                mixed_output=fast and self.fused,
            )
        if (
            device == "cpu"
            and not cpu_only
            and vulkan
            and importlib.util.find_spec("ncnn")
        ):
            from .vulkan import VulkanNetwork, device_index

            index = device_index()
            if index is not None:
                self.model.vulkan = VulkanNetwork(
                    root, self.model, self.tile, index, preset
                )
                self.label = "Vulkan"
                self.model.context = None
                self.model.pretrained_rgb.network = None
                self.model.pretrained_rgb.measurement_adapter = None

    @torch.inference_mode()
    def restore(self, raw, colors, wb, matrix, iso, progress=None, *, ca_field=None):
        device, tile = self.device, self.tile
        fast = self.preset == "fast"
        shot, read = iso_noise(iso)
        if self.preset == "direct-ca":
            from .ca_direct import restore_direct
            from .ca_field import fit_field

            if ca_field is None:
                ca_field = fit_field(raw, colors, None, shot, read)
            return restore_direct(
                self.model, raw, colors, wb, shot, read, ca_field, tile, progress
            )
        vst = GeneralizedAnscombe(shot, read)
        if device.type in {"mps", "xpu"}:
            vst.float()  # Metal and some integrated Intel GPUs lack FP64
        vst.to(device)
        raw = torch.from_numpy(raw)
        h, w = raw.shape
        tile = (
            tile
            if not fast or self.trt or self.model.vulkan is not None
            else min(tile, max(32, (max(h, w) + 31) // 32 * 32))
        )
        mosaic = _pad_bayer(raw, max(tile, h + h % 2), max(tile, w + w % 2))
        adaptive = fast and (self.trt or (device.type == "mps" and min(h, w) >= tile))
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
        if fast:
            dist = torch.arange(tile) + 0.5
            edge *= (
                (
                    (
                        torch.minimum(dist, dist.flip((0,))) / min(16, overlap / 2)
                    ).clamp_max(1)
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
        grain = prepare_grain_filter(wb, matrix, device, shot, read) if fast else None
        pipeline = (
            _CudaTilePipeline.allocate(self.batch, tile, device)
            if self.trt and len(coords) > 1
            else None
        )

        def blend(ready):
            if ready is not None:
                batch, positions = ready
                for sample, (y, x) in zip(batch, positions, strict=True):
                    accum[:, y : y + tile, x : x + tile].add_(sample * weight)

        if self.trt:
            self.model.trt_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.model.trt_stream) if self.trt else nullcontext():
            for first in range(0, len(coords), self.batch):
                group = coords[first : first + self.batch]
                patches = [mosaic[y : y + tile, x : x + tile] for y, x in group]
                if pipeline:
                    pixels = pipeline.upload(patches)
                elif len(patches) == 1:
                    pixels = patches[0][None, None].to(device)
                else:
                    pixels = torch.stack(patches)[:, None].to(device)
                size = len(group)
                packed = pack(pixels)
                if device.type == "cuda":
                    packed = packed.contiguous(memory_format=torch.channels_last)
                with (
                    amp_context(device, device.type != "cpu", dtype="float16"),
                    fused_table_inverse() if self.fused else nullcontext(),
                ):
                    output = self.model(
                        packed,
                        phases.expand(size, -1),
                        wb.expand(size, -1),
                        matrix.expand(size, -1, -1),
                        vst,
                        adaptive and group[0] not in native,
                    )
                output = output.float()
                if grain is not None:
                    output = grain(output)
                blend(
                    pipeline.queue(output, group) if pipeline else (output.cpu(), group)
                )
                if progress is not None:
                    progress(first + size, len(coords))
            if pipeline:
                blend(pipeline.receive())
        _normalize_tile_blend(accum, weight, rows, cols)
        result = accum[:, :h, :w]
        restore_smooth_regions(result, raw, colors, shot, read, device=device)
        return result.permute(1, 2, 0).numpy()

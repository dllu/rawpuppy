"""Vulkan deployment of the ConvNeXt pyramid and restoration trunk for Mesa-class GPUs."""

import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TileNetwork(nn.Module):
    """Only the four tile tensors cross the host/device boundary."""

    def __init__(self, model):
        super().__init__()
        ctx = model.context
        self.stages = ctx.backbone.stages
        self.laterals, self.projections = ctx.laterals, ctx.projections
        self.smooth, self.gates = ctx.smooth, ctx.gates
        self.register_buffer("mean", ctx.mean)
        self.register_buffer("std", ctx.std)
        rgb = model.pretrained_rgb
        self.adapter, self.trunk = rgb.measurement_adapter, rgb.network

    def forward(self, normalized, noise, measurements, preview):
        features = (preview - self.mean) / self.std
        pyramid = []
        for layer, projection in zip(self.stages, self.laterals):
            features = layer(features)
            pyramid.append(projection(features))
        for i in range(2, -1, -1):
            pyramid[i] = pyramid[i] + F.interpolate(
                pyramid[i + 1], scale_factor=2, mode="bilinear", align_corners=False
            )
        offsets = [
            F.interpolate(
                proj(smooth(pyramid[i])),
                scale_factor=2,
                mode="bilinear",
                align_corners=False,
            )
            * gate
            for i, (proj, smooth, gate) in enumerate(
                zip(self.projections, self.smooth, self.gates)
            )
        ]
        return self.trunk(
            normalized,
            noise,
            head_offset=self.adapter(measurements),
            encoder_offsets=offsets[:2],
            middle_offset=offsets[2],
        )


def device_index():
    import ncnn

    index = ncnn.get_default_gpu_index()
    # ncnn types 0 and 1 are discrete and integrated hardware respectively.
    if index >= 0 and ncnn.get_gpu_info(index).type() in (0, 1):
        return index
    return None


class VulkanNetwork:
    def __init__(self, root, model, tile, index, preset):
        import ncnn

        cache = root / f"vulkan-{tile}-{version('pnnx')}-{version('ncnn')}"
        if preset != "fast":
            cache = cache.with_name(f"{preset}-{cache.name}")
        if not cache.is_dir():
            with tempfile.TemporaryDirectory(dir=root) as scratch:
                scratch = Path(scratch)
                model = TileNetwork(model).eval()
                with torch.no_grad():
                    inputs = tuple(torch.zeros(1, c, tile, tile) for c in [3, 1, 21, 3])
                    traced = torch.jit.trace(model, inputs, check_trace=False)
                    traced.save(str(scratch / "network.pt"))
                converter = Path(sys.executable).with_name(
                    "pnnx.exe" if sys.platform == "win32" else "pnnx"
                )
                shapes = ",".join(f"[1,{c},{tile},{tile}]" for c in [3, 1, 21, 3])
                subprocess.run(
                    [converter, "network.pt", f"inputshape={shapes}", "fp16=0"],
                    cwd=scratch,
                    check=True,
                    stdout=sys.stderr,
                )
                bundle = scratch / "bundle"
                bundle.mkdir()
                for ext in ["param", "bin"]:
                    shutil.move(
                        scratch / f"network.ncnn.{ext}", bundle / f"network.{ext}"
                    )
                bundle.rename(cache)
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = True
        self.net.set_vulkan_device(index)
        self.net.opt.use_fp16_arithmetic = False
        self.net.opt.use_fp16_storage = False
        self.net.opt.use_fp16_packed = False
        if self.net.load_param(str(cache / "network.param")) or self.net.load_model(
            str(cache / "network.bin")
        ):
            raise RuntimeError("Could not load converted Vulkan reconstruction network")

    def __call__(self, *values):
        import ncnn

        with self.net.create_extractor() as ex:
            arrays = [np.ascontiguousarray(v[0].numpy()) for v in values]
            inputs = [ncnn.Mat(array) for array in arrays]
            for i, value in enumerate(inputs):
                if ex.input(f"in{i}", value):
                    raise ValueError("Could not bind Vulkan reconstruction input")
            status, output = ex.extract("out0")
            if status:
                raise RuntimeError("Vulkan reconstruction execution failed")
            return torch.from_numpy(np.array(output, copy=True))[None]

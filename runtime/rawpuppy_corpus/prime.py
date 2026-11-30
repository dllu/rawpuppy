"""Fetch the pinned gated backbone during installation and warm deployment-specific plans."""

import gc
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from .engine import CHECKPOINT, Engine


def probe_engine(runtime, **options):
    engine = Engine(runtime, **options)
    probe = np.full((64, 64), 0.18, dtype=np.float32)
    rgb = engine.restore(probe, [0, 1, 1, 2], [1.0, 1.0, 1.0], np.eye(3).tolist(), 100)
    if not np.isfinite(rgb).all():
        raise RuntimeError(f"Nonfinite {engine.label} installation check")
    return engine


def main(root):
    for name, expected in {
        "config.json": "71388aa45b2e6faa8be975655a16d87fd2e0f829bf2071ef1aacd0686cee3cdd",
        "model.safetensors": "8182492b73345ceb449ed6be0de486d778a73afb273ba2684de785a71ef1da9d",
    }.items():
        path = hf_hub_download(
            "facebook/dinov3-convnext-small-pretrain-lvd1689m",
            name,
            revision="421020015aa4266363db803b6049a529999afb1e",
        )
        with open(path, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Invalid pinned backbone file: {name}")
    runtime = root / "native-corpus-100k-v1"
    runtime.mkdir(mode=0o700, exist_ok=True)
    if (
        torch.cuda.is_available()
        and torch.version.cuda
        and importlib.util.find_spec("tensorrt")
    ):
        tile = (
            1472
            if torch.cuda.get_device_properties(0).total_memory >= 8 * 1024**3
            else 512
        )
        for size in dict.fromkeys((tile, 512)):
            try:
                engine = probe_engine(runtime, trt_tile=size)
                break
            except (RuntimeError, OSError, ImportError) as exc:
                print(f"TensorRT tile {size} could not run: {exc}", file=sys.stderr)
            gc.collect()
            torch.cuda.empty_cache()
        else:
            engine = probe_engine(runtime, trt=False)
    elif not (
        torch.cuda.is_available()
        or torch.backends.mps.is_available()
        or torch.xpu.is_available()
    ):
        try:
            engine = probe_engine(runtime)
        except (OSError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
            if not importlib.util.find_spec("ncnn"):
                raise
            print(
                f"Vulkan probe failed: {exc}. Checking CPU inference.", file=sys.stderr
            )
            engine = probe_engine(runtime, vulkan=False)
    else:
        engine = probe_engine(runtime)
    implementation = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        implementation.update(path.name.encode())
        implementation.update(path.read_bytes())
    profile = {
        "implementation": implementation.hexdigest(),
        "checkpoint": CHECKPOINT,
        "backbone": engine.model.config.dino_revision,
        "runtime": version("rawpuppy-corpus"),
        "system": platform.system(),
        "architecture": platform.machine(),
        "torch": torch.__version__,
        "backend": engine.label,
        "tile": engine.tile,
    }
    if engine.device.type == "cuda":
        profile["device"] = torch.cuda.get_device_name()
        profile["driver_abi"] = torch.version.cuda or torch.version.hip
    if engine.trt:
        import tensorrt

        profile["tensorrt"] = tensorrt.__version__
        profile["fused"] = engine.fused
    elif engine.label == "Vulkan":
        import ncnn

        from .vulkan import device_index

        profile["device"] = ncnn.get_gpu_info(device_index()).device_name()
        profile["ncnn"] = version("ncnn")
    elif engine.label == "xpu":
        profile["device"] = torch.xpu.get_device_name()
    elif engine.label == "mps":
        profile["device"] = torch.backends.mps.get_name()
    with tempfile.NamedTemporaryFile(dir=runtime, delete=False) as manifest:
        manifest.write(json.dumps(profile, sort_keys=True).encode())
    os.replace(manifest.name, runtime / "profile.json")
    print(f"Native Corpus ready · {engine.label}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

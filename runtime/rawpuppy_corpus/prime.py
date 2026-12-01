"""Fetch the pinned gated backbone during installation and warm deployment-specific plans."""

import gc
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from . import RECONSTRUCTION_VERSION
from .engine import CHECKPOINTS, Engine


def probe_engine(runtime, *, preset, **options):
    def run(batch):
        engine = Engine(runtime, preset=preset, batch=batch, **options)
        # A frame just over one tile in both directions exercises all four lanes.
        edge = engine.tile + 2 if batch > 1 else 160
        probe = np.full((edge, edge), 0.18, dtype=np.float32)
        rgb = engine.restore(
            probe, [0, 1, 1, 2], [1.0, 1.0, 1.0], np.eye(3).tolist(), 100
        )
        if not np.isfinite(rgb).all():
            raise RuntimeError(f"Nonfinite {engine.label} installation check")
        return engine

    if (
        preset == "quality"
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).total_memory >= 8 * 1024**3
    ):
        try:
            return run(4)
        except RuntimeError as exc:
            print(
                f"Quality batch of four could not run: {exc}. Checking a single tile.",
                file=sys.stderr,
            )
        gc.collect()
        torch.cuda.empty_cache()
    return run(1)


def install_quality(root, local_weights):
    directory = root / "models"
    directory.mkdir(mode=0o700, exist_ok=True)
    target = directory / "quality.safetensors"

    def verified(path):
        with path.open("rb") as file:
            return (
                hashlib.file_digest(file, "sha256").hexdigest()
                == CHECKPOINTS["quality"]
            )

    if target.is_file() and verified(target):
        return
    url = "https://github.com/dllu/demosaic/releases/download/models-1/quality.safetensors"
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        staged = Path(scratch) / target.name
        print("Installing Quality reconstruction weights…", flush=True)
        with (
            (
                Path(local_weights).open("rb")
                if local_weights
                else urlopen(url, timeout=120)
            ) as source,
            staged.open("wb") as out,
        ):
            shutil.copyfileobj(source, out)
        if not verified(staged):
            raise ValueError("Quality reconstruction checkpoint checksum mismatch")
        staged.replace(target)


def main(root, local_weights=None):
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
    install_quality(root, local_weights)
    profiles = {}
    for preset in CHECKPOINTS:
        profiles[preset] = prepare_profile(runtime, preset)
        print(
            f"{preset.title()} reconstruction ready · {profiles[preset]['backend']}",
            flush=True,
        )
    with tempfile.NamedTemporaryFile(dir=runtime, delete=False) as manifest:
        manifest.write(
            json.dumps(
                {"presets": profiles, "deferred_input": True}, sort_keys=True
            ).encode()
        )
    os.replace(manifest.name, runtime / "profile.json")


def prepare_profile(runtime, preset):
    if (
        torch.cuda.is_available()
        and torch.version.cuda
        and importlib.util.find_spec("tensorrt")
    ):
        tile = (
            1472
            if preset == "fast"
            and torch.cuda.get_device_properties(0).total_memory >= 8 * 1024**3
            else 512
        )
        for size in dict.fromkeys((tile, 512)):
            try:
                engine = probe_engine(runtime, preset=preset, trt_tile=size)
                break
            except (RuntimeError, OSError, ImportError) as exc:
                print(
                    f"{preset.title()} TensorRT tile {size} could not run: {exc}",
                    file=sys.stderr,
                )
            gc.collect()
            torch.cuda.empty_cache()
        else:
            engine = probe_engine(runtime, preset=preset, trt=False)
    elif not (
        torch.cuda.is_available()
        or torch.backends.mps.is_available()
        or torch.xpu.is_available()
    ):
        try:
            engine = probe_engine(runtime, preset=preset)
        except (OSError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
            if not importlib.util.find_spec("ncnn"):
                raise
            print(
                f"Vulkan probe failed: {exc}. Checking CPU inference.", file=sys.stderr
            )
            engine = probe_engine(runtime, preset=preset, vulkan=False)
    else:
        engine = probe_engine(runtime, preset=preset)
    implementation = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        implementation.update(path.name.encode())
        implementation.update(path.read_bytes())
    profile = {
        "reconstruction_version": RECONSTRUCTION_VERSION,
        "implementation": implementation.hexdigest(),
        "checkpoint": CHECKPOINTS[preset],
        "batch": engine.batch,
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
    return profile


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])

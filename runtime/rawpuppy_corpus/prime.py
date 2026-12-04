"""Install verified model assets and warm deployment-specific plans."""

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

from . import RECONSTRUCTION_VERSION, weights
from .engine import CHECKPOINTS, Engine


def probe_engine(runtime, *, preset, **options):
    def run(batch):
        engine = Engine(runtime, preset=preset, batch=batch, **options)
        # Exercise an entire production tile. TensorRT also queues a second
        # transfer and launches a partial batch when the profile supports batching.
        tile = engine.tile
        stride = tile - (16 if preset == "fast" and engine.trt else 64)
        h = tile + (stride if batch > 1 else 0)
        w = tile + (stride * (2 if batch > 1 else 1) if engine.trt else 0)
        # Exercise dark samples, detail, clipped highlights and camera gains.
        # A constant neutral patch can pass on a backend that fails on a photograph.
        y, x = np.ogrid[:h, :w]
        probe = np.clip(1.15 * x / (w - 1) + 0.06 * np.sin(y / 4) - 0.02, -0.02, 1)
        rgb = engine.restore(
            probe.astype(np.float32),
            [0, 1, 1, 2],
            [2.2, 1.0, 1.5],
            [[1.6, -0.5, -0.1], [-0.2, 1.4, -0.2], [0.0, -0.4, 1.4]],
            800,
        )
        if not np.isfinite(rgb).all():
            raise RuntimeError(
                f"{engine.label} returned invalid pixels during the full-tile check"
            )
        return engine

    if (
        preset == "quality"
        and not options.get("cpu_only")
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


def main(root, local_weights=None, *, cpu_only=False):
    bundle = os.environ.get("RAWPUPPY_BUNDLED_MODELS")
    bundled = Path(bundle) if bundle else None
    weights.install_backbone(root, bundled)
    runtime = root / "native-corpus-100k-v1"
    runtime.mkdir(mode=0o700, exist_ok=True)
    quality = (
        Path(local_weights)
        if local_weights
        else (bundled / "quality.safetensors" if bundled else None)
    )
    weights.install_file(
        root / "models/quality.safetensors",
        weights.QUALITY_HASH,
        weights.QUALITY_URL,
        quality,
    )
    profiles = {}
    for preset in CHECKPOINTS:
        profiles[preset] = prepare_profile(runtime, preset, cpu_only=cpu_only)
        print(
            f"{'Direct CA' if preset == 'direct-ca' else preset.title()} reconstruction ready · {profiles[preset]['backend']}",
            flush=True,
        )
    with tempfile.NamedTemporaryFile(dir=runtime, delete=False) as manifest:
        manifest.write(
            json.dumps(
                {"presets": profiles, "deferred_input": True, "worker_protocol": 3},
                sort_keys=True,
            ).encode()
        )
    os.replace(manifest.name, runtime / "profile.json")


def validated_engine(runtime, preset, cpu_only):
    if cpu_only:
        return probe_engine(runtime, preset=preset, cpu_only=True)
    if (
        preset != "direct-ca"
        and torch.cuda.is_available()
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
                return probe_engine(runtime, preset=preset, trt_tile=size)
            except (RuntimeError, OSError, ImportError) as exc:
                print(
                    f"{preset.title()} TensorRT tile {size} could not run: {exc}",
                    file=sys.stderr,
                )
            gc.collect()
            torch.cuda.empty_cache()
    try:
        return probe_engine(runtime, preset=preset, trt=False)
    except (OSError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        print(
            f"{preset.title()} native backend check failed: {exc}. Checking CPU inference.",
            file=sys.stderr,
        )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probe_engine(runtime, preset=preset, cpu_only=True)


def prepare_profile(runtime, preset, *, cpu_only=False):
    engine = validated_engine(runtime, preset, cpu_only)
    implementation = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        implementation.update(path.name.encode())
        implementation.update(path.read_bytes())
    profile = {
        "reconstruction_version": RECONSTRUCTION_VERSION,
        "implementation": implementation.hexdigest(),
        "checkpoint": CHECKPOINTS[preset],
        "batch": engine.batch,
        "runtime": version("rawpuppy-corpus"),
        "system": platform.system(),
        "architecture": platform.machine(),
        "torch": torch.__version__,
        "backend": engine.label,
        "tile": engine.tile,
    }
    if preset != "direct-ca":
        profile["backbone"] = engine.model.config.dino_revision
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
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("local_weights", nargs="?")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    main(args.root, args.local_weights, cpu_only=args.cpu_only)

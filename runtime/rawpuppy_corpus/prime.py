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


def main(root, local_weights=None):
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

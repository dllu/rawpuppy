#!/usr/bin/env python3
"""Install and prime the private AI reconstruction runtime for this user."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def install():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Run both AI presets on the CPU, including on machines with a GPU",
    )
    parser.add_argument(
        "--torch-backend",
        default="auto",
        help="uv PyTorch wheel backend (default: auto)",
    )
    parser.add_argument(
        "--quality-weights",
        type=Path,
        help="Install the published quality.safetensors from a local file",
    )
    args = parser.parse_args()
    uv = os.environ.get("RAWPUPPY_UV") or shutil.which("uv")
    if not uv:
        raise SystemExit(
            "Install uv, then run python3 tools/install_reconstruction.py again."
        )
    root = os.environ.get("XDG_CACHE_HOME")
    if not root or not Path(root).is_absolute():
        if sys.platform == "darwin":
            root = Path.home() / "Library/Caches"
        elif os.name == "nt":
            root = os.environ["LOCALAPPDATA"]
        else:
            root = Path.home() / ".cache"
    root = Path(root).resolve() / "rawpuppy/corpus"
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    venv = root / "venv"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run([uv, "venv", "--python", "3.12", venv], check=True)
    pip = [uv, "pip", "install", "--python", python]
    # Release bundles carry a wheel so setup also works from a read-only app.
    installer = Path(__file__).resolve()
    wheels = list(installer.parent.glob("rawpuppy_corpus-*.whl"))
    if len(wheels) == 1:
        package = wheels[0]
    elif installer.parent.name == "tools" and not wheels:
        package = installer.parents[1] / "runtime"
    else:
        raise SystemExit("Expected one reconstruction wheel beside the installer.")
    backend = "cpu" if args.cpu_only else args.torch_backend
    if backend == "auto" and os.name == "nt" and platform.machine().lower() == "arm64":
        # The pinned torch release publishes only CPU wheels for native Windows Arm.
        backend = "cpu"
    subprocess.run(
        [
            *pip,
            "--torch-backend",
            backend,
            "--reinstall-package",
            "rawpuppy-corpus",
            package,
        ],
        check=True,
    )
    cuda, device = json.loads(
        subprocess.check_output(
            [
                python,
                "-I",
                "-c",
                (
                    "import json,torch; print(json.dumps([torch.version.cuda if torch.cuda.is_available() else None,"
                    "torch.cuda.is_available() or torch.backends.mps.is_available() or torch.xpu.is_available()]))"
                ),
            ]
        )
    )
    if cuda and not args.cpu_only:
        major = cuda.split(".")[0]
        result = subprocess.run([*pip, f"tensorrt-cu{major}==11.4.0.106"], check=False)
        if result.returncode:
            print(
                "TensorRT installation unavailable. Checking the native CUDA runtime.",
                file=sys.stderr,
            )
    elif not args.cpu_only and not device and sys.platform != "darwin":
        result = subprocess.run(
            [*pip, "ncnn==1.0.20261020", "pnnx==20261020"], check=False
        )
        if result.returncode:
            print(
                "Vulkan runtime installation unavailable. Checking CPU inference.",
                file=sys.stderr,
            )
    subprocess.run(
        [
            python,
            "-I",
            "-m",
            "rawpuppy_corpus.prime",
            root,
            *([args.quality_weights] if args.quality_weights else []),
            *(["--cpu-only"] if args.cpu_only else []),
        ],
        check=True,
        env={
            **os.environ,
            "RAWPUPPY_BUNDLED_MODELS": str(installer.parent) if wheels else "",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_CACHE": str(root / "hub"),
            "OPENBLAS_NUM_THREADS": "1",
        },
    )


if __name__ == "__main__":
    install()

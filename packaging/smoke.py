"""Exercise the application from an extracted package or the mounted disk image."""

import argparse
import hashlib
import json
import os
import shutil
import socket
import time
import subprocess
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

from PIL import Image


@contextmanager
def unpack(archive, temp):
    if archive.suffix == ".dmg":
        mount = temp / "Rawpuppy Volume"
        subprocess.run(
            [
                "hdiutil",
                "attach",
                "-readonly",
                "-nobrowse",
                "-mountpoint",
                mount,
                archive,
            ],
            check=True,
        )
        try:
            app = mount / "Rawpuppy.app"
            subprocess.run(["codesign", "--verify", "--strict", app], check=True)
            binary = app / "Contents/MacOS/rawpuppy"
            libraries = subprocess.check_output(["otool", "-L", binary], text=True)
            for line in libraries.splitlines()[1:]:
                if not line.lstrip().startswith(("/System/Library/", "/usr/lib/")):
                    raise RuntimeError(f"Unexpected non-system library: {line}")
            yield binary, app / "Contents/Resources"
        finally:
            subprocess.run(["hdiutil", "detach", mount], check=True)
    else:
        dest = temp / "Installed Rawpuppy"
        shutil.unpack_archive(archive, dest)
        (folder,) = dest.iterdir()
        exe = "rawpuppy.exe" if os.name == "nt" else "rawpuppy"
        yield folder / exe, folder / "resources"


@contextmanager
def first_run_cache(temp, enabled):
    cache = temp / "cache"
    runtime = cache / "rawpuppy/corpus/native-corpus-100k-v1"
    try:
        yield
    finally:
        if enabled and os.name == "nt" and (runtime / "endpoint.json").is_file():
            # Retire the private smoke-test worker so Windows releases its loaded DLLs.
            endpoint = json.loads((runtime / "endpoint.json").read_bytes())
            with (runtime / "profile.json").open("ab") as profile:
                profile.write(b"\n")
            try:
                with socket.create_connection(
                    ("127.0.0.1", endpoint["port"]), timeout=5
                ) as conn:
                    conn.sendall(endpoint["token"].encode() + b"\n")
                    conn.recv(16)
            except (ConnectionRefusedError, ConnectionResetError):
                pass
            for attempt in range(80):
                try:
                    # The worker holds its runtime directory as its Windows cwd.
                    runtime.rename(temp / "retired-worker")
                    break
                except PermissionError:
                    if attempt == 79:
                        raise
                    time.sleep(0.25)


def smoke(archive, backend, photo, first_run=False):
    with tempfile.TemporaryDirectory() as scratch:
        temp = Path(scratch)
        with (
            unpack(archive.resolve(), temp) as (exe, resources),
            first_run_cache(temp, first_run),
        ):
            env = os.environ.copy()
            if first_run:
                env.pop("HF_TOKEN", None)
                env.pop("HUGGING_FACE_HUB_TOKEN", None)
                env.update(
                    XDG_CACHE_HOME=str(temp / "cache"),
                    HF_HOME=str(temp / "empty-hub"),
                    HF_HUB_OFFLINE="1",
                    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                )

            def call(*args):
                try:
                    # Exports write their result to disk. A Windows launcher can
                    # keep an inherited output pipe open while the worker is idle.
                    result = subprocess.run(
                        [exe, *args],
                        cwd=temp,
                        text=True,
                        env=env,
                        check=True,
                        stdout=None if "export" in args else subprocess.PIPE,
                    )
                    return result.stdout
                except subprocess.CalledProcessError:
                    log = temp / "cache/rawpuppy/corpus/setup.log"
                    if first_run and log.is_file():
                        print(
                            log.read_text(encoding="utf-8", errors="replace")[-6000:],
                            flush=True,
                        )
                    raise

            print(call("--version").strip())
            json.loads(call("recipe"))
            assert "LensFun" in call("lensfun-licenses")
            (wheel,) = resources.glob("rawpuppy_corpus-*.whl")
            with zipfile.ZipFile(wheel) as whl:
                for model, digest in (
                    (
                        "fast",
                        "8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d",
                    ),
                    (
                        "ca-direct-v1",
                        "288d93c4792f3050c33792cde8278afae80e9efe2335e20fd1a33c17e2ab71f7",
                    ),
                ):
                    with whl.open(f"rawpuppy_corpus/{model}.safetensors") as weights:
                        assert (
                            hashlib.file_digest(weights, "sha256").hexdigest() == digest
                        )
            archive_path = resources / "dinov3-convnext-small.zip"
            with archive_path.open("rb") as f:
                assert (
                    hashlib.file_digest(f, "sha256").hexdigest()
                    == "df304496c150b4d88dbb8c90e50ed97c5958e4de2388eb2dbf1168dc9d18456a"
                )
            with (resources / "quality.safetensors").open("rb") as f:
                assert (
                    hashlib.file_digest(f, "sha256").hexdigest()
                    == "9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09"
                )
            if first_run:
                photo = (
                    Path(__file__).resolve().parents[1] / "tests/data/package-bayer.dng"
                )
            output = temp / "preview.png"
            call("--backend", backend, "export", photo, output, "--max-edge", "128")
            if first_run:
                corpus = temp / "cache/rawpuppy/corpus"
                assert (corpus / "setup.log").is_file()
                if os.name == "posix":
                    assert corpus.stat().st_mode & 0o077 == 0
                runtime = corpus / "native-corpus-100k-v1"
                assert not list(runtime.glob("job-*"))
                orphan = runtime / "job-interrupted"
                orphan.mkdir()
                (orphan / "bayer").write_bytes(b"stale data")
                for preset in ("quality", "direct-ca"):
                    restored = temp / f"{preset}.png"
                    call(
                        "--backend",
                        backend,
                        "export",
                        photo,
                        restored,
                        "--reconstruction",
                        preset,
                    )
                    assert not list(runtime.glob("job-*"))
                    with Image.open(restored) as preview:
                        assert preview.convert("RGB").getextrema()[0][1] > 0
                if os.name == "nt":
                    python = corpus / "venv/Scripts/python.exe"
                    tests = Path(__file__).resolve().parents[1] / "runtime/tests"
                    subprocess.run(
                        [
                            python,
                            "-m",
                            "unittest",
                            "discover",
                            "-s",
                            tests,
                            "-p",
                            "test_worker.py",
                        ],
                        cwd=temp,
                        env=env,
                        check=True,
                    )
            help_text = call("setup-reconstruction", "--help")
            assert "--torch-backend" in help_text and "--cpu-only" in help_text
            with Image.open(output) as preview:
                assert preview.format == "PNG"
                assert preview.convert("RGBA").getchannel("A").getextrema()[1] > 0, (
                    "Exported preview is entirely transparent"
                )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("archive", type=Path)
    args.add_argument(
        "--backend", default="cpu", choices=["cpu", "auto", "cuda", "vulkan", "metal"]
    )
    args.add_argument(
        "--photo",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "docs/images/standard-london-before.jpg",
    )
    args.add_argument(
        "--first-run",
        action="store_true",
        help="Open the Bayer fixture with a clean model cache and the Hugging Face Hub offline",
    )
    options = args.parse_args()
    smoke(options.archive, options.backend, options.photo.resolve(), options.first_run)

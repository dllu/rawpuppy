"""Exercise the application from an extracted package or the mounted disk image."""

import argparse
import hashlib
import json
import os
import shutil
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


def smoke(archive, backend, photo, first_run=False):
    with tempfile.TemporaryDirectory() as scratch:
        temp = Path(scratch)
        with unpack(archive.resolve(), temp) as (exe, resources):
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
                    return subprocess.check_output(
                        [exe, *args], cwd=temp, text=True, env=env
                    )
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
            with (
                zipfile.ZipFile(wheel) as whl,
                whl.open("rawpuppy_corpus/fast.safetensors") as weights,
            ):
                assert hashlib.file_digest(weights, "sha256").hexdigest() == (
                    "8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d"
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
                call(
                    "--backend",
                    backend,
                    "export",
                    photo,
                    temp / "quality.png",
                    "--reconstruction",
                    "quality",
                )
                assert (
                    (temp / "quality.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
                )
            assert "--torch-backend" in call("setup-reconstruction", "--help")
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

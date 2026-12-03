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


def smoke(archive, backend, photo):
    with tempfile.TemporaryDirectory() as scratch:
        temp = Path(scratch)
        with unpack(archive.resolve(), temp) as (exe, resources):

            def call(*args):
                return subprocess.check_output([exe, *args], cwd=temp, text=True)

            print(call("--version").strip())
            json.loads(call("recipe"))
            assert "LensFun" in call("lensfun-licenses")
            assert "--torch-backend" in call("setup-reconstruction", "--help")
            (wheel,) = resources.glob("rawpuppy_corpus-*.whl")
            with (
                zipfile.ZipFile(wheel) as whl,
                whl.open("rawpuppy_corpus/fast.safetensors") as weights,
            ):
                assert hashlib.file_digest(weights, "sha256").hexdigest() == (
                    "8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d"
                )
            output = temp / "preview.png"
            call("--backend", backend, "export", photo, output, "--max-edge", "128")
            assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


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
    options = args.parse_args()
    smoke(options.archive, options.backend, options.photo.resolve())

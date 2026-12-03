"""Pinned, redistributable model assets for source installs and native downloads."""

import hashlib
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

REPO = "facebook/dinov3-convnext-small-pretrain-lvd1689m"
REVISION = "421020015aa4266363db803b6049a529999afb1e"
ARCHIVE = "dinov3-convnext-small.zip"
URL = f"https://github.com/dllu/rawpuppy/releases/download/dinov3-4210200/{ARCHIVE}"
ARCHIVE_HASH = "df304496c150b4d88dbb8c90e50ed97c5958e4de2388eb2dbf1168dc9d18456a"
FILES = {
    "config.json": "71388aa45b2e6faa8be975655a16d87fd2e0f829bf2071ef1aacd0686cee3cdd",
    "model.safetensors": "8182492b73345ceb449ed6be0de486d778a73afb273ba2684de785a71ef1da9d",
    "LICENSE.md": "25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e",
    "NOTICE.md": "b9b52a261a9d8848fa17eeee53e94e064c037650b5deb2dcd20b7a2c26f76610",
}
QUALITY_URL = (
    "https://github.com/dllu/demosaic/releases/download/models-1/quality.safetensors"
)
QUALITY_HASH = "9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09"


def matches(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == expected


def install_file(target, expected, url, local=None):
    if matches(target, expected):
        return
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / target.name
        print(f"Preparing {target.name}…", flush=True)
        with (
            local.open("rb") if local else urlopen(url, timeout=120) as source,
            staged.open("wb") as out,
        ):
            shutil.copyfileobj(source, out)
        if not matches(staged, expected):
            raise ValueError(f"Invalid SHA-256 for {target.name}")
        staged.replace(target)


def install_backbone(root, bundled=None):
    # Transformers resolves repo@revision offline from this snapshot. Regular
    # files work on Windows without symlink privileges and reuse prior Hub caches.
    snapshot = (
        root / "hub" / ("models--" + REPO.replace("/", "--")) / "snapshots" / REVISION
    )
    if all(
        matches(snapshot / name, digest)
        for name, digest in FILES.items()
        if name != "NOTICE.md"
    ):
        return
    snapshot.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=snapshot) as temp:
        stage = Path(temp)
        archive = bundled / ARCHIVE if bundled else stage / ARCHIVE
        if bundled:
            if not matches(archive, ARCHIVE_HASH):
                raise ValueError(f"Invalid bundled {ARCHIVE}")
        else:
            install_file(archive, ARCHIVE_HASH, URL)
        with zipfile.ZipFile(archive) as z:
            for name, digest in FILES.items():
                with z.open(name) as src, (stage / name).open("wb") as out:
                    shutil.copyfileobj(src, out)
                if not matches(stage / name, digest):
                    raise ValueError(f"Invalid DINOv3 {name}")
        for name in FILES:
            (stage / name).replace(snapshot / name)


if __name__ == "__main__":
    resources = Path(sys.argv[1])
    install_file(resources / ARCHIVE, ARCHIVE_HASH, URL)
    install_file(resources / "quality.safetensors", QUALITY_HASH, QUALITY_URL)

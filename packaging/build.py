"""Build a native Rawpuppy download. Run with Python 3.12+ and pip."""

import argparse
import json
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"]
TARGETS = {
    "aarch64-unknown-linux-gnu": "linux-arm64",
    "x86_64-unknown-linux-gnu": "linux-x86_64",
    "aarch64-pc-windows-msvc": "windows-arm64",
    "x86_64-pc-windows-msvc": "windows-x86_64",
    "aarch64-apple-darwin": "macos-arm64",
}
MAC_MIN = "14.0"


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def write_notices(packages, resources):
    shutil.copytree(ROOT / "docs/licenses", resources / "licenses")
    shutil.copytree(ROOT / "runtime/licenses", resources / "licenses/reconstruction")
    shutil.copyfile(ROOT / "LICENSE", resources / "licenses/Rawpuppy-MIT.txt")
    with (resources / "licenses/Cargo.txt").open("w", encoding="utf-8") as out:
        for pkg in sorted(packages, key=lambda p: (p["name"], p["version"])):
            base = Path(pkg["manifest_path"]).parent
            if base == ROOT:
                continue
            print(pkg["name"], pkg["version"], pkg["license"] or "", file=out)
            files = set()
            for path in base.rglob("*"):
                if (
                    path.name.upper().startswith(
                        ("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT")
                    )
                    and path.is_file()
                ):
                    files.add(path)
            if pkg["license_file"]:
                files.add(base / pkg["license_file"])
            if pkg["name"] == "epaint_default_fonts":
                files.update((base / "fonts").glob("*.txt"))
            for path in sorted(files):
                print(
                    path.relative_to(base),
                    path.read_text(encoding="utf-8", errors="replace"),
                    sep="\n",
                    file=out,
                )
            print(file=out)


def bundle_uv(temp, bin_dir, resources):
    # The native wheel provides the standalone executable and its license texts.
    run(
        sys.executable,
        "-m",
        "pip",
        "download",
        "--no-deps",
        "--only-binary=:all:",
        "-d",
        temp,
        "uv==0.13.12",
    )
    (wheel,) = temp.glob("uv-*.whl")
    exe = "uv.exe" if sys.platform == "win32" else "uv"
    with zipfile.ZipFile(wheel) as z:
        (entry,) = [name for name in z.namelist() if name.endswith("/scripts/" + exe)]
        with z.open(entry) as src, (bin_dir / exe).open("wb") as out:
            shutil.copyfileobj(src, out)
        (bin_dir / exe).chmod(0o755)
        notices = resources / "licenses/uv"
        notices.mkdir()
        for name in z.namelist():
            if ".dist-info/licenses/" in name or name.endswith(".cyclonedx.json"):
                (notices / Path(name).name).write_bytes(z.read(name))
    if sys.platform == "darwin":
        run("codesign", "--force", "--sign", "-", bin_dir / exe)


def build(output):
    os.chdir(ROOT)
    host = next(
        line.split()[1]
        for line in subprocess.check_output(["rustc", "-vV"], text=True).splitlines()
        if line.startswith("host:")
    )
    if host not in TARGETS:
        raise SystemExit(f"Unsupported native toolchain: {host}")
    platform = TARGETS[host]
    name = f"rawpuppy-{VERSION}-{platform}"
    mac = sys.platform == "darwin"
    windows = sys.platform == "win32"
    features = [
        "--no-default-features",
        "--features",
        ("gpu" if mac else "cuda") + ",lcms2/static",
    ]
    env = os.environ.copy()
    env["RAWPUPPY_DISTRIBUTION_BUILD"] = "1"
    if mac:
        env["MACOSX_DEPLOYMENT_TARGET"] = MAC_MIN
    if windows:
        env["RUSTFLAGS"] = env.get("RUSTFLAGS", "") + " -C target-feature=+crt-static"
    metadata = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--locked",
                "--format-version",
                "1",
                "--filter-platform",
                host,
                *features,
            ],
            env=env,
        )
    )
    run(
        "cargo",
        "build",
        "--locked",
        "--release",
        "--bin",
        "rawpuppy",
        "--target",
        host,
        *features,
        env=env,
    )
    exe = "rawpuppy.exe" if windows else "rawpuppy"
    binary = Path(metadata["target_directory"]) / host / "release" / exe
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        folder = temp / name
        folder.mkdir()
        if mac:
            app = folder / "Rawpuppy.app"
            contents = app / "Contents"
            bin_dir = contents / "MacOS"
            bin_dir.mkdir(parents=True)
            resources = contents / "Resources"
            with (contents / "Info.plist").open("wb") as file:
                plistlib.dump(
                    {
                        "CFBundleExecutable": exe,
                        "CFBundleName": "Rawpuppy",
                        "CFBundleIdentifier": "com.github.dllu.rawpuppy",
                        "CFBundlePackageType": "APPL",
                        "CFBundleVersion": VERSION,
                        "CFBundleShortVersionString": VERSION,
                        "LSMinimumSystemVersion": MAC_MIN,
                        "NSHighResolutionCapable": True,
                    },
                    file,
                )
        else:
            bin_dir = folder
            resources = folder / "resources"
        resources.mkdir()
        shutil.copy2(binary, bin_dir / exe)
        shutil.copyfile(
            ROOT / "tools/install_reconstruction.py",
            resources / "install_reconstruction.py",
        )
        # setuptools can reuse stale files from a previous in-place wheel build.
        project = temp / "runtime"
        shutil.copytree(
            ROOT / "runtime",
            project,
            ignore=shutil.ignore_patterns(
                "build", "*.egg-info", "__pycache__", "tests"
            ),
        )
        run(sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", resources, project)
        write_notices(metadata["packages"], resources)
        bundle_uv(temp, bin_dir, resources)
        run(sys.executable, "-m", "runtime.rawpuppy_corpus.weights", resources)
        shutil.copyfile(ROOT / "packaging/INSTALL.md", folder / "INSTALL.txt")
        if mac:
            run("codesign", "--force", "--sign", "-", app)
            run("codesign", "--verify", "--strict", app)
            (folder / "Applications").symlink_to("/Applications")
            result = temp / (name + ".dmg")
            run(
                "hdiutil",
                "create",
                "-quiet",
                "-fs",
                "HFS+",
                "-format",
                "UDZO",
                "-volname",
                "Rawpuppy",
                "-srcfolder",
                folder,
                result,
            )
        else:
            result = Path(
                shutil.make_archive(
                    str(temp / name), "zip" if windows else "gztar", temp, name
                )
            )
        shutil.move(str(result), output / result.name)
        print(output / result.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "target/packages")
    build(parser.parse_args().output.resolve())

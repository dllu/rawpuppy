# Distributing Rawpuppy

The **Distribution packages** workflow builds on five native GitHub runners. Run it manually for a test build. Download the artifact for your OS and CPU, unzip the GitHub artifact wrapper, and follow INSTALL.txt inside the package or disk image. For a release, use a tag matching the manifest version, such as `v0.1.4`. After all five packaged executables pass their smoke tests, the workflow assembles a draft release with standalone downloads, a matching source archive and SHA256SUMS. Publish the draft when ready. [Distribution workflow and test downloads](https://github.com/dllu/rawpuppy/actions/workflows/packages.yml) · [Tagged releases](https://github.com/dllu/rawpuppy/releases)

| Download | Platform | Photo compositor |
| --- | --- | --- |
| linux-x86_64.tar.gz, linux-arm64.tar.gz | glibc 2.35+, X11 or Wayland | CUDA, Vulkan, CPU |
| macos-arm64.dmg | Apple Silicon, macOS 14+ | Metal, CPU |
| windows-x86_64.zip, windows-arm64.zip | Intel/AMD Windows or Windows on Arm | CUDA, native GPU, CPU |

Builds use the default photo-editing features, statically linked Little CMS and the embedded Lensfun database. Windows also links the MSVC runtime statically. Apple bundles have an ad-hoc signature. Publicly trusted macOS distribution requires a Developer ID signature and Apple notarization. Windows downloads do not carry an Authenticode signature.

CUDA loads from the user's driver and toolkit at runtime. Windows on Arm needs a native ARM64 toolkit with NVRTC and headers. The NVRTC DLL directory must be on PATH (for CUDA 13.4 on Arm, `%CUDA_PATH%\bin\arm64`). Bayer reconstruction uses its own accelerator selection. The pinned PyTorch release has a Windows ARM64 CPU wheel. Setup selects that wheel automatically. [NVIDIA toolkit platforms](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/) · [NVIDIA library locations](https://github.com/NVIDIA/cuda-python/blob/main/cuda_pathfinder/cuda/pathfinder/_dynamic_libs/descriptor_catalog.py) · [PyTorch CPU wheels](https://download.pytorch.org/whl/cpu/torch/)

## Build a test download

From a checkout, install a stable Rust toolchain, a platform C/C++ compiler and Python 3.12+ with pip. Linux build hosts need pkg-config, Wayland and xkbcommon development packages. The distribution runners use Ubuntu 22.04 to set the glibc baseline. Local builds inherit the host's libc. On macOS, use Xcode command line tools. Windows uses the native MSVC toolchain. The packager builds the editor and reconstruction wheel, fetches the native uv wheel, and verifies the public DINOv3 and Quality assets. All model weights ship in the application download alongside their licenses. First open installs the compute runtime. Explicit `setup-reconstruction` performs the same setup ahead of time. [DINOv3 model release](https://github.com/dllu/rawpuppy/releases/tag/dinov3-4210200)

```sh
python3 packaging/build.py
python3 -m pip install Pillow
python3 packaging/smoke.py target/packages/rawpuppy-0.1.4-linux-arm64.tar.gz
packaging/source.sh
```

The smoke test uses the bundled uv executable. It mounts or extracts the final download, runs the CLI from an unrelated directory, checks the packaged setup command and model weights, and exports a photograph. On physical hardware, add `--backend cuda` or `--backend metal`; an explicit selection reports a failure if that device cannot render. Use `--photo /path/to/photo.raf` to exercise an installed Bayer runtime. Versioned binary downloads should travel with the matching source kit and component licenses.

## Rebuild or relink from the source kit

Extract the source tarball and run Cargo from its top-level directory. The archive contains Cargo.lock, the application's in-tree patches, every locked registry crate and a .cargo/config.toml pointing Cargo at the supplied crates. Build prerequisites match the list above. A Rust toolchain and native platform SDK are required locally.

```sh
# Linux or Windows
cargo build --release --locked --offline --bin rawpuppy --no-default-features --features cuda,lcms2/static
# Apple Silicon
cargo build --release --locked --offline --bin rawpuppy --no-default-features --features gpu,lcms2/static
```

To link a modified Lensfun or Rawler, copy the relevant directory from `crates/` to a new local directory outside it. Add a path entry for that copy under the existing `[patch.crates-io]` in Cargo.toml, then rebuild with `--offline` and allow Cargo to update the lockfile for the new path. You can run the rebuilt executable directly. To recreate a Mac app bundle and its local signature, run the packager on the Mac. [Lensfun redistribution details](lens-correction.md#redistribution)

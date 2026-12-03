# Native distribution packages

Rawpuppy now builds a Linux tarball and a Windows ZIP for both arm64 and x86_64, and an Apple Silicon disk image with a drag-to-Applications app. All use static Little CMS. The Linux and Windows binaries include the CUDA compositor and load the user's NVIDIA libraries at runtime. The Mac build uses Metal. The source kit includes the locked crates and Cargo configuration for offline builds and relinking. [Operating and release instructions](distribution.md)

## Verification on physical machines

- **Linux arm64, NVIDIA GB10.** The extracted editor exported a 128 × 96 PNG from a 101.8 MP GFX 100S RAF with explicit CUDA and reported `cuda (system memory)`. A relocated executable mapped a 1440 × 960 X11 window under Xvfb and a native Wayland window under a separate Sway compositor. The X11 test used the system xkbcommon libraries. Mixing the workstation's custom Sway libxkbcommon in LD_LIBRARY_PATH with the system libxkbcommon-x11 caused an X11 startup crash.
- **MacBook Pro M3 Pro.** The mounted read-only DMG passed strict code-signature verification and linked only Apple system libraries. Its minimum deployment target was macOS 14. From the DMG, `setup-reconstruction` installed the shipped wheel in a fresh per-user environment. Setup reused the authorized local backbone and Quality checkpoint and primed both presets on MPS. The installed runtime reconstructed the GFX RAW and the explicit Metal compositor exported a 128 × 96 PNG in roughly 82 seconds.
- **Windows arm64 reconstruction dependencies.** uv resolved the pinned CPU PyTorch release and its reconstruction dependencies to binary wheels for native Windows arm64 and Python 3.12. This checks installability separately from the editor's CUDA compositor.
- **Offline source build.** An extracted source kit built the CUDA-enabled release executable with an empty Cargo home and `--locked --offline`. That rebuilt binary exported a JPEG input on the GB10 using CUDA system memory.
- **Hosted downloads on hardware.** The Linux arm64 tarball from CI exported the same RAF on the GB10. Both Linux executables require glibc symbols through 2.35. The Mac DMG from CI mounted on the M3 Pro and exported the RAF on Metal with the prepared reconstruction cache.

## Native runner results

All five package jobs extracted or mounted their finished download, invoked the packaged setup command, verified the Fast checkpoint, and exported a photograph on CPU. The Windows ARM64 executable is a native ARM64 PE importing system DLLs. Windows CUDA hardware was unavailable for this run. The assembly job collected all five binaries and the matching source kit and generated SHA256SUMS. The regular three-platform Rust workflow also passed. [Package downloads and jobs](https://github.com/dllu/rawpuppy/actions/runs/47035907926) · [Rust tests and native window probes](https://github.com/dllu/rawpuppy/actions/runs/47035889755)

Rawpuppy

Linux
  Extract the whole tar.gz and launch ./rawpuppy from the extracted folder.
  Release builds target glibc 2.35 or newer. Install your distribution's Vulkan
  driver for GPU acceleration. X11 desktops also need libxkbcommon-x11
  (libxkbcommon-x11-0 on Ubuntu and Debian).

macOS
  Open the disk image and drag Rawpuppy into Applications. Double-click the app
  to start editing. The Apple Silicon build requires macOS 14 or newer.
  Preview builds are ad-hoc signed. If Gatekeeper asks for approval, use
  Privacy & Security > Open Anyway after verifying the download.

Windows
  Extract the entire ZIP, then double-click rawpuppy.exe. Choose arm64 for
  Windows on Arm and x86_64 for Intel or AMD processors. Preview builds are
  unsigned. Keep the resources folder beside the executable.

Opening a photo
  Drop a photo onto the open editor. JPEG, TIFF, PNG and EXR work immediately.
  Run the one-time setup below before opening your first Bayer RAW.

  Install uv from https://docs.astral.sh/uv/getting-started/installation/
  and obtain access to the DINOv3 backbone at
  https://huggingface.co/facebook/dinov3-convnext-small-pretrain-lvd1689m
  Sign in with an authorized Hugging Face account or set HF_TOKEN for setup.
  Then run the command for your download in a terminal.

    Linux      ./rawpuppy setup-reconstruction
    macOS      /Applications/Rawpuppy.app/Contents/MacOS/rawpuppy setup-reconstruction
    Windows    .\rawpuppy.exe setup-reconstruction

  Setup downloads the models to your user cache and prepares them for your GPU.
  On Windows Arm, setup selects the native PyTorch CPU wheel.
  After setup, edit offline.

  Linux and Windows builds can use NVIDIA CUDA. Install a compatible NVIDIA
  driver and CUDA 13 toolkit with NVRTC and headers. Set CUDA_PATH for a custom
  installation and make the toolkit's native DLL directory available on PATH
  on Windows. The editor automatically tries native GPU compute and then CPU
  when CUDA is unavailable. On macOS it uses Metal. Optional LibTorch-based
  removal, corner filling and SAM 3 masks are available in an all-features
  source build.

Command line
  The same executable also exports photos. For example, from the Linux folder,
  run ./rawpuppy export photo.raf preview.jpg --max-edge 1800.

Licenses and source
  Component notices are in resources/licenses (Contents/Resources/licenses in
  the Mac app). The matching rawpuppy-VERSION-source.tar.gz accompanies each
  release. It contains the application and its locked Rust dependencies,
  including Rawler and Lensfun. You may modify and relink these libraries and
  reverse-engineer the combined work to debug your modifications. See
  docs/distribution.md in that archive for offline build instructions.

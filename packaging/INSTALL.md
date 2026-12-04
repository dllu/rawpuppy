Rawpuppy
Built with DINOv3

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
  unsigned. Keep uv.exe and the resources folder beside rawpuppy.exe.

Opening a photo
  Drop your photo onto the editor. Your first Bayer RAW starts a one-time
  download of Python and the compute libraries for your hardware. Allow several
  minutes, an internet connection and several GB of disk space. The download
  includes Fast, Quality, Direct CA and the DINOv3 weights used by Fast and
  Quality. You can also
  prepare the runtime ahead of time from a terminal.

    Linux      ./rawpuppy setup-reconstruction
    macOS      /Applications/Rawpuppy.app/Contents/MacOS/rawpuppy setup-reconstruction
    Windows    .\rawpuppy.exe setup-reconstruction

  Setup verifies the weights and prepares the models in your user cache.
  On Windows Arm, setup selects the native PyTorch CPU wheel.
  After setup, edit offline. If a GPU returns invalid pixels, the photo retries
  automatically using the same preset. To use CPU inference for every photo,
  add --cpu-only to the setup command above. Run setup again without that
  option to recheck your GPU.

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

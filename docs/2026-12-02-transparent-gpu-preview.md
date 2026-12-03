# Transparent JPEG preview on Windows

A Windows 11 user with a Ryzen 7 5700U saw a checkerboard, an empty histogram and a completed wgpu preview for a 2776 × 1864 Sony JPEG. The editor had decoded the photo. A separate JPEG of the same size produced opaque previews on CPU, NVIDIA Vulkan and Mesa software Vulkan. The original file and laptop were unavailable for testing.

Forcing the native GPU to reject the photo kernel reproduced the checkerboard failure. CubeCL 0.10 can return a correctly sized buffer of transparent black pixels while the launch error is still queued. Rawpuppy now checks that queue after readback and sizes workgroups to the adapter's limits. If a driver silently returns an entirely transparent frame, the renderer checks the center pixel against the CPU pipeline. This preserves valid transparent views outside the photo.

The regression test rejects a real dispatch while rendering the bundled London JPEG. Auto must render the same opaque pixels as CPU, and an explicitly selected GPU must return the error. In version 0.1.2, running `.\rawpuppy.exe --backend cpu edit` from the extracted Windows folder lets the user open a photo with CPU rendering.

## Checking the Ryzen laptop

The user subsequently confirmed CPU mode rendered a Sony ARW on the affected laptop, with a populated histogram and navigator. The original blank preview used a different file, `DSC03243.jpg`.

A published Windows 11 Vulkan compute result uses the same Ryzen 7 5700U, Radeon graphics and 16 GB of RAM. A separate 5700U running Mesa on Linux reports a limit of 1,024 invocations per workgroup and 1,024 along the X axis. Rawpuppy 0.1.2 requested 256 along X. The simulated rejection explains how the editor could display an empty frame. Identifying the trigger on the reported laptop requires its Windows driver version and the result of an explicit Vulkan render. [Windows 11 compute result](https://browser.geekbench.com/v7/gpu/105548) · [5700U Vulkan limits](https://openbenchmarking.org/system/2309025-NE-20230902935/AMD%20Ryzen%207%205700U%20-%20AMD%20Lucienne%20512MB%20-%20SLIMBOOK/vulkaninfo)

From PowerShell in the extracted 0.1.3 folder, substitute the original JPEG's path and use a fresh temporary output. Explicit Vulkan mode prints any GPU error to the terminal.

```powershell
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion
.\rawpuppy.exe --backend vulkan export "C:\photos\DSC03243.jpg" "$env:TEMP\rawpuppy-5700u-test.png" --max-edge 992
```

## Release verification

All five 0.1.3 packages exported a visible JPEG with automatic backend selection. Both hosted Windows runners used CPU fallback. The released Linux arm64 executable on a GB10 rendered a 2776 × 1864 test JPEG using both Vulkan and CUDA. The released DMG rendered the same photo using Metal on an M3 Pro. Each 992 × 666 preview had opaque alpha throughout and was within one 8-bit RGB level of the CPU reference. All six archive digests matched the public manifest. [Rawpuppy 0.1.3](https://github.com/dllu/rawpuppy/releases/tag/v0.1.3) · [Native package checks](https://github.com/dllu/rawpuppy/actions/runs/47050650781)

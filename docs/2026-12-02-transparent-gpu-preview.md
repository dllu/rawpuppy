# Transparent JPEG preview on Windows

A Windows 11 user with a Ryzen 7 5700U saw a checkerboard, an empty histogram and a completed wgpu preview for a 2776 × 1864 Sony JPEG. The editor had decoded the photo. A separate JPEG of the same size produced opaque previews on CPU, NVIDIA Vulkan and Mesa software Vulkan. The original file and laptop were unavailable for testing.

Forcing the native GPU to reject the photo kernel reproduced the checkerboard failure. CubeCL 0.10 can return a correctly sized buffer of transparent black pixels while the launch error is still queued. Rawpuppy now checks that queue after readback and sizes workgroups to the adapter's limits. If a driver silently returns an entirely transparent frame, the renderer checks the center pixel against the CPU pipeline. This preserves valid transparent views outside the photo.

The regression test rejects a real dispatch while rendering the bundled London JPEG. Auto must render the same opaque pixels as CPU, and an explicitly selected GPU must return the error. In version 0.1.2, running `.\rawpuppy.exe --backend cpu edit` from the extracted Windows folder lets the user open a photo with CPU rendering.

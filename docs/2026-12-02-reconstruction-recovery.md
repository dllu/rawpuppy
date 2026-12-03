# Recovering a RAW when the accelerator returns invalid pixels

A Windows user reported that Fast produced NaN or infinity after setup selected TensorRT. Quality opened the photo. The machine’s driver, failing RAW and hardware diagnosis were unavailable.

The worker now retries the same photo and preset on native CUDA after an invalid TensorRT result, then on FP32 CPU if needed. It discards partial RGB between attempts. Other accelerators retry on CPU. Progress identifies the retry, and the result records the backend that produced it. If every backend returns invalid pixels, the editor suggests the other preset and the worker log identifies each failing backend and sensor row range.

Setup now probes textured, full-size tiles with signed shadows, highlights and camera gains. TensorRT exercises adjacent tiles and, for batched Quality, a trailing partial batch. Each preset can independently select a smaller plan, native inference or CPU during setup. The Windows installer also accepts `setup-reconstruction --cpu-only`.

Failed and completed jobs release the staged Bayer and RGB files. Opening another Bayer image sweeps abandoned jobs, including older Windows directories that lost their lease marker while a file was still mapped. Each active job holds an OS lock.

On an NVIDIA GB10, both production checks passed at 1472 pixels for Fast and 512 pixels with a batch of four for Quality. Injecting a NaN in the last sensor strip of an actual Fast inference exercised both TensorRT → CUDA and TensorRT → CUDA → CPU. In each case, all RGB and clipping data matched a clean run on the final backend byte for byte. Regression tests cover late-strip corruption, failed native CUDA allocation, exhausted retries, setup fallback, active leases, and cleanup on failure.

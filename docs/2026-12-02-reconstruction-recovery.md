# Recovering a RAW when the accelerator returns invalid pixels

A Windows user reported that Fast produced NaN or infinity after setup selected TensorRT. Quality opened the photo. The machine’s driver, failing RAW and hardware diagnosis were unavailable.

The worker now retries the same photo and preset on native CUDA after an invalid TensorRT result, then on FP32 CPU if needed. It discards partial RGB between attempts. Other accelerators retry on CPU. Progress identifies the retry, and the result records the backend that produced it. If every backend returns invalid pixels, the editor suggests the other preset and the worker log identifies each failing backend and sensor row range.

Setup now probes textured, full-size tiles with signed shadows, highlights and camera gains. TensorRT exercises adjacent tiles and, for batched Quality, a trailing partial batch. Each preset can independently select a smaller plan, native inference or CPU during setup. The Windows installer also accepts `setup-reconstruction --cpu-only`.

Failed and completed jobs release the staged Bayer and RGB files. Opening another Bayer image sweeps abandoned jobs, including older Windows directories that lost their lease marker while a file was still mapped. Each active job holds an OS lock.

On an NVIDIA GB10, both production checks passed at 1472 pixels for Fast and 512 pixels with a batch of four for Quality. Injecting a NaN in the last sensor strip of an actual Fast inference exercised both TensorRT → CUDA and TensorRT → CUDA → CPU. In each case, all RGB and clipping data matched a clean run on the final backend byte for byte. Regression tests cover late-strip corruption, failed native CUDA allocation, exhausted retries, setup fallback, active leases, and cleanup on failure.

The Windows package exported Fast and Quality from a fresh cache, and the Windows failure test reproduced a sharing violation when inference retained a view of the Bayer array. The worker now reads directly into an owned NumPy array on Windows, which closes the input file before inference starts. The M3 Pro package upgraded a legacy profile, reclaimed an abandoned job and exported both presets through MPS and Metal. The Linux arm64 package ran both presets on CPU with CUDA rendering on the GB10. End-to-end CLI checks exercised a failed job, both successful retries and a recovered cache hit with identical exported pixels.

## Release verification

The tagged Windows x86_64 ZIP installed into an empty cache without a Hub account, exported the Bayer fixture in Fast and Quality, and passed all five worker tests. After injecting invalid pixels, Windows could immediately delete the Bayer file for every retry outcome. The tagged DMG passed on the M3 Pro, and the tagged Linux arm64 archive passed both recovery paths on the NVIDIA GB10. All five native packages passed their smoke tests. The published six archives match SHA256SUMS and GitHub’s release digests. [Native package checks](https://github.com/dllu/rawpuppy/actions/runs/47060092495) · [Rawpuppy 0.1.4](https://github.com/dllu/rawpuppy/releases/tag/v0.1.4)

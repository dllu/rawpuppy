# Parallel Bayer reconstruction on the GB10

Rawpuppy admits up to four different photos on a Linux GB10 with TensorRT. A single local service owns the queue for all editors and exports. It starts inference processes on demand, reuses a process with the requested preset when available and keeps one photo's TensorRT bindings and PyTorch precision settings inside that process.

## Throughput and memory

The inputs were normalized Bayer data from GFX 100S photos DSCF0027, DSCF3901 and DSCF0638. Each reconstruction covered 11,648 × 8,736 active sites, produced full-resolution camera RGB and wrote the integer clipping masks. Fast used 1,472-pixel tiles. Quality used batches of four 512-pixel tiles. The plans and processes were warm. The worker timer spans Bayer staging in memory through the final RGB file write.

| Preset | Inference processes | Photos | Batch wall time | Photos/min | Observed drop in available RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 1 | 3 | 35.73 s | 5.04 | 9.0 GiB |
| Fast | 2 | 3 | 32.32 s | 5.57 | 15.5 GiB |
| Fast | 3 | 3 | 25.79 s | 6.98 | 25.1 GiB |
| Fast | 4 | 4 | 31.08 s | **7.72** | 28.5 GiB |
| Fast | 5 | 5 | 40.02 s | 7.50 | 35.5 GiB |
| Quality | 1 | 3 | 97.78 s | 1.84 | 7.8 GiB |
| Quality | 2 | 2 | 54.57 s | 2.20 | 14.7 GiB |
| Quality | 4 | 4 | 84.98 s | **2.82** | 34.4 GiB |

Each additional copy beyond the three distinct photos had its own output. The two-process Fast batch includes a final photo running alone. Memory is the change from before initialization to the lowest Linux `MemAvailable` sample during the measured batch, sampled every 150 ms. Other applications were running on the workstation. These figures include their activity and vary with the scene, available memory and GPU load.

On the same three Fast inputs, two threads sharing a TensorRT stream took 38.55 s. Separate CUDA streams with synchronized model calls took 35.86 s. Overlapping two photos' input and output work around a single model took 34.60 s. Four independent processes gave the highest measured throughput. A fifth cost another 7 GiB and increased individual photo latency.

## Separate Rawpuppy instances

Four release-build CLI processes exported DSCF0027, DSCF3901, DSCF0638 and DSCF1129 simultaneously. Each invocation decoded its own GFX RAW, requested full-resolution Fast inference, verified and published its RGB cache file, then rendered an 800-pixel JPEG with the CPU compositor. Each build used a private cache and warm worker. Two ISO overrides forced fresh reconstructions. The second round reversed the order of the builds.

| Effective ISO | Previous serial service | Parallel queue |
| --- | ---: | ---: |
| 211 | 51.66 s | 39.03 s |
| 213 | 47.73 s | 41.03 s |

Across both rounds, the eight exports finished in 80.06 s with the new queue and 99.39 s with the previous service, a **24% throughput increase**. All eight decoded JPEGs matched their serial counterparts pixel-for-pixel. A separate simultaneous cold start with three distinct photos and a duplicate launched one service, made three inference requests and served the duplicate from cache.

A mixed Fast and Quality batch also served a duplicate Quality request and reopened all three results from cache with identical pixels. The six full-resolution cache entries still present in both test directories matched in length and BLAKE3 digest, including their clipping masks. Linux recorded zero cgroup OOM events and zero OOM kills during the sweeps.

With the installed 1.3.0 runtime, six simultaneous clients held four admissions. Each disconnect admitted one waiting client. Four uncached 102 MP exports through the default CUDA compositor produced 1,200 × 900 JPEGs in 31.53 s wall time. Those exports used denoising ISO 771 and the installed-model tests had already warmed the worker.

## Admission under memory pressure

A cold 102 MP GFX request reserves about 11.1 GiB. The estimate includes a 5 GiB model and tile allowance plus 32 bytes per sensor pixel and 32 bytes per padded active pixel for staging, blending, correction, output and client readback. A matching idle process can reuse its measured CUDA allocator reservation, capped at the model allowance. The service checks live host and cgroup availability against outstanding reservations and leaves 8 GiB for the system. The budget uses physical RAM. [NVIDIA's guidance on DGX Spark memory reporting](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html)

Queued clients write their Bayer files after admission. The slot stays reserved until the editor reads and checksums the full RGB result or disconnects. A recoverable allocation failure retires that inference process and retries once after other reconstructions drain. A dead child affects its own request and a later request can start a replacement. The service can release idle processes under memory pressure and exits after five minutes idle.

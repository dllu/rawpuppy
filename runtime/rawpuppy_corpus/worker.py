"""Per-user, demand-started inference server. Bulk data stays in private mapped files."""

import hmac
import json
import os
import secrets
import select
import socket
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, nullcontext
from functools import partial
from pathlib import Path

from . import RECONSTRUCTION_VERSION
from .admission import STALL_SECONDS, PhotoBudget, working_bytes


class NonfiniteOutput(ValueError):
    """The inference backend returned NaN or infinity for finite sensor data."""


def reflect(indices, length):
    import numpy as np

    period = max(1, 2 * (length - 1))
    position = indices % period
    return np.minimum(position, period - position)


def develop(engine, directory, spec, progress, heartbeat=None):
    import numpy as np

    w, h = spec["sensor"]
    left, top = spec["origin"]
    width, height = spec["active"]
    phases = np.array(spec["colors"]).reshape(2, 2)
    if os.name == "nt":
        # Views retained by a tensor, callback or traceback can outlive this attempt.
        # Read into the array directly so none of those views can pin a Windows file.
        raw = np.fromfile(directory / "bayer", dtype=np.float32, count=h * w).reshape(
            h, w
        )
    else:
        raw = np.memmap(directory / "bayer", dtype=np.float32, mode="c", shape=(h, w))
    if spec["hot"]:
        # Read all neighbors from the immutable observation. Strip processing avoids
        # a full allocation for each of the four neighbor planes on a 100 MP frame.
        corrected = np.empty_like(raw, subok=False)
        xs = np.arange(w)
        for start in range(0, h, 128):
            rows = np.arange(start, min(start + 128, h))
            center = raw[rows]
            neighbors = np.stack(
                [center[:, reflect(xs + d, w)] for d in (-2, 2)]
                + [raw[reflect(rows + d, h)] for d in (-2, 2)]
            )
            median = np.median(neighbors, axis=0, overwrite_input=True)
            corrected[rows] = np.where(
                (center > 0.02) & (center > 4 * np.maximum(median, 0) + 0.02),
                median,
                center,
            )
        raw = corrected
    active = raw[top : top + height, left : left + width]
    colors = (
        phases[np.ix_((np.arange(2) + top) % 2, (np.arange(2) + left) % 2)]
        .ravel()
        .tolist()
    )
    field = None
    if spec.get("preset") == "direct-ca":
        from .ca_field import fit_field, rectified_flags
        from .engine import iso_noise

        field = fit_field(active, colors, spec.get("ca_seed"), *iso_noise(spec["iso"]))
    result = engine.restore(
        active,
        colors,
        spec["wb"],
        spec["matrix"],
        spec["iso"],
        progress,
        ca_field=field,
    )
    with (directory / "rgb").open("wb") as output:
        xs = left + reflect(np.arange(w) - left, width)
        for start in range(0, h, 128):
            if heartbeat:
                heartbeat()
            ys = reflect(np.arange(start, min(start + 128, h)) - top, height)
            # Advanced indexing interleaves the planar prediction in bounded strips.
            strip = np.empty((len(ys), w, 3), dtype=np.float32)
            if top <= start and start + len(ys) <= top + height:
                strip[:, left : left + width] = result[
                    start - top : start - top + len(ys)
                ]
            else:
                strip[:, left : left + width] = result[ys]
            if left:
                strip[:, :left] = strip[:, xs[:left]]
            if left + width < w:
                strip[:, left + width :] = strip[:, xs[left + width :]]
            if not np.isfinite(strip).all():
                if any(
                    not np.isfinite(raw[y : y + 128]).all() for y in range(0, h, 128)
                ):
                    raise ValueError("The RAW contains nonfinite Bayer samples")
                raise NonfiniteOutput(
                    f"{engine.preset} on {engine.label} produced nonfinite RGB in sensor rows "
                    f"{start + 1}–{start + len(ys)}"
                )
            output.write(strip)
        if spec["integer"]:
            # Collect the clipping provenance of each original CFA cell, then extend
            # the active image's masks through the same reflected margins as its RGB.
            cells = np.zeros(((h + 1) // 2, (w + 1) // 2), dtype=np.uint8)
            for dy in range(2):
                for dx in range(2):
                    plane = raw[dy::2, dx::2]
                    flags = ((plane >= 0.98) & (plane <= 1.0)).astype(np.uint8) << int(
                        phases[dy, dx]
                    )
                    cells |= np.pad(
                        flags,
                        (
                            (0, cells.shape[0] - plane.shape[0]),
                            (0, cells.shape[1] - plane.shape[1]),
                        ),
                        mode="edge",
                    )
            for first in range(0, h, 128):
                if heartbeat:
                    heartbeat()
                yy = top + reflect(np.arange(first, min(h, first + 128)) - top, height)
                if field is not None:
                    flags = rectified_flags(
                        cells, xs, yy, (left, top), active.shape, field
                    ).ravel()
                else:
                    flags = cells[yy[:, None] // 2, xs[None, :] // 2].ravel()
                flags = (
                    np.pad(flags, (0, -len(flags) % 4)).reshape(-1, 4).astype(np.uint32)
                )
                words = (
                    0x3F800000
                    | flags[:, 0]
                    | flags[:, 1] << 3
                    | flags[:, 2] << 6
                    | flags[:, 3] << 9
                )
                output.write(words)


# Each inference process runs one photo at a time. TensorRT bindings, streams,
# PyTorch precision settings and the cached model are local to that process.
_engine = None


def reconstruct_photo(directory, request, installed, conn, heartbeat=None):
    global _engine
    import torch

    try:
        preset = request.get("preset", "fast")
        backend = installed["backend"]
        if _engine is None or _engine.preset != preset or _engine.label != backend:
            release_cuda = (
                _engine is not None
                and _engine.device.type == "cuda"
                and _engine.label != backend
            )
            _engine = None
            if release_cuda:
                torch.cuda.empty_cache()
            from .engine import Engine

            device_changed = "Compute device changed. Run rawpuppy setup-reconstruction (source builds: python3 tools/install_reconstruction.py) again"
            if (
                backend != "cpu"
                and installed.get("device") == "NVIDIA GB10"
                and (
                    not torch.cuda.is_available()
                    or torch.cuda.get_device_name() != "NVIDIA GB10"
                )
            ):
                raise RuntimeError(device_changed)
            engine = Engine(
                directory.parent,
                preset=preset,
                trt=backend == "TensorRT",
                trt_tile=installed["tile"],
                batch=installed.get("batch", 1),
                vulkan=backend == "Vulkan",
                cpu_only=backend == "cpu",
            )
            if engine.label != installed["backend"]:
                raise RuntimeError(device_changed)
            _engine = engine

        def progress(done, total):
            if heartbeat:
                # There is still a final transfer, blend and smooth-field fit.
                heartbeat(force=done == total)
            conn.sendall(json.dumps({"tiles": [done, total]}).encode() + b"\n")

        with (
            torch.backends.mkldnn.flags(enabled=False)
            if installed.get("reference_cpu")
            else nullcontext()
        ):
            develop(_engine, directory, request, progress, heartbeat)
        return torch.cuda.memory_reserved() if _engine.trt else 0
    except torch.OutOfMemoryError as exc:
        # A plain exception crosses the process boundary without importing Torch
        # (and its accelerator runtime) into the lightweight socket server.
        raise MemoryError(str(exc)) from None


def run_with_recovery(run, directory, request, installed, conn):
    primary = installed["backend"]
    preset = request.get("preset", "fast")
    try:
        run(directory, request, installed, conn)
        return primary, False
    except NonfiniteOutput as exc:
        print(exc, file=sys.stderr, flush=True)

    # The failed attempt has unwound before another full-resolution frame is allocated.
    # Each attempt opens the private RGB file with "wb", replacing partial strips.
    alternatives = ("cuda", "cpu") if primary == "TensorRT" else ("cpu",)
    other = "Quality" if preset == "fast" else "Fast"
    for backend in alternatives:
        print(f"Retrying {preset} on {backend}.", file=sys.stderr, flush=True)
        conn.sendall(
            json.dumps({"retry_backend": backend, "tiles": [0, 0]}).encode() + b"\n"
        )
        options = {
            **installed,
            "backend": backend,
            "tile": 512,
            "batch": 1,
            "reference_cpu": primary == "cpu",
        }
        try:
            run(directory, request, options, conn)
            return backend, True
        except NonfiniteOutput as exc:
            print(exc, file=sys.stderr, flush=True)
        except (MemoryError, RuntimeError) as exc:
            if backend == "cpu":
                message = (
                    f"{preset.title()} returned invalid pixels on {primary}. "
                    f"The CPU retry could not finish: {exc}. Try the {other} preset under Sensor."
                )
                if isinstance(exc, MemoryError):
                    raise MemoryError(message) from exc
                raise RuntimeError(message) from exc
            print(f"Native CUDA retry failed: {exc}", file=sys.stderr, flush=True)
    raise ValueError(
        f"{preset.title()} reconstruction returned invalid pixels, including on CPU. "
        f"Try the {other} preset under Sensor. See worker.log for the backend details."
    )


def serve_photo(conn, request, root, profiles, budget):
    directory = Path(request["job"]).resolve()
    if directory.parent != root or not directory.name.startswith("job-"):
        raise ValueError("Invalid work directory")
    preset = request.get("preset", "fast")
    installed = profiles[preset]
    if installed.get("reconstruction_version") != RECONSTRUCTION_VERSION:
        raise RuntimeError(
            "Run rawpuppy setup-reconstruction (source builds: python3 tools/install_reconstruction.py) to update AI reconstruction"
        )

    size = working_bytes(request, installed["tile"]) if budget else 0
    exclusive = False
    for retry in (False, True):
        with (
            budget.reserve(size, preset=preset, exclusive=exclusive)
            if budget
            else nullcontext()
        ) as process:
            # A queued editor may have gone away during admission or while
            # its child was stuck. Never retry an abandoned photo.
            if (
                budget
                and select.select([conn], [], [], 0)[0]
                and not conn.recv(1, socket.MSG_PEEK)
            ):
                return
            if not retry and request.get("deferred_input"):
                conn.sendall(b'{"stage_input":true}\n')
                if budget:
                    conn.settimeout(STALL_SECONDS)
                with conn.makefile("rb") as reader:
                    staged = reader.readline(16)
                    if not staged:
                        return
                    if staged != b"staged\n":
                        raise ValueError("Bayer input was not staged")
                conn.settimeout(None)
            run = (
                partial(process.run, reconstruct_photo)
                if process
                else reconstruct_photo
            )
            try:
                backend, recovered = run_with_recovery(
                    run, directory, request, installed, conn
                )
            except BrokenProcessPool as exc:
                # The watchdog exits just the affected child. Its pool is
                # already retired. Reuse the staged Bayer with a new admission.
                message = (
                    f"Inference child stopped for {directory.name} ({preset}). "
                    f"Check {root / 'stalls.log'} for a timeout trace."
                )
                if retry:
                    raise RuntimeError(message) from exc
                print(message, file=sys.stderr, flush=True)
                continue
            except MemoryError:
                if not budget or retry:
                    raise
                # External GPU allocations can race the preflight check.
                # Retry once after draining peers and releasing idle models.
                exclusive = True
                continue
            reply = {
                "backend": backend,
                "recovered": recovered,
                "preset": preset,
                "reconstruction_version": RECONSTRUCTION_VERSION,
            }
            conn.sendall(json.dumps(reply).encode() + b"\n")
            if budget and request.get("deferred_input"):
                # The editor holds the socket through RGB readback. Client
                # exit releases the slot too.
                conn.settimeout(STALL_SECONDS)
                try:
                    conn.recv(1)
                except TimeoutError:
                    print(
                        f"Readback timed out for {directory.name}",
                        file=sys.stderr,
                        flush=True,
                    )
        return


def main():
    if os.name == "posix":
        os.setsid()
    root = Path(sys.argv[1]).resolve()
    token = secrets.token_hex(32)
    last_activity = time.monotonic()

    def run(conn, request):
        nonlocal last_activity
        with conn:
            try:
                serve_photo(conn, request, root, profiles, budget)
            except (BrokenPipeError, ConnectionResetError):
                return  # The editor closed its request.
            except Exception as exc:  # noqa: BLE001 (report individual request failures to the editor)
                traceback.print_exc()
                reply = {"error": str(exc) or type(exc).__name__}
                # An exception frame can retain the Bayer memmap on Windows.
                # Release its locals before telling the editor it may remove the job.
                traceback.clear_frames(exc.__traceback__)
            else:
                return
            finally:
                last_activity = time.monotonic()
            try:
                conn.sendall(json.dumps(reply).encode() + b"\n")
            except OSError:
                pass

    profile = (root / "profile.json").read_bytes()
    profiles = json.loads(profile)
    profiles = profiles.get("presets", {"fast": profiles})
    gb10 = sys.platform == "linux" and all(
        profiles.get(preset, {}).get("backend") == "TensorRT"
        and profiles[preset].get("device") == "NVIDIA GB10"
        for preset in ("fast", "quality")
    )
    # A fifth process lowered measured throughput on 102 MP GB10 reconstructions.
    limit = 4 if gb10 else 1
    jobs = set()
    with ExitStack() as stack:
        budget = PhotoBudget() if gb10 else None
        if budget:
            stack.callback(budget.close)
        queue = stack.enter_context(ThreadPoolExecutor(max_workers=limit))
        server = stack.enter_context(socket.socket())
        server.bind(("127.0.0.1", 0))
        server.listen()
        print(json.dumps({"port": server.getsockname()[1], "token": token}), flush=True)
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        while True:
            jobs = {job for job in jobs if not job.done()}
            timeout = 300 if jobs else last_activity + 300 - time.monotonic()
            if timeout <= 0:
                break
            server.settimeout(timeout)
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            try:
                conn.settimeout(5)
                with conn.makefile("rb") as reader:
                    if not hmac.compare_digest(
                        reader.readline(80).rstrip(), token.encode()
                    ):
                        conn.close()
                        continue
                    if (root / "profile.json").read_bytes() != profile:
                        conn.close()
                        break
                    conn.sendall(b"ready\n")
                    request = json.loads(reader.readline(65536))
                conn.settimeout(None)
                jobs.add(queue.submit(run, conn, request))
            except (OSError, ValueError):
                conn.close()


if __name__ == "__main__":
    main()

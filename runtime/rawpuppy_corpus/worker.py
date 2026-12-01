"""Per-user, demand-started inference server. Bulk data stays in private mapped files."""

import hmac
import json
import os
import secrets
import socket
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import RECONSTRUCTION_VERSION


def reflect(indices, length):
    import numpy as np

    period = max(1, 2 * (length - 1))
    position = indices % period
    return np.minimum(position, period - position)


def develop(engine, directory, spec, progress):
    import numpy as np

    w, h = spec["sensor"]
    left, top = spec["origin"]
    width, height = spec["active"]
    phases = np.array(spec["colors"]).reshape(2, 2)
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
    result = engine.restore(
        active, colors, spec["wb"], spec["matrix"], spec["iso"], progress
    )
    with (directory / "rgb").open("wb") as output:
        xs = left + reflect(np.arange(w) - left, width)
        for start in range(0, h, 128):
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
                raise ValueError("Nonfinite AI reconstruction output")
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
                yy = top + reflect(np.arange(first, min(h, first + 128)) - top, height)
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


def main():
    if os.name == "posix":
        os.setsid()
    root = Path(sys.argv[1]).resolve()
    token = secrets.token_hex(32)
    engine = None

    def run(conn, request):
        nonlocal engine
        with conn:
            try:
                directory = Path(request["job"]).resolve()
                if directory.parent != root or not directory.name.startswith("job-"):
                    raise ValueError("Invalid work directory")
                preset = request.get("preset", "fast")
                installed = profiles[preset]
                if installed.get("reconstruction_version") != RECONSTRUCTION_VERSION:
                    raise RuntimeError(
                        "Run python3 tools/install_reconstruction.py to update AI reconstruction"
                    )
                if engine is None or engine.preset != preset:
                    # The serial worker owns one resident model across all editors.
                    engine = None
                    from .engine import Engine

                    engine = Engine(
                        root,
                        preset=preset,
                        trt=installed["backend"] == "TensorRT",
                        trt_tile=installed["tile"],
                        batch=installed.get("batch", 1),
                        vulkan=installed["backend"] == "Vulkan",
                    )
                    if engine.label != installed["backend"]:
                        engine = None
                        raise RuntimeError(
                            "Compute device changed. Run python3 tools/install_reconstruction.py again"
                        )

                def progress(done, total):
                    conn.sendall(json.dumps({"tiles": [done, total]}).encode() + b"\n")

                develop(engine, directory, request, progress)
                reply = {
                    "backend": engine.label,
                    "preset": preset,
                    "reconstruction_version": RECONSTRUCTION_VERSION,
                }
            except Exception as exc:  # noqa: BLE001 (report individual request failures to the editor)
                traceback.print_exc()
                reply = {"error": f"{type(exc).__name__}: {exc}"}
            try:
                conn.sendall(json.dumps(reply).encode() + b"\n")
            except OSError:
                pass

    profile = (root / "profile.json").read_bytes()
    profiles = json.loads(profile)
    profiles = profiles.get("presets", {"fast": profiles})
    last_job = None
    with ThreadPoolExecutor(max_workers=1) as queue, socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(8)
        server.settimeout(300)
        print(json.dumps({"port": server.getsockname()[1], "token": token}), flush=True)
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        while True:
            try:
                conn, _ = server.accept()
            except TimeoutError:
                if last_job is None or last_job.done():
                    break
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
                last_job = queue.submit(run, conn, request)
            except (OSError, ValueError):
                conn.close()


if __name__ == "__main__":
    main()

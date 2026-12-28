"""Admission budget for concurrent TensorRT reconstructions on the unified-memory GB10."""

import faulthandler
import multiprocessing
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from pathlib import Path

GIB = 1024**3
HEADROOM = 8 * GIB
MODEL_WORKSPACE = 5 * GIB
STALL_SECONDS = 300


def available_bytes():
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        available = (
            int(next(s.split()[1] for s in lines if s.startswith("MemAvailable:")))
            * 1024
        )
    except (OSError, ValueError, StopIteration):
        return None
    # A container or user slice may have a tighter budget than the host.
    root = Path("/sys/fs/cgroup")
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
        group = next(s[3:] for s in lines if s.startswith("0::"))
        path = (root / group.lstrip("/")).resolve()
        if not path.is_relative_to(root):
            path = root  # Only the namespace root is visible in this container.
        while path.is_relative_to(root):
            limit = path / "memory.max"
            if limit.is_file() and (value := limit.read_text().strip()) != "max":
                remaining = int(value) - int((path / "memory.current").read_text())
                available = min(available, max(0, remaining))
            path = path.parent
    except (OSError, ValueError, StopIteration):
        pass
    return available


def working_bytes(spec, tile):
    width, height = spec["sensor"]
    w, h = spec["active"]
    if not (0 < w <= width and 0 < h <= height and tile > 0):
        raise ValueError("Invalid sensor or tile dimensions")
    padded = max(tile, w + w % 2) * max(tile, h + h % 2)
    # Account for model and tile workspace, Bayer input, RGB and client readback,
    # clipping, the optional hot-pixel copy, padded blending and smooth-field fit.
    return MODEL_WORKSPACE + 32 * width * height + 32 * padded


def _guarded_photo(function, directory, request, installed, conn, timeout):
    # Only run in a dedicated one-photo child. The native watchdog can dump
    # the stack and exit even if a library call never releases the GIL.
    # Keep the trace across service restarts, which truncate worker.log.
    with (directory.parent / "stalls.log").open("ab") as log:
        next_refresh = 0

        def heartbeat(*, force=False):
            nonlocal next_refresh
            now = time.monotonic()
            if force or now >= next_refresh:
                faulthandler.dump_traceback_later(timeout, file=log, exit=True)
                # Rearming starts a thread. Avoid doing it for every batch.
                next_refresh = now + min(5, timeout / 10)

        heartbeat(force=True)
        try:
            return function(directory, request, installed, conn, heartbeat)
        finally:
            faulthandler.cancel_dump_traceback_later()


class InferenceProcess:
    def __init__(self):
        self.pool = None
        self.preset = None
        self.warm_bytes = 0

    def run(self, function, directory, request, installed, conn):
        if self.pool is None:
            # A fresh interpreter isolates CUDA contexts and Torch precision settings.
            self.pool = ProcessPoolExecutor(
                1, mp_context=multiprocessing.get_context("spawn")
            )
        self.preset = None
        self.warm_bytes = 0
        try:
            held = self.pool.submit(
                _guarded_photo,
                function,
                directory,
                request,
                installed,
                conn,
                STALL_SECONDS,
            ).result()
        except (BrokenProcessPool, MemoryError):
            self.close()
            raise
        self.preset = request.get("preset", "fast")
        self.warm_bytes = min(held, MODEL_WORKSPACE)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None


class PhotoBudget:
    def __init__(self, available=available_bytes):
        self.available = available
        self.idle = []
        self.reserved = 0
        self.exclusive = False
        self.condition = threading.Condition()
        self.turn = threading.Lock()

    def close(self):
        with self.condition:
            for process in self.idle:
                process.close()
            self.idle.clear()

    @contextmanager
    def reserve(self, size, *, preset="fast", exclusive=False):
        # Recheck both currently available RAM and outstanding commitments. An
        # admitted client can still be staging its Bayer file with almost its
        # entire peak allocation ahead of it.
        with self.turn, self.condition:
            while True:
                warm = next((p for p in self.idle if p.preset == preset), None)
                cost = size - (warm.warm_bytes if warm else 0)
                free = self.available()
                if not self.reserved:
                    if self.idle and (
                        exclusive or (free is not None and free < HEADROOM + cost)
                    ):
                        self.close()
                        continue
                    if free is not None and free < HEADROOM + cost:
                        raise MemoryError(
                            f"Reconstruction needs {(HEADROOM + cost) / GIB:.1f} GiB "
                            f"including system headroom. {free / GIB:.1f} GiB is available."
                        )
                    break
                if (
                    not (exclusive or self.exclusive)
                    and free is not None
                    and free >= HEADROOM + self.reserved + cost
                ):
                    break
                self.condition.wait(timeout=1)  # Other applications may release RAM.
            if warm:
                self.idle.remove(warm)
                process = warm
            else:
                process = self.idle.pop() if self.idle else InferenceProcess()
            self.reserved += cost
            self.exclusive = exclusive
        try:
            yield process
        finally:
            with self.condition:
                if process.pool is not None:
                    self.idle.append(process)
                self.reserved -= cost
                self.exclusive = False
                self.condition.notify_all()

import os
import socket
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from rawpuppy_corpus import RECONSTRUCTION_VERSION
from rawpuppy_corpus.admission import GIB, PhotoBudget
from rawpuppy_corpus.worker import serve_photo


def report_pid(directory, request, installed, conn):
    conn.sendall(os.getpid().to_bytes(8))
    if conn.recv(1) == b"x":
        os._exit(1)
    return 0


def fail_once(directory, request, installed, conn):
    marker = directory / "first"
    if not marker.exists():
        marker.write_text(str(os.getpid()))
        raise MemoryError("simulated allocation failure")
    assert marker.read_text() != str(os.getpid())
    return 0


class WorkerTests(unittest.TestCase):
    def test_retry_uses_the_staged_input_and_holds_memory_through_readback(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
            job = root / "job-test"
            job.mkdir()
            budget = PhotoBudget(lambda: 64 * GIB)
            stack.callback(budget.close)
            stack.enter_context(
                patch("rawpuppy_corpus.worker.reconstruct_photo", fail_once)
            )
            threads = stack.enter_context(ThreadPoolExecutor(1))
            server, client = socket.socketpair()
            stack.enter_context(server)
            stack.enter_context(client)
            client.settimeout(10)
            reader = stack.enter_context(client.makefile("rb"))
            request = {
                "job": str(job),
                "sensor": [100, 100],
                "active": [100, 100],
                "deferred_input": True,
            }
            profiles = {
                "fast": {
                    "tile": 512,
                    "backend": "TensorRT",
                    "reconstruction_version": RECONSTRUCTION_VERSION,
                }
            }
            future = threads.submit(
                serve_photo, server, request, root, profiles, budget
            )
            self.assertIn(b'"stage_input"', reader.readline())
            client.sendall(b"staged\n")
            self.assertIn(b'"backend"', reader.readline())
            self.assertTrue(budget.exclusive)
            self.assertGreater(budget.reserved, 0)
            client.shutdown(socket.SHUT_WR)
            future.result(timeout=10)
            self.assertEqual(budget.reserved, 0)

    def test_concurrent_presets_reuse_their_process_and_survive_a_sibling_exit(self):
        with ExitStack() as stack:
            budget = PhotoBudget(lambda: 64 * GIB)
            stack.callback(budget.close)
            threads = stack.enter_context(ThreadPoolExecutor(2))

            def run(preset, server):
                with budget.reserve(GIB, preset=preset) as process:
                    process.run(report_pid, None, {"preset": preset}, {}, server)

            def start(preset):
                server, client = socket.socketpair()
                stack.enter_context(server)
                stack.enter_context(client)
                client.settimeout(10)
                future = threads.submit(run, preset, server)
                with client.makefile("rb") as reader:
                    pid = int.from_bytes(reader.read(8))
                return pid, client, future

            fast_pid, fast, first = start("fast")
            quality_pid, quality, second = start("quality")
            self.assertNotEqual(fast_pid, quality_pid)
            fast.sendall(b".")
            first.result(timeout=10)
            quality.sendall(b".")
            second.result(timeout=10)

            pid, fast, first = start("fast")
            self.assertEqual(pid, fast_pid)
            fast.sendall(b"x")
            with self.assertRaises(BrokenProcessPool):
                first.result(timeout=10)
            pid, quality, second = start("quality")
            self.assertEqual(pid, quality_pid)
            quality.sendall(b".")
            second.result(timeout=10)

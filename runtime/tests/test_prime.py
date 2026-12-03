import unittest
from unittest.mock import Mock, patch

import numpy as np

from rawpuppy_corpus import prime


class SetupTests(unittest.TestCase):
    def test_fast_tensorrt_checks_multiple_full_tiles(self):
        engine = Mock(tile=1472, trt=True)
        engine.restore.return_value = np.zeros(1)
        with patch.object(prime, "Engine", return_value=engine):
            prime.probe_engine(None, preset="fast", trt_tile=1472)
        raw, _, wb, _, iso = engine.restore.call_args.args
        self.assertEqual(raw.shape, (1472, 2928))
        self.assertLess(raw.min(), 0)
        self.assertEqual(raw.max(), 1)
        self.assertGreater(np.std(raw[:, 0]), 0)
        self.assertNotEqual(wb[0], wb[1])
        self.assertGreater(iso, 100)

    def test_rejected_tensorrt_and_native_cuda_profiles_select_verified_cpu(self):
        calls = []
        cpu = object()

        def check(runtime, *, preset, **options):
            self.assertEqual(preset, "fast")
            calls.append(options)
            if options.get("cpu_only"):
                return cpu
            raise RuntimeError("GPU returned invalid pixels")

        with (
            patch.object(prime.torch.cuda, "is_available", return_value=True),
            patch.object(prime.torch.version, "cuda", "13.0"),
            patch.object(
                prime.torch.cuda,
                "get_device_properties",
                return_value=Mock(total_memory=16 * 1024**3),
            ),
            patch.object(prime.torch.cuda, "empty_cache"),
            patch.object(prime.importlib.util, "find_spec", return_value=True),
            patch.object(prime, "probe_engine", side_effect=check),
        ):
            self.assertIs(prime.validated_engine(None, "fast", False), cpu)
        self.assertEqual(
            calls,
            [{"trt_tile": 1472}, {"trt_tile": 512}, {"trt": False}, {"cpu_only": True}],
        )

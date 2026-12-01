import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

from rawpuppy_corpus.admission import GIB, HEADROOM, PhotoBudget, working_bytes


class PhotoBudgetTests(unittest.TestCase):
    def test_accounts_for_padded_tiles_on_a_narrow_sensor(self):
        size = working_bytes({"sensor": [4, 100001], "active": [2, 100001]}, 1472)
        self.assertGreaterEqual(size, 32 * 1472 * 100002)

    def test_overlapping_admissions_reserve_their_future_peak(self):
        available = HEADROOM + 2 * GIB
        budget = PhotoBudget(lambda: available)
        with budget.reserve(GIB), budget.reserve(GIB):
            self.assertEqual(budget.reserved, 2 * GIB)
        self.assertEqual(budget.reserved, 0)

    def test_waits_for_memory_and_releases_after_a_failed_photo(self):
        def check(free):
            checked = threading.Event()

            def available():
                checked.set()
                return free

            budget = PhotoBudget(available)

            def next_photo():
                with budget.reserve(GIB):
                    raise ValueError("invalid photo")

            with ThreadPoolExecutor(1) as pool:
                with budget.reserve(GIB):
                    checked.clear()
                    future = pool.submit(next_photo)
                    self.assertTrue(checked.wait(3))
                    with self.assertRaises(TimeoutError):
                        future.result(timeout=0.05)
                with self.assertRaisesRegex(ValueError, "invalid photo"):
                    future.result(timeout=3)
                self.assertEqual(budget.reserved, 0)

        for free in [HEADROOM + GIB, None]:
            with self.subTest(free=free):
                check(free)

    def test_oversized_single_photo_fails_before_allocating(self):
        budget = PhotoBudget(lambda: HEADROOM + GIB)
        with self.assertRaises(MemoryError), budget.reserve(2 * GIB):
            self.fail("oversized photo admitted")
        with budget.reserve(GIB):
            self.assertEqual(budget.reserved, GIB)

    def test_reclaims_idle_processes_before_refusing_a_lone_photo(self):
        budget = PhotoBudget(Mock(side_effect=[GIB, HEADROOM + GIB]))
        old = Mock(preset="quality")
        budget.idle.append(old)
        with budget.reserve(GIB):
            old.close.assert_called_once_with()

    def test_a_warm_workspace_can_only_be_credited_to_one_matching_photo(self):
        budget = PhotoBudget(lambda: HEADROOM + GIB)
        old = Mock(preset="fast", warm_bytes=GIB)
        budget.idle.append(old)
        with budget.reserve(2 * GIB) as process:
            self.assertIs(process, old)
            self.assertEqual(budget.reserved, GIB)
            self.assertEqual(budget.idle, [])

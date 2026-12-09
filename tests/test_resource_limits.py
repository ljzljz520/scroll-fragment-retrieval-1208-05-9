"""Hard resource red lines.

Two CPU processes serve 1.2M local features and must produce 1000 top-10
boards within 8 seconds while the incremental memory footprint stays below
240 MiB. Memory uses PSS (smaps_rollup) so shared mmap pages of the corpus
are counted fractionally rather than double-counted per process.
"""

import os
import time
import unittest

import _bootstrap  # noqa: F401

from scroll_search.config import EPOCH_V1, PACK_ROOT

TIME_BUDGET_S = 8.0
MEMORY_BUDGET_MIB = 240.0
N_BOARDS = 1000


def _rss_kb(pid: int) -> int:
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    raise RuntimeError("VmRSS unavailable")


def _pss_kb(pid: int) -> int:
    total = 0
    with open(f"/proc/{pid}/smaps_rollup") as f:
        for line in f:
            if line.startswith("Pss:"):
                total += int(line.split()[1])
    return total


def _repeat(batch, n):
    from scroll_search.store import QueryBatch

    idx = __import__("numpy").arange(n) % batch.size
    return QueryBatch(
        batch.query_ids[idx].copy(),
        batch.features[idx].copy(),
        batch.lengths[idx].copy(),
    )


class ResourceLimitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scroll_search.manifest import Manifest
        from scroll_search.service import DistributedService
        from scroll_search.store import load_crop_queries, load_full_queries

        cls.manifest = Manifest.load(EPOCH_V1, PACK_ROOT)
        cls.full = _repeat(load_full_queries(PACK_ROOT), N_BOARDS // 2)
        cls.crop = _repeat(load_crop_queries(PACK_ROOT), N_BOARDS // 2)
        cls.parent_pid = os.getpid()
        cls.parent_before = _rss_kb(cls.parent_pid)
        cls.service = DistributedService(PACK_ROOT, epoch=EPOCH_V1)
        # Warm both workers so index build is excluded from the timed region.
        cls.service.run_batch(_repeat(load_full_queries(PACK_ROOT), 4), cls.manifest)
        cls.service.run_batch(_repeat(load_crop_queries(PACK_ROOT), 4), cls.manifest)

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def test_1000_boards_under_eight_seconds(self):
        start = time.perf_counter()
        b1 = self.service.run_batch(self.full, self.manifest)
        b2 = self.service.run_batch(self.crop, self.manifest)
        elapsed = time.perf_counter() - start
        self.assertEqual(len(b1) + len(b2), N_BOARDS)
        self.assertLessEqual(
            elapsed, TIME_BUDGET_S,
            f"{N_BOARDS} boards took {elapsed:.2f}s > {TIME_BUDGET_S}s",
        )

    def test_incremental_footprint_under_240_mib(self):
        # Exercise the steady-state allocation before measuring.
        self.service.run_batch(self.full, self.manifest)
        time.sleep(0.3)
        parent_delta = (_rss_kb(self.parent_pid) - self.parent_before) / 1024
        worker_pss = sum(_pss_kb(p.pid) for p in self.service._workers) / 1024
        footprint = parent_delta + worker_pss
        self.assertLessEqual(
            footprint, MEMORY_BUDGET_MIB,
            f"incremental footprint {footprint:.1f} MiB > {MEMORY_BUDGET_MIB} MiB",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

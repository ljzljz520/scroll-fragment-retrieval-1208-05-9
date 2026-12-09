"""Kernel-level parity: sharded merge is bit-identical to the whole-corpus run.

The single-process ReferenceEngine evaluates every crop; the distributed
workers evaluate even/odd crop-id parity shards and the coordinator merges
the two per-crop vectors with an element-wise maximum. Because probe
decisions are global and order-stable, the merge must reproduce the
reference score vector exactly (not merely within tolerance).
"""

import unittest

import _bootstrap  # noqa: F401
import numpy as np

from scroll_search.config import EPOCH_V1, PACK_ROOT
from scroll_search.ivf import IVFIndex, crop_max_scores
from scroll_search.store import CorpusStore, load_crop_queries, load_full_queries
from scroll_search.worker import shard_crop_ids


class ShardParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = CorpusStore(PACK_ROOT)
        cls.index = IVFIndex.load(cls.store, PACK_ROOT)
        cls.index.build()
        cls.shards = [shard_crop_ids(w) for w in range(2)]
        cls.full = load_full_queries(PACK_ROOT)
        cls.crop = load_crop_queries(PACK_ROOT)

    def _check_pack(self, batch, label):
        for i in range(batch.size):
            qf = np.ascontiguousarray(batch.features[i])
            whole = crop_max_scores(self.index, qf, allowed_crops=None)
            pieces = [crop_max_scores(self.index, qf, allowed_crops=s) for s in self.shards]
            merged = np.maximum.reduce(pieces)
            # Same finite support and byte-identical values there.
            self.assertTrue(
                np.array_equal(np.isfinite(whole), np.isfinite(merged)),
                f"{label} query {i}: finite crop set differs",
            )
            fin = np.isfinite(whole)
            self.assertEqual(
                float(np.abs(whole[fin] - merged[fin]).max()), 0.0,
                f"{label} query {i}: sharded merge not bit-identical",
            )

    def test_full_pack_bit_identical(self):
        self._check_pack(self.full, "full")

    def test_crop_pack_bit_identical(self):
        self._check_pack(self.crop, "crop")

    def test_shards_partition_every_crop_once(self):
        s0, s1 = self.shards
        self.assertEqual(s0.size + s1.size, 2400)
        self.assertEqual(len(set(s0.tolist()) | set(s1.tolist())), 2400)
        self.assertTrue(set(s0.tolist()).isdisjoint(set(s1.tolist())))
        # Each scroll's eight crops split four/four across the two processes.
        for scroll in range(0, 2400, 8):
            crops = set(range(scroll, scroll + 8))
            self.assertEqual(len(crops & set(s0.tolist())), 4)
            self.assertEqual(len(crops & set(s1.tolist())), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)

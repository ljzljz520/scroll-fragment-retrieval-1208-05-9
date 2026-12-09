"""Attribution correction at board-issuance time.

Two scrolls each held a locally tied high-scoring crop; just before boards
ship, those crops swap owner (epoch v1 -> v2) and a lagging worker submits a
late result. Required behavior:

  * an already-signed v1 board can still resolve its original physical tile,
  * a stale v1 envelope after the swap is rejected, never merged into v2,
  * new queries adopt the corrected attribution -- rank, winning crop ordinal
    and retrieval coordinates -- and match a full single-process v2 run,
  * each worker keeps at most one index epoch resident across the swap.
"""

import unittest

import _bootstrap  # noqa: F401
import numpy as np

from scroll_search.config import EPOCH_V1, EPOCH_V2, PACK_ROOT, SCORE_TOL
from scroll_search.engine import ReferenceEngine
from scroll_search.ivf import IVFIndex
from scroll_search.manifest import Manifest
from scroll_search.service import DistributedService
from scroll_search.store import (
    CorpusStore,
    QueryBatch,
    load_crop_queries,
    load_full_queries,
    load_reference_boards,
)


class ReattributionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v1 = Manifest.load(EPOCH_V1, PACK_ROOT)
        cls.v2 = Manifest.load(EPOCH_V2, PACK_ROOT)
        cls.full = load_full_queries(PACK_ROOT)
        cls.crop = load_crop_queries(PACK_ROOT)
        cls.service = DistributedService(PACK_ROOT, epoch=EPOCH_V1)

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def _small(self, batch, n=8):
        return QueryBatch(batch.query_ids[:n], batch.features[:n], batch.lengths[:n])

    def test_signed_v1_board_keeps_original_tile_after_swap(self):
        signed = self.service.run_batch(self._small(self.full), self.v1)[0]
        self.assertEqual(signed.epoch, EPOCH_V1)
        # Sign first, then correct the attribution.
        self.service.swap_epoch(EPOCH_V2)
        for row in signed.rows:
            rec = self.v1.by_crop[row.winner_crop_id]
            self.assertEqual(row.tile, rec.tile)
            self.assertEqual(row.winner_ord, rec.ord)
            self.assertEqual(tuple(row.xyxy), tuple(rec.xyxy))

    def test_stale_late_envelope_is_rejected(self):
        qf = np.ascontiguousarray(self.full.features[0])
        qid = int(self.full.query_ids[0])
        reply = self.service.submit_stale(EPOCH_V1, qid, qf, target_worker=0)
        self.assertFalse(reply["ok"])
        self.assertEqual(reply["reason"], "stale_epoch")
        self.assertEqual(reply["resident_epoch"], EPOCH_V2)

    def test_v2_boards_match_single_process_corrected_attribution(self):
        store = CorpusStore(PACK_ROOT)
        index = IVFIndex.load(store, PACK_ROOT)
        index.build()
        engine = ReferenceEngine(index, self.v2)

        for batch, label in ((self._small(self.full), "full"), (self._small(self.crop), "crop")):
            ref = engine.run_batch(batch)
            got = self.service.run_batch(batch, self.v2)
            for g, r in zip(got, ref):
                self.assertEqual(g.epoch, EPOCH_V2)
                self.assertEqual(g.scroll_ids(), r.scroll_ids(), f"{label} rank")
                self.assertEqual(g.winner_ids(), r.winner_ids(), f"{label} winner crop")
                gap = max(abs(a - b) for a, b in zip(g.scores(), r.scores()))
                self.assertLessEqual(gap, SCORE_TOL, f"{label} score gap {gap}")
                for row in g.rows:
                    rec = self.v2.by_crop[row.winner_crop_id]
                    self.assertEqual(row.winner_ord, rec.ord)
                    self.assertEqual(tuple(row.xyxy), tuple(rec.xyxy))

    def test_v2_matches_frozen_reference_files(self):
        ref = load_reference_boards(EPOCH_V2, PACK_ROOT)
        got_full = self.service.run_batch(self.full, self.v2)
        got_crop = self.service.run_batch(self.crop, self.v2)
        for got, boards in ((got_full, ref["full"]), (got_crop, ref["crop"])):
            for g, r in zip(got, boards):
                self.assertEqual(g.scroll_ids(), r.scroll_ids())
                self.assertEqual(g.winner_ids(), r.winner_ids())

    def test_moved_crop_owners_and_coordinates(self):
        # The two high-scoring pieces swap owner but keep physical crop ids.
        self.assertNotEqual(self.v1.owner(143), self.v2.owner(143))
        self.assertNotEqual(self.v1.owner(711), self.v2.owner(711))
        self.assertEqual(self.v1.owner(143), self.v2.owner(711))
        self.assertEqual(self.v1.owner(711), self.v2.owner(143))
        for cid in (143, 711):
            rec = self.v2.by_crop[cid]
            self.assertEqual(tuple(rec.xyxy), (4096, 0, 4608, 512))

    def test_only_one_epoch_resident_in_each_worker(self):
        def resident_epochs():
            for q in self.service._task_qs:
                q.put(("resident",))
            seen = []
            for _ in range(self.service.n_workers):
                kind, _wid, ep = self.service._result_q.get(timeout=60)
                self.assertEqual(kind, "resident")
                seen.append(ep)
            return seen

        # Drive the swaps explicitly; do not assume state from sibling tests.
        self.service.swap_epoch(EPOCH_V2)
        self.assertEqual(sorted(resident_epochs()), [EPOCH_V2, EPOCH_V2])
        for ep in (EPOCH_V1, EPOCH_V2, EPOCH_V1):
            self.service.swap_epoch(ep)
            self.assertEqual(sorted(resident_epochs()), [ep, ep])


if __name__ == "__main__":
    unittest.main(verbosity=2)

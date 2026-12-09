"""Two-step accuracy verification.

Step 1 produces frozen single-process reference boards (committed in the
pack via tools/generate_references.py). Step 2 splits every scroll's eight
crops across two worker processes and deliberately dispatches chunks out of
order. For both entry points (full image and local crop) the distributed
boards must reproduce the single-process baseline exactly:

  * the top-10 object (scroll) id list,
  * each object's winning crop id,
  * and an aggregated score gap no larger than SCORE_TOL (0.0002).
"""

import unittest

import _bootstrap  # noqa: F401
import numpy as np

from scroll_search.config import EPOCH_V1, PACK_ROOT, SCORE_TOL, TOP_K
from scroll_search.manifest import Manifest
from scroll_search.service import DistributedService
from scroll_search.store import (
    assert_topk_shape,
    load_crop_queries,
    load_full_queries,
    load_reference_boards,
)


class ParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = Manifest.load(EPOCH_V1, PACK_ROOT)
        cls.reference = load_reference_boards(EPOCH_V1, PACK_ROOT)
        cls.full = load_full_queries(PACK_ROOT)
        cls.crop = load_crop_queries(PACK_ROOT)
        cls.service = DistributedService(PACK_ROOT, epoch=EPOCH_V1)

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def _assert_matches_reference(self, boards, ref_boards, label):
        self.assertEqual(len(boards), len(ref_boards), label)
        worst = 0.0
        for got, ref in zip(boards, ref_boards):
            self.assertEqual(got.query_id, ref.query_id, label)
            self.assertEqual(got.epoch, ref.epoch, label)
            # Exact top-10 object ordering.
            self.assertEqual(
                got.scroll_ids(), ref.scroll_ids(),
                f"{label} query {got.query_id}: scroll top10 differs",
            )
            # Exact winning crop per object (the drill-down piece).
            self.assertEqual(
                got.winner_ids(), ref.winner_ids(),
                f"{label} query {got.query_id}: winner crop differs",
            )
            worst = max(
                worst,
                max(abs(a - b) for a, b in zip(got.scores(), ref.scores())),
            )
        self.assertLessEqual(
            worst, SCORE_TOL,
            f"{label}: max score gap {worst} exceeds {SCORE_TOL}",
        )

    def test_full_query_matches_single_process(self):
        boards = self.service.run_batch(self.full, self.manifest, shuffled_dispatch=True)
        assert_topk_shape(boards, self.full.size)
        self._assert_matches_reference(boards, self.reference["full"], "full")

    def test_crop_query_matches_single_process(self):
        boards = self.service.run_batch(self.crop, self.manifest, shuffled_dispatch=True)
        assert_topk_shape(boards, self.crop.size)
        self._assert_matches_reference(boards, self.reference["crop"], "crop")

    def test_every_scroll_occupies_one_board_row(self):
        boards = self.service.run_batch(self.crop, self.manifest)
        for board in boards:
            self.assertEqual(len(board.rows), TOP_K)
            ids = [r.scroll_id for r in board.rows]
            self.assertEqual(len(set(ids)), TOP_K, "a scroll occupies more than one row")
            # The drill-down tile resolves to the winning crop's record.
            for row in board.rows:
                rec = self.manifest.by_crop[row.winner_crop_id]
                self.assertEqual(row.tile, rec.tile)
                self.assertEqual(row.winner_ord, rec.ord)
                self.assertEqual(tuple(row.xyxy), tuple(rec.xyxy))


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Split-panel inference merged back to one requisition desk.

The panels of one artifact are inferred as separate pieces across four
worker processes and recombined with an element-wise maximum. The merged
per-object score baseline must stay under SHARD_GAP (0.00015) against the
whole-store run, the winning panel must be identical, and the delivered
coordinates must be one of the winning run's candidate regions.
"""

import unittest

import _bootstrap  # noqa: F401
import numpy as np

from scroll_search.restoration import config as cfg
from scroll_search.restoration.matching import (
    match_panels,
    merge_shard_scores,
    score_gap,
    shard_panel_ids,
)
from scroll_search.restoration.requisition import RequisitionDesk
from scroll_search.restoration.store import PanelFeatureStore

from _fixtures import fresh_pack, load_queries


class ShardMergeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = fresh_pack()
        cls.queries = load_queries(cls.pack)
        cls.store = PanelFeatureStore(cls.pack)
        cls.n_workers = 4

    def test_shards_partition_every_panel_once(self):
        shards = [
            shard_panel_ids(self.store, wid, self.n_workers)
            for wid in range(self.n_workers)
        ]
        all_ids = np.array(sorted(self.store.records), dtype=np.int64)
        joined = np.concatenate(shards)
        self.assertEqual(sorted(joined.tolist()), all_ids.tolist())
        self.assertEqual(len(set(joined.tolist())), all_ids.size)

    def test_merged_score_gap_under_threshold(self):
        worst = 0.0
        for (crack_id, scan), row in list(self.queries.items())[:24]:
            whole = match_panels(self.store, row["features"])
            whole_scores = {m.panel_id: m.score for m in whole}
            parts = []
            for wid in range(self.n_workers):
                part_matches = match_panels(
                    self.store, row["features"],
                    allowed_panels=shard_panel_ids(self.store, wid, self.n_workers),
                )
                parts.append({m.panel_id: m.score for m in part_matches})
            merged = merge_shard_scores(parts)
            gap = score_gap(whole_scores, merged)
            worst = max(worst, gap)
            self.assertLess(gap, cfg.SHARD_GAP, f"{crack_id} scan {scan}: {gap}")
            self.assertEqual(
                max(whole_scores, key=lambda p: whole_scores[p]),
                max(merged, key=lambda p: merged[p]),
            )
        # The same kernel on partitioned panels is bit-identical; the gap is
        # zero and must never approach the 0.00015 acceptance ceiling.
        self.assertLess(worst, cfg.SHARD_GAP)

    def test_process_pool_merge_matches_whole_store(self):
        desk = RequisitionDesk(self.pack, n_workers=self.n_workers)
        try:
            row = self.queries[("s000-hc_a", cfg.SCAN_V2)]
            matches, gap = desk.infer_sharded_multiprocess(row["features"])
            self.assertLess(gap, cfg.SHARD_GAP)
            whole = desk.infer_whole(row["features"])
            self.assertEqual(matches[0].panel_id, whole[0].panel_id)
        finally:
            desk.close()

    def test_delivered_region_belongs_to_winning_candidates(self):
        desk = RequisitionDesk(self.pack, n_workers=self.n_workers)
        try:
            result = desk.requisition(
                crack_id="s002-seam",
                scroll_id=self.queries[("s002-seam", cfg.SCAN_V1)]["scroll_id"],
                scan=cfg.SCAN_V1,
                entry=cfg.ENTRY_FULL,
                query=self.queries[("s002-seam", cfg.SCAN_V1)]["features"],
                drawn_local_xyxy=self.queries[("s002-seam", cfg.SCAN_V1)]["local_xyxy"],
            )
            candidate_boxes = {c.claim_xyxy for c in result.candidates}
            self.assertIn(
                self.store.frames[result.ticket.panel_id].xyxy, candidate_boxes
            )
            self.assertLess(result.shard_gap, cfg.SHARD_GAP)
        finally:
            desk.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

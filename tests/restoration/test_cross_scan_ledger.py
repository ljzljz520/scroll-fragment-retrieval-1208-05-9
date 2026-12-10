"""Ledger continuity across the v1 -> v2 rescanning correction.

A crack split across the two overlapping v1 wide pieces may already have a
signed v1 ticket. Re-issuing under v2 must never overwrite that physical
piece with the new narrow crop frame; within one scan, however, a fresh
requisition from either entry must produce the same sealed crack range.
"""

import unittest

import _bootstrap  # noqa: F401

from scroll_search.restoration import config as cfg
from scroll_search.restoration.requisition import RequisitionDesk, RequisitionLedger

from _fixtures import fresh_pack, load_queries


class CrossScanLedgerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = fresh_pack()
        cls.queries = load_queries(cls.pack)

    def _issue(self, desk, crack_id, scan, entry):
        row = self.queries[(crack_id, scan)]
        return desk.requisition(
            crack_id=crack_id,
            scroll_id=row["scroll_id"],
            scan=scan,
            entry=entry,
            query=row["features"],
            drawn_local_xyxy=row["local_xyxy"],
        )

    def test_v2_cannot_overwrite_signed_v1_piece(self):
        desk = RequisitionDesk(self.pack, n_workers=4)
        crack_id = "s001-seam"
        v1 = self._issue(desk, crack_id, cfg.SCAN_V1, cfg.ENTRY_FULL)
        self.assertEqual(v1.ticket.scan, cfg.SCAN_V1)
        v1_panel = v1.ticket.panel_id
        v1_tile = v1.ticket.tile_xyxy

        # Re-requisition under v2 with the new narrow frame; the v1 ticket
        # must survive byte-for-byte in the ledger.
        v2 = self._issue(desk, crack_id, cfg.SCAN_V2, cfg.ENTRY_FULL)
        self.assertEqual(v2.ticket.scan, cfg.SCAN_V2)
        reloaded = RequisitionLedger.load(self.pack)
        signed_v1 = reloaded.get(cfg.SCAN_V1, crack_id)
        self.assertEqual(signed_v1.panel_id, v1_panel)
        self.assertEqual(signed_v1.tile_xyxy, v1_tile)
        self.assertNotEqual(v2.ticket.panel_id, v1_panel)

    def test_replaying_signed_ticket_is_stable(self):
        desk = RequisitionDesk(self.pack, n_workers=2)
        crack_id = "s003-hc_a"
        first = self._issue(desk, crack_id, cfg.SCAN_V1, cfg.ENTRY_FULL)
        again = self._issue(desk, crack_id, cfg.SCAN_V1, cfg.ENTRY_ZOOM)
        self.assertIs(again.ticket, first.ticket)

    def test_fresh_same_scan_entries_share_sealed_range(self):
        # Two independent desks => neither can replay the other's ticket.
        full_desk = RequisitionDesk(self.pack, n_workers=4)
        zoom_pack = fresh_pack()
        zoom_desk = RequisitionDesk(zoom_pack, n_workers=4)
        for crack_id in ("s000-hc_a", "s004-hc_b"):
            full = self._issue(full_desk, crack_id, cfg.SCAN_V2, cfg.ENTRY_FULL)
            zoom = self._issue(zoom_desk, crack_id, cfg.SCAN_V2, cfg.ENTRY_ZOOM)
            self.assertEqual(full.ticket.crack_xyxy, zoom.ticket.crack_xyxy)
            self.assertEqual(full.ticket.tile_xyxy, zoom.ticket.tile_xyxy)
            self.assertEqual(full.ticket.panel_id, zoom.ticket.panel_id)

    def test_ledger_persists_across_desk_instances(self):
        desk = RequisitionDesk(self.pack, n_workers=2)
        ticket = self._issue(desk, "s005-hc_b", cfg.SCAN_V1, cfg.ENTRY_ZOOM).ticket
        desk.ledger.save(self.pack)
        reloaded = RequisitionLedger.load(self.pack)
        self.assertEqual(reloaded.get(cfg.SCAN_V1, "s005-hc_b"), ticket)


if __name__ == "__main__":
    unittest.main(verbosity=2)

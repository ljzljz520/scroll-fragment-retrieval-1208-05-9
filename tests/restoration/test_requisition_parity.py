"""Two-entry requisition parity and restricted-zone hard denial.

A crack requisitioned from the whole-artifact overview and from the magnified
local piece must resolve to the same physical panel, the same sealed crack
range and the same original-resolution tile. Restricted zones are denied on
both entries regardless of how the region was selected.
"""

import unittest

import _bootstrap  # noqa: F401
import numpy as np

from scroll_search.restoration import config as cfg
from scroll_search.restoration.requisition import RequisitionDesk, RequisitionLedger
from scroll_search.restoration.store import (
    ArtifactImageStore,
    RequisitionDenied,
    RestrictedZones,
)

from _fixtures import fresh_pack, load_queries, reset_ledger


class RequisitionParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = fresh_pack()
        cls.queries = load_queries(cls.pack)
        cls.desk = RequisitionDesk(cls.pack, n_workers=4)
        cls.images = ArtifactImageStore(cls.pack)

    @classmethod
    def tearDownClass(cls):
        cls.desk.close()

    def setUp(self):
        # Tickets are keyed by (scan, crack); keep every method independent.
        reset_ledger(self.pack)
        self.desk.ledger = RequisitionLedger()

    def _issue(self, crack_id, scan, entry):
        row = self.queries[(crack_id, scan)]
        return self.desk.requisition(
            crack_id=crack_id,
            scroll_id=row["scroll_id"],
            scan=scan,
            entry=entry,
            query=row["features"],
            drawn_local_xyxy=row["local_xyxy"],
        )

    def test_both_entries_locate_same_panel_and_sealed_range(self):
        for crack_id in ("s000-hc_a", "s003-hc_b", "s007-hc_a"):
            with self.subTest(crack=crack_id):
                full = self._issue(crack_id, cfg.SCAN_V2, cfg.ENTRY_FULL)
                # A clean second desk (no ledger) exercises the zoom path
                # independently instead of replaying the signed ticket.
                zoom_desk = RequisitionDesk(self.pack, n_workers=4)
                zoom = zoom_desk.requisition(
                    crack_id=crack_id,
                    scroll_id=self.queries[(crack_id, cfg.SCAN_V2)]["scroll_id"],
                    scan=cfg.SCAN_V2,
                    entry=cfg.ENTRY_ZOOM,
                    query=self.queries[(crack_id, cfg.SCAN_V2)]["features"],
                    drawn_local_xyxy=self.queries[(crack_id, cfg.SCAN_V2)]["local_xyxy"],
                )
                self.assertEqual(full.ticket.panel_id, zoom.ticket.panel_id)
                self.assertEqual(full.ticket.crack_xyxy, zoom.ticket.crack_xyxy)
                self.assertEqual(full.ticket.tile_xyxy, zoom.ticket.tile_xyxy)

    def test_delivered_tile_is_original_resolution_and_pixel_exact(self):
        result = self._issue("s001-hc_a", cfg.SCAN_V1, cfg.ENTRY_FULL)
        tile = result.tile
        self.assertEqual(tile.shape, (cfg.CROP_TILE, cfg.CROP_TILE))
        ground = self.images.cut(
            result.ticket.scroll_id, result.ticket.scan, result.ticket.tile_xyxy
        )
        np.testing.assert_array_equal(tile, ground)
        # The tile fully encloses the crack head and tail.
        cx0, cy0, cx1, cy1 = result.ticket.crack_xyxy
        tx0, ty0, tx1, ty1 = result.ticket.tile_xyxy
        self.assertLessEqual(tx0, cx0)
        self.assertLessEqual(ty0, cy0)
        self.assertGreaterEqual(tx1, cx1)
        self.assertGreaterEqual(ty1, cy1)

    def test_coordinates_land_inside_winning_candidate(self):
        result = self._issue("s002-hc_b", cfg.SCAN_V2, cfg.ENTRY_ZOOM)
        winner = next(
            c for c in result.candidates if c.panel_id == result.ticket.panel_id
        )
        x0, y0, x1, y1 = result.ticket.tile_xyxy
        cx0, cy0, cx1, cy1 = winner.claim_xyxy
        self.assertGreaterEqual(x0 - cx0, 0)
        self.assertGreaterEqual(y0 - cy0, 0)
        self.assertGreaterEqual(cx1 - x1, 0)
        self.assertGreaterEqual(cy1 - y1, 0)

    def test_boundary_error_under_one_pixel_both_entries(self):
        for entry in (cfg.ENTRY_FULL, cfg.ENTRY_ZOOM):
            result = self._issue("s004-hc_a", cfg.SCAN_V1, entry)
            row = self.queries[(result.ticket.crack_id, cfg.SCAN_V1)]
            frame = self.desk.store.frames[result.ticket.panel_id]
            # Re-map the drawn local box through the frame; the issued crack
            # range must agree within BOUNDARY_PX on every edge.
            ox, oy = frame.xyxy[0], frame.xyxy[1]
            lx0, ly0, lx1, ly1 = row["local_xyxy"]
            expected = (lx0 + ox, ly0 + oy, lx1 + ox, ly1 + oy)
            for got, want in zip(result.ticket.crack_xyxy, expected):
                self.assertLessEqual(abs(got - want), cfg.BOUNDARY_PX)

    def test_restricted_crack_denied_from_every_entry(self):
        crack_id = "s005-restricted"
        for entry in (cfg.ENTRY_FULL, cfg.ENTRY_ZOOM):
            with self.subTest(entry=entry):
                with self.assertRaises(RequisitionDenied):
                    self._issue(crack_id, cfg.SCAN_V1, entry)
                with self.assertRaises(RequisitionDenied):
                    self._issue(crack_id, cfg.SCAN_V2, entry)
        # No restricted ticket may ever reach the ledger.
        self.assertFalse(
            any(t.crack_id == crack_id for t in self.desk.ledger.all())
        )

    def test_restriction_is_geometric_not_just_catalog_based(self):
        # Even a high-confidence crack is denied when its mapped box touches
        # a restricted zone overlaid on top of it.
        crack_id = "s006-hc_a"
        row = self.queries[(crack_id, cfg.SCAN_V2)]
        home_frame = self.desk.store.frames[row["home_panel"]]
        lx0, ly0, lx1, ly1 = row["local_xyxy"]
        ox, oy = home_frame.xyxy[0], home_frame.xyxy[1]
        canvas_box = (lx0 + ox, ly0 + oy, lx1 + ox, ly1 + oy)
        overlay = RestrictedZones({row["scroll_id"]: [canvas_box]})
        desk = RequisitionDesk(self.pack, n_workers=4, restricted=overlay)
        desk.ledger = RequisitionLedger()
        with self.assertRaises(RequisitionDenied):
            desk.requisition(
                crack_id=crack_id,
                scroll_id=row["scroll_id"],
                scan=cfg.SCAN_V2,
                entry=cfg.ENTRY_FULL,
                query=row["features"],
                drawn_local_xyxy=row["local_xyxy"],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)

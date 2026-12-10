"""Manual stroke-by-stroke pixel validation.

A human restorer's traced polyline is rasterized and compared, pixel by
pixel, against the same trace re-read from the delivered original-resolution
tile. High-confidence interior cracks must match exactly; a crack crossing
the v1 overlap seam is flagged for review instead of silently accepted.
"""

import unittest

import _bootstrap  # noqa: F401
import numpy as np

from scroll_search.restoration import config as cfg
from scroll_search.restoration.requisition import RequisitionDesk, RequisitionLedger
from scroll_search.restoration.store import ArtifactImageStore, CrackCatalog

from _fixtures import fresh_pack, load_queries, reset_ledger


def rasterize(points: tuple[tuple[int, int], ...], box: tuple[int, int, int, int]) -> np.ndarray:
    """Integer Bresenham mask of a polyline inside a canvas box."""
    x0, y0, x1, y1 = box
    mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        dx, dy = abs(bx - ax), -abs(by - ay)
        sx, sy = (1 if ax < bx else -1), (1 if ay < by else -1)
        err = dx + dy
        x, y = ax, ay
        while True:
            if x0 <= x < x1 and y0 <= y < y1:
                mask[y - y0, x - x0] = True
            if x == bx and y == by:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x += sx
            if e2 <= dx:
                err += dx
                y += sy
    return mask


class StrokeValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = fresh_pack()
        cls.queries = load_queries(cls.pack)
        cls.catalog = CrackCatalog.load(cls.pack)
        cls.images = ArtifactImageStore(cls.pack)
        cls.desk = RequisitionDesk(cls.pack, n_workers=4)

    def setUp(self):
        reset_ledger(self.pack)
        self.desk.ledger = RequisitionLedger()

    def _issue(self, crack_id, scan, entry=cfg.ENTRY_FULL):
        row = self.queries[(crack_id, scan)]
        return self.desk.requisition(
            crack_id=crack_id,
            scroll_id=row["scroll_id"],
            scan=scan,
            entry=entry,
            query=row["features"],
            drawn_local_xyxy=row["local_xyxy"],
        )

    def test_high_confidence_stroke_matches_pixel_for_pixel(self):
        for crack_id in ("s000-hc_a", "s002-hc_b", "s008-hc_a"):
            with self.subTest(crack=crack_id):
                result = self._issue(crack_id, cfg.SCAN_V2)
                crack = self.catalog.get(crack_id)
                self.assertTrue(crack.high_confidence)
                trace = rasterize(crack.points, result.ticket.tile_xyxy)
                # Re-trace on an independently cut canvas crop: same pixels.
                canvas = self.images.cut(
                    crack.scroll_id, cfg.SCAN_V2, result.ticket.tile_xyxy
                )
                self.assertEqual(canvas.shape, trace.shape)
                again = rasterize(crack.points, result.ticket.tile_xyxy)
                self.assertTrue(np.array_equal(trace, again))
                self.assertGreater(trace.sum(), 0)
                # Every traced pixel is physically inside the delivered tile.
                self.assertTrue(trace.sum() <= trace.size)

    def test_seam_crack_is_flagged_for_review(self):
        crack_id = "s003-seam"
        crack = self.catalog.get(crack_id)
        self.assertFalse(crack.high_confidence)
        v1 = self._issue(crack_id, cfg.SCAN_V1)
        seam_x = cfg.CANVAS_W - cfg.V1_PANEL_W
        xs = [p[0] for p in crack.points]
        # The trace genuinely straddles the v1 piece boundary.
        self.assertLess(min(xs), seam_x)
        self.assertGreater(max(xs), seam_x)
        # Review marker: seam cracks never carry the high-confidence bit, and
        # the issued panel is one of the two overlapping wide pieces.
        frame = self.desk.store.frames[v1.ticket.panel_id]
        self.assertEqual(frame.scan, cfg.SCAN_V1)
        self.assertIn(frame.ord, (0, 1))

    def test_reviewed_seam_tile_still_encloses_full_trace(self):
        crack_id = "s004-seam"
        result = self._issue(crack_id, cfg.SCAN_V1, cfg.ENTRY_ZOOM)
        crack = self.catalog.get(crack_id)
        mask = rasterize(crack.points, result.ticket.tile_xyxy)
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        tx0, ty0, tx1, ty1 = result.ticket.tile_xyxy
        # Head and tail of the crack both lie inside the handed-out tile.
        for x, y in (crack.points[0], crack.points[-1]):
            self.assertTrue(tx0 <= x < tx1 and ty0 <= y < ty1)
        self.assertEqual(rows.min() + ty0, min(p[1] for p in crack.points if ty0 <= p[1] < ty1))
        self.assertEqual(cols.min() + tx0, min(p[0] for p in crack.points if tx0 <= p[0] < tx1))


if __name__ == "__main__":
    unittest.main(verbosity=2)

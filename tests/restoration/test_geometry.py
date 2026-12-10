"""Frame geometry and the one-pixel coordinate-mapping red line.

The same physical crack drawn from the whole-artifact overview and from a
magnified local piece must map back to identical canvas coordinates; both
entries are built on integer frame offsets, so the boundary error is zero
and stays within the allowed one pixel.
"""

import unittest

import _bootstrap  # noqa: F401

from scroll_search.restoration import config as cfg
from scroll_search.restoration.geometry import (
    canvas_to_panel_local,
    clamp_box,
    panel_frames_for_scan,
    panel_local_to_canvas,
    panel_id,
    tight_tile_box,
    unpack_panel_id,
)


class GeometryTest(unittest.TestCase):
    def test_v1_frames_overlap_and_cover_canvas(self):
        frames = panel_frames_for_scan(3, cfg.SCAN_V1)
        self.assertEqual(len(frames), 2)
        left, right = frames
        self.assertEqual(left.xyxy, (0, 0, cfg.V1_PANEL_W, cfg.CANVAS_H))
        self.assertEqual(
            right.xyxy,
            (cfg.CANVAS_W - cfg.V1_PANEL_W, 0, cfg.CANVAS_W, cfg.CANVAS_H),
        )
        overlap = cfg.V1_PANEL_W * 2 - cfg.CANVAS_W
        self.assertEqual(overlap, cfg.V1_OVERLAP)

    def test_v2_frames_are_narrow_and_partition_canvas(self):
        frames = panel_frames_for_scan(3, cfg.SCAN_V2)
        self.assertEqual(len(frames), cfg.V2_PANELS)
        cursor = 0
        for frame in frames:
            self.assertEqual(frame.xyxy[0], cursor)
            self.assertEqual(frame.xyxy[2] - frame.xyxy[0], cfg.V2_PANEL_W)
            cursor = frame.xyxy[2]
        self.assertEqual(cursor, cfg.CANVAS_W)

    def test_panel_id_roundtrip(self):
        for scroll in (0, 7, 11):
            for scan, ords in ((cfg.SCAN_V1, range(2)), (cfg.SCAN_V2, range(8))):
                for ord in ords:
                    pid = panel_id(scroll, scan, ord)
                    self.assertEqual(unpack_panel_id(pid), (scroll, scan, ord))

    def test_local_canvas_roundtrip_is_exact(self):
        box = (12, 30, 90, 140)
        for scan in cfg.SCANS:
            for frame in panel_frames_for_scan(5, scan):
                canvas = panel_local_to_canvas(frame, box)
                back = canvas_to_panel_local(frame, canvas)
                self.assertEqual(back, box)
                # Integer translation: boundary error is exactly zero pixels.
                for a, b in zip(canvas, tuple(frame.xyxy[i % 2] + box[i] for i in range(4))):
                    self.assertEqual(abs(a - b), 0)

    def test_tight_tile_encloses_crack_and_keeps_canvas_size(self):
        crack = (1000, 2000, 1060, 2050)
        tile = tight_tile_box(crack)
        self.assertEqual((tile[2] - tile[0], tile[3] - tile[1]), (cfg.CROP_TILE, cfg.CROP_TILE))
        self.assertLessEqual(tile[0], crack[0])
        self.assertLessEqual(tile[1], crack[1])
        self.assertGreaterEqual(tile[2], crack[2])
        self.assertGreaterEqual(tile[3], crack[3])

    def test_tight_tile_near_edge_shifts_instead_of_growing(self):
        crack = (5, 5, 40, 40)
        tile = tight_tile_box(crack)
        self.assertEqual(tile, (0, 0, cfg.CROP_TILE, cfg.CROP_TILE))
        crack = (cfg.CANVAS_W - 30, cfg.CANVAS_H - 20, cfg.CANVAS_W - 5, cfg.CANVAS_H - 3)
        tile = tight_tile_box(crack)
        self.assertEqual(
            tile,
            (
                cfg.CANVAS_W - cfg.CROP_TILE,
                cfg.CANVAS_H - cfg.CROP_TILE,
                cfg.CANVAS_W,
                cfg.CANVAS_H,
            ),
        )

    def test_clamp_never_inverts_a_box(self):
        clamped = clamp_box((-50, -10, 20, 30), (0, 0, cfg.CANVAS_W, cfg.CANVAS_H))
        self.assertEqual(clamped, (0, 0, 20, 30))


if __name__ == "__main__":
    unittest.main(verbosity=2)

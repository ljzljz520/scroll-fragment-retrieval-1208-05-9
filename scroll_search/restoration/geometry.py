"""Frame geometry: scan-piece frames and coordinate mapping helpers.

All requisition outputs are expressed in the original-resolution artifact
canvas. A panel frame is the axis-aligned box (x0, y0, x1, y1) that its
pixel grid occupies on that canvas; mapping a point out of a panel is plain
integer addition, so entry-point results can be compared pixel-exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import config as cfg

# Boxes are (x0, y0, x1, y1) half-open integer rectangles.
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class PanelFrame:
    panel_id: int
    scroll_id: int
    scan: int
    ord: int
    xyxy: Box

    def contains(self, x: int, y: int) -> bool:
        x0, y0, x1, y1 = self.xyxy
        return x0 <= x < x1 and y0 <= y < y1


def panel_frames_for_scan(scroll_id: int, scan: int) -> list[PanelFrame]:
    """Deterministic frame layout of one artifact under one scan epoch."""
    frames: list[PanelFrame] = []
    if scan == cfg.SCAN_V1:
        # Two overlapping wide pieces; the overlap strip is V1_OVERLAP px.
        width = cfg.V1_PANEL_W
        x_offsets = (0, cfg.CANVAS_W - width)
        for ord, x0 in enumerate(x_offsets):
            frames.append(
                PanelFrame(
                    panel_id=panel_id(scroll_id, scan, ord),
                    scroll_id=scroll_id,
                    scan=scan,
                    ord=ord,
                    xyxy=(x0, 0, x0 + width, cfg.CANVAS_H),
                )
            )
        return frames
    if scan == cfg.SCAN_V2:
        width = cfg.CANVAS_W // cfg.V2_PANELS
        for ord in range(cfg.V2_PANELS):
            x0 = ord * width
            frames.append(
                PanelFrame(
                    panel_id=panel_id(scroll_id, scan, ord),
                    scroll_id=scroll_id,
                    scan=scan,
                    ord=ord,
                    xyxy=(x0, 0, x0 + width, cfg.CANVAS_H),
                )
            )
        return frames
    raise ValueError(f"unknown scan {scan}")


def panel_id(scroll_id: int, scan: int, ord: int) -> int:
    """Stable physical id for one scan piece, packed without a lookup table."""
    pieces = 2 if scan == cfg.SCAN_V1 else cfg.V2_PANELS
    stride = 2 + cfg.V2_PANELS
    return scroll_id * stride + (0 if scan == cfg.SCAN_V1 else 2) + ord


def unpack_panel_id(panel_id: int) -> tuple[int, int, int]:
    stride = 2 + cfg.V2_PANELS
    scroll_id, slot = divmod(panel_id, stride)
    if slot < 2:
        return scroll_id, cfg.SCAN_V1, slot
    return scroll_id, cfg.SCAN_V2, slot - 2


def intersects(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def intersection(a: Box, b: Box) -> Box | None:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x0 >= x1 or y0 >= y1:
        return None
    return (x0, y0, x1, y1)


def clamp_box(box: Box, bounds: Box) -> Box:
    x0, y0, x1, y1 = box
    bx0, by0, bx1, by1 = bounds
    return (
        max(bx0, min(x0, bx1)),
        max(by0, min(y0, by1)),
        max(bx0, min(x1, bx1)),
        max(by0, min(y1, by1)),
    )


def box_size(box: Box) -> tuple[int, int]:
    return box[2] - box[0], box[3] - box[1]


def tight_tile_box(crack_xyxy: Box) -> Box:
    """Smallest 128x128 canvas-aligned tile fully enclosing the crack.

    The crack's head and tail stay inside the tile; when the natural window
    would cross a canvas edge it is shifted inward rather than enlarged, so
    the delivered tile is always exactly CROP_TILE x CROP_TILE.
    """
    return tight_tile_within(crack_xyxy, (0, 0, cfg.CANVAS_W, cfg.CANVAS_H))


def tight_tile_within(crack_xyxy: Box, bounds: Box) -> Box:
    """128x128 tile enclosing the crack and fully inside ``bounds``.

    The window is centered on the crack box and then shifted inward when it
    would cross the bounds (a panel frame or the canvas edge). Raises when
    the crack itself does not fit the bounds or the tile size.
    """
    x0, y0, x1, y1 = crack_xyxy
    bx0, by0, bx1, by1 = bounds
    if not (bx0 <= x0 and by0 <= y0 and x1 <= bx1 and y1 <= by1):
        raise ValueError("crack box is not fully inside the tile bounds")
    span_x, span_y = x1 - x0, y1 - y0
    if span_x > cfg.CROP_TILE or span_y > cfg.CROP_TILE:
        raise ValueError("crack extent exceeds the requisition tile size")
    if (bx1 - bx0) < cfg.CROP_TILE or (by1 - by0) < cfg.CROP_TILE:
        raise ValueError("bounds are smaller than the requisition tile")
    tx0 = x0 - (cfg.CROP_TILE - span_x) // 2
    ty0 = y0 - (cfg.CROP_TILE - span_y) // 2
    tx0 = max(bx0, min(tx0, bx1 - cfg.CROP_TILE))
    ty0 = max(by0, min(ty0, by1 - cfg.CROP_TILE))
    return (tx0, ty0, tx0 + cfg.CROP_TILE, ty0 + cfg.CROP_TILE)


def panel_local_to_canvas(frame: PanelFrame, box: Box) -> Box:
    x0, y0, x1, y1 = box
    ox, oy = frame.xyxy[0], frame.xyxy[1]
    return (x0 + ox, y0 + oy, x1 + ox, y1 + oy)


def canvas_to_panel_local(frame: PanelFrame, box: Box) -> Box:
    x0, y0, x1, y1 = box
    ox, oy = frame.xyxy[0], frame.xyxy[1]
    return (x0 - ox, y0 - oy, x1 - ox, y1 - oy)

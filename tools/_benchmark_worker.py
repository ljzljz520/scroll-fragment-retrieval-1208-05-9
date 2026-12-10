#!/usr/bin/env python3
"""Isolated benchmark worker: one mode per clean process.

Prints a JSON line with the mode's wall time and its incremental peak RSS
against the process baseline taken before any artifact data is touched.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".pylibs"))

import numpy as np

from scroll_search.restoration import config as cfg
from scroll_search.restoration.requisition import RequisitionDesk
from scroll_search.restoration.store import ArtifactImageStore, CrackCatalog


def _rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_zone(pack: Path, n_scrolls: int, tiles_per: int) -> dict:
    baseline = _rss_mib()
    catalog = CrackCatalog.load(pack)
    data = np.load(pack / "crack_queries.npz", allow_pickle=True)
    # Materialize every array before the timed region: lazy npz access would
    # otherwise re-inflate zip entries (crc32 + copy) on every requisition.
    crack_ids = np.array([str(x) for x in data["crack_id"]])
    scans = data["scan"].astype(np.int32)
    features = np.ascontiguousarray(data["features"])
    local_xyxy = np.ascontiguousarray(data["local_xyxy"])
    index = {
        (crack_ids[i], int(scans[i])): i
        for i in range(features.shape[0])
    }
    data.close()
    desk = RequisitionDesk(pack, n_workers=4)
    images = ArtifactImageStore(pack)
    issued = 0
    bytes_out = 0
    checksum = 0
    t0 = time.perf_counter()
    for scroll_id in range(n_scrolls):
        cracks = [c for c in catalog.for_scroll(scroll_id) if c.high_confidence][:tiles_per]
        for crack in cracks:
            row_idx = index[(crack.crack_id, cfg.SCAN_V2)]
            result = desk.requisition(
                crack_id=crack.crack_id,
                scroll_id=scroll_id,
                scan=cfg.SCAN_V2,
                entry=cfg.ENTRY_FULL,
                query=np.ascontiguousarray(features[row_idx]),
                drawn_local_xyxy=tuple(int(v) for v in local_xyxy[row_idx]),
                use_shards=False,
            )
            tile = images.cut(scroll_id, cfg.SCAN_V2, result.ticket.tile_xyxy)
            checksum = (checksum + int(tile.sum())) & 0xFFFFFFFF
            bytes_out += tile.nbytes
            issued += 1
    elapsed = time.perf_counter() - t0
    desk.close()
    return {
        "mode": "zone",
        "elapsed_s": elapsed,
        "baseline_rss_mib": baseline,
        "peak_rss_mib": _rss_mib(),
        "incremental_peak_rss_mib": _rss_mib() - baseline,
        "tiles": issued,
        "bytes_delivered": bytes_out,
        "checksum": checksum,
    }


def run_whole(pack: Path, n_scrolls: int, tiles_per: int) -> dict:
    """Direct whole-image delivery.

    Every 4096x4096 canvas is materialized into the heap and retained as the
    delivered artifact image; the two tiles are then sliced out of it. This
    is the baseline the zone desk must beat on both time and memory.
    """
    baseline = _rss_mib()
    images = ArtifactImageStore(pack)
    catalog = CrackCatalog.load(pack)
    delivered = 0
    bytes_out = 0
    canvas_bytes = 0
    delivered_canvases: list[np.ndarray] = []
    t0 = time.perf_counter()
    checksum = 0
    for scroll_id in range(n_scrolls):
        canvas = images.cut(
            scroll_id, cfg.SCAN_V2, (0, 0, cfg.CANVAS_W, cfg.CANVAS_H)
        )
        # Delivering the whole image means every page is actually read and
        # handed over; the checksum forces the real IO and RSS commitment.
        checksum = (checksum + int(canvas.sum())) & 0xFFFFFFFF
        delivered_canvases.append(canvas)
        canvas_bytes += canvas.nbytes
        cracks = [c for c in catalog.for_scroll(scroll_id) if c.high_confidence][:tiles_per]
        for crack in cracks:
            x0, y0, _, _ = crack.xyxy
            tile = canvas[y0 : y0 + cfg.CROP_TILE, x0 : x0 + cfg.CROP_TILE]
            bytes_out += tile.nbytes
            delivered += 1
    elapsed = time.perf_counter() - t0
    return {
        "mode": "whole",
        "elapsed_s": elapsed,
        "baseline_rss_mib": baseline,
        "peak_rss_mib": _rss_mib(),
        "incremental_peak_rss_mib": _rss_mib() - baseline,
        "tiles": delivered,
        "bytes_delivered": bytes_out,
        "canvas_bytes": canvas_bytes,
        "resident_canvases": len(delivered_canvases),
        "checksum": checksum,
    }


def main() -> None:
    mode, pack, n_scrolls, tiles_per = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    if mode == "zone":
        report = run_zone(pack, n_scrolls, tiles_per)
    elif mode == "whole":
        report = run_whole(pack, n_scrolls, tiles_per)
    else:
        raise SystemExit(f"unknown mode {mode}")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

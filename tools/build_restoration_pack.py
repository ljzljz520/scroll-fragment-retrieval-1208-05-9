#!/usr/bin/env python3
"""Build the frozen restoration requisition pack.

For every artifact the builder writes two full-canvas scans (v1 observed as
two overlapping wide pieces, v2 as eight narrow pieces), a crack catalog
with one seam-crossing and one restricted crack per artifact, and a panel
feature store reusing the long-scroll frozen projection. Everything is
deterministic; images stay flat uint8 files so tests and the benchmark can
mmap them without image libraries.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".pylibs"))

import numpy as np

from scroll_search.config import (  # noqa: E402
    D_PROJ,
    D_RAW,
    MODEL_FILENAME as SCROLL_MODEL,
    PACK_ROOT as SCROLL_PACK,
)
from scroll_search.ivf import train_centroids  # noqa: E402
from scroll_search.model import FrozenModel  # noqa: E402
from scroll_search.restoration import config as cfg  # noqa: E402
from scroll_search.restoration.geometry import (  # noqa: E402
    canvas_to_panel_local,
    panel_frames_for_scan,
)
from scroll_search.restoration.store import Crack, CrackCatalog, RestrictedZones  # noqa: E402

SEED = 20261210
# Crack roles inside every artifact's fixed four-crack catalog.
ROLE_HIGH_CONF_A = "hc_a"
ROLE_HIGH_CONF_B = "hc_b"
ROLE_SEAM = "seam"
ROLE_RESTRICTED = "restricted"


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    return (mat / norms).astype(np.float32)


def _crack_seed(scroll_id: int, role: str) -> int:
    return SEED + scroll_id * 97 + sum(map(ord, role))


def _polyline(rng: np.random.Generator, cx: int, cy: int, span: int) -> tuple[tuple[int, int], ...]:
    n = 5
    pts = [(cx, cy)]
    for i in range(1, n):
        pts.append(
            (
                int(np.clip(cx + rng.integers(-span, span + 1), 0, cfg.CANVAS_W - 1)),
                int(np.clip(cy + i * (span // 2) + rng.integers(-3, 4), 0, cfg.CANVAS_H - 1)),
            )
        )
    return tuple(pts)


def _seam_polyline(seam_x: int, cy: int) -> tuple[tuple[int, int], ...]:
    """Deterministic crack whose head and tail sit on opposite sides of the
    v1 overlap seam, with a point exactly on the seam for pixel checks."""
    return (
        (seam_x - 26, cy),
        (seam_x - 10, cy + 14),
        (seam_x, cy + 26),
        (seam_x + 12, cy + 40),
        (seam_x + 28, cy + 52),
    )


def build_cracks(n_scrolls: int) -> tuple[CrackCatalog, dict[int, dict[str, tuple]]]:
    """Fixed catalog: two interior high-confidence cracks, one v1 seam
    crack that needs review, and one crack wholly inside a restricted zone."""
    cracks: list[Crack] = []
    zones: dict[int, list[tuple[int, int, int, int]]] = {}
    # Ground-truth home panel per (scroll, scan, crack) for test assertions.
    homes: dict[int, dict[str, tuple]] = {}
    for scroll_id in range(n_scrolls):
        rng = np.random.default_rng(_crack_seed(scroll_id, "layout"))
        seam_x = cfg.CANVAS_W - cfg.V1_PANEL_W  # v1 left/right piece boundary

        def tile_safe_center(panel_ord: int) -> int:
            # Keep the crack center far enough from a v2 panel edge that the
            # full 128x128 enclosing tile stays inside one narrow piece.
            margin = cfg.CROP_TILE
            lo = panel_ord * cfg.V2_PANEL_W + margin
            hi = (panel_ord + 1) * cfg.V2_PANEL_W - margin
            return int(rng.integers(lo, hi))

        # High-confidence cracks live deep inside panels 1 and 5.
        hc_a_x = tile_safe_center(1)
        hc_b_x = tile_safe_center(5)
        roles = [
            (ROLE_HIGH_CONF_A, hc_a_x, 700, True, 24),
            (ROLE_HIGH_CONF_B, hc_b_x, 2200, True, 24),
            # Spans the v1 overlap seam; reviewers must re-check the join.
            (ROLE_SEAM, seam_x - 24, 1400, False, 30),
            (ROLE_RESTRICTED, 3400, 3300, False, 36),
        ]
        scroll_homes: dict[str, tuple] = {}
        for role, cx, cy, high_conf, span in roles:
            if role == ROLE_SEAM:
                pts = _seam_polyline(seam_x, cy)
            else:
                pts = _polyline(
                    np.random.default_rng(_crack_seed(scroll_id, role)), cx, cy, span
                )
            crack = Crack(
                crack_id=f"s{scroll_id:03d}-{role}",
                scroll_id=scroll_id,
                points=pts,
                high_confidence=high_conf,
            )
            cracks.append(crack)
            # The panel holding the crack center is the matching home.
            for scan in cfg.SCANS:
                frames = panel_frames_for_scan(scroll_id, scan)
                home = next(f for f in frames if f.contains(cx, cy))
                local = canvas_to_panel_local(home, crack.xyxy)
                scroll_homes[f"{role}:{scan}"] = (home.panel_id, local)
        homes[scroll_id] = scroll_homes
        # Restricted zone fully enclosing the restricted crack and its tile.
        rx, ry = 3320, 3220
        zones[scroll_id] = [(rx, ry, rx + 320, ry + 320)]
    return CrackCatalog(cracks), RestrictedZones(zones), homes


def _write_scan_image(path: Path, scroll_id: int, scan: int, rng: np.random.Generator) -> None:
    # Deterministic texture; cheap to generate and small on disk (u8).
    base = (scroll_id * 53 + scan * 19) % 256
    canvas = np.empty((cfg.CANVAS_H, cfg.CANVAS_W), dtype=np.uint8)
    # Row/column ramps keep the content distinct without a giant RNG draw.
    col = (np.arange(cfg.CANVAS_W, dtype=np.uint16) * 3 + base) % 256
    row = (np.arange(cfg.CANVAS_H, dtype=np.uint16) * 5) % 256
    canvas[:] = (col[None, :] + row[:, None]) % 256
    noise = rng.integers(0, 9, size=(cfg.CANVAS_H, cfg.CANVAS_W), dtype=np.uint8)
    canvas = (canvas.astype(np.uint16) + noise).astype(np.uint8)
    canvas.tofile(path)


def _panel_anchors(rng: np.random.Generator, n_panels: int) -> np.ndarray:
    return _normalize(rng.standard_normal((n_panels, D_RAW)).astype(np.float32))


def build(pack_root: Path = cfg.PACK_ROOT, n_scrolls: int = cfg.N_SCROLLS_DEFAULT) -> dict:
    pack_root.mkdir(parents=True, exist_ok=True)
    (pack_root / cfg.IMAGES_DIRNAME).mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Reuse the frozen long-scroll projection; copy it into this pack so
    #    the requisition desk is self-contained.
    frozen = np.load(SCROLL_PACK / SCROLL_MODEL)
    projection = frozen["projection"].astype(np.float32)
    model = FrozenModel(projection, str(frozen["version"]))
    np.savez(pack_root / cfg.MODEL_FILENAME, projection=projection, version=str(frozen["version"]))
    pinv = projection.T
    null_basis = np.eye(D_RAW, dtype=np.float32) - projection @ projection.T

    # 2. Catalog, restricted zones, scan images.
    catalog, restricted, homes = build_cracks(n_scrolls)
    catalog.save(pack_root)
    restricted.save(pack_root)
    for scroll_id in range(n_scrolls):
        for scan in cfg.SCANS:
            _write_scan_image(
                pack_root / cfg.IMAGES_DIRNAME / f"artifact_{scroll_id:04d}_scan{scan}.u8",
                scroll_id,
                scan,
                np.random.default_rng(SEED + scroll_id * 7 + scan),
            )

    # 3. Panel feature corpus. Each panel gets its own anchor so the same
    #    artifact's pieces are separable; crack queries sample the home
    #    panel's descriptors with measurement noise.
    panels_per_scroll = 2 + cfg.V2_PANELS
    n_panels = n_scrolls * panels_per_scroll
    raw_anchors = _normalize(rng.standard_normal((n_panels, D_RAW)).astype(np.float32))
    proj_anchors = _normalize(raw_anchors @ projection)

    frames_payload: list[dict] = []
    feature_blocks: list[np.ndarray] = []
    row_panel: list[np.ndarray] = []
    cursor = 0
    for scroll_id in range(n_scrolls):
        for scan in cfg.SCANS:
            for frame in panel_frames_for_scan(scroll_id, scan):
                anchor = proj_anchors[frame.panel_id]
                desired = anchor + 0.10 * rng.standard_normal(
                    (cfg.N_PANEL_FEATURES, D_PROJ)
                ).astype(np.float32)
                raw = desired @ pinv
                raw += (
                    rng.standard_normal((cfg.N_PANEL_FEATURES, D_RAW)).astype(np.float32)
                    @ null_basis
                ) * 0.3
                enc = model.encode(raw)
                feature_blocks.append(enc)
                row_panel.append(np.full(cfg.N_PANEL_FEATURES, frame.panel_id, dtype=np.int32))
                frames_payload.append(
                    {
                        "panel_id": frame.panel_id,
                        "scroll_id": frame.scroll_id,
                        "scan": frame.scan,
                        "ord": frame.ord,
                        "xyxy": list(frame.xyxy),
                        "row_start": cursor,
                        "row_count": cfg.N_PANEL_FEATURES,
                    }
                )
                cursor += cfg.N_PANEL_FEATURES

    features = np.ascontiguousarray(np.concatenate(feature_blocks), dtype=np.float32)
    row_map = np.concatenate(row_panel).astype(np.int32)
    centroids = train_centroids(features, n_lists=min(512, n_panels * 4), seed=SEED)
    features.tofile(pack_root / cfg.FEATURES_FILENAME)
    row_map.tofile(pack_root / cfg.RAWMAP_FILENAME)
    centroids.astype(np.float32).tofile(pack_root / cfg.CENTROIDS_FILENAME)
    (pack_root / cfg.PANEL_FRAMES_FILENAME).write_text(
        json.dumps({"panels": frames_payload}, separators=(",", ":"))
    )

    # 4. Query pack: one encoded query per (crack, scan). The query carries
    #    the home panel's descriptors plus noise; the local crack box rides
    #    alongside for candidate construction.
    queries: list[dict] = []
    for crack in catalog.cracks:
        for scan in cfg.SCANS:
            home_panel, local_box = homes[crack.scroll_id][f"{_role_of(crack)}:{scan}"]
            start = next(
                item["row_start"] for item in frames_payload if item["panel_id"] == home_panel
            )
            pick_rows = start + rng.integers(0, cfg.N_PANEL_FEATURES, cfg.N_CRACK_FEATURES)
            q = features[pick_rows] + 0.03 * rng.standard_normal(
                (cfg.N_CRACK_FEATURES, D_PROJ)
            ).astype(np.float32)
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            queries.append(
                {
                    "crack_id": crack.crack_id,
                    "scroll_id": crack.scroll_id,
                    "scan": scan,
                    "home_panel": int(home_panel),
                    "local_xyxy": list(int(v) for v in local_box),
                    "features": np.ascontiguousarray(q, dtype=np.float32),
                }
            )
    np.savez(
        pack_root / "crack_queries.npz",
        crack_id=np.array([q["crack_id"] for q in queries]),
        scroll_id=np.array([q["scroll_id"] for q in queries], dtype=np.int32),
        scan=np.array([q["scan"] for q in queries], dtype=np.int32),
        home_panel=np.array([q["home_panel"] for q in queries], dtype=np.int32),
        local_xyxy=np.array([q["local_xyxy"] for q in queries], dtype=np.int32),
        features=np.stack([q["features"] for q in queries]).astype(np.float32),
    )
    meta = {
        "seed": SEED,
        "n_scrolls": n_scrolls,
        "canvas": [cfg.CANVAS_W, cfg.CANVAS_H],
        "n_panel_features": cfg.N_PANEL_FEATURES,
        "n_panels": n_panels,
        "model_version": str(frozen["version"]),
        "cracks_per_scroll": cfg.CRACKS_PER_SCROLL,
    }
    (pack_root / "pack_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"restoration pack built at {pack_root}: {n_scrolls} artifacts, "
        f"{n_panels} panels, {len(catalog.cracks)} cracks"
    )
    return meta


def _role_of(crack: Crack) -> str:
    return crack.crack_id.split("-", 1)[1]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else cfg.N_SCROLLS_DEFAULT
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else cfg.PACK_ROOT
    build(out, n_scrolls=n)

"""Tile-block matching kernel for restoration requisitions.

Each scan piece (panel) is inferred independently against the frozen panel
feature store, then the per-panel candidate regions are merged back on the
requisition desk. The kernel mirrors the long-scroll IVF design: probe
decisions are global and deterministic, and splitting the panels across
worker shards only masks the reachable panel set, so a sharded run merges
back with a bounded score gap instead of a different ranking.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as cfg
from .geometry import PanelFrame
from .store import CandidateRegion, PanelFeatureStore


def _panel_score(
    store: PanelFeatureStore, panel_id: int, query: np.ndarray
) -> float:
    """Mean over query descriptors of the max cosine similarity in a panel."""
    rows = store.panel_rows(panel_id)
    sims = store.features[rows] @ query.T
    return float(sims.max(axis=0).mean())


def score_panels_vectorized(
    store: PanelFeatureStore, panel_ids: np.ndarray, query: np.ndarray
) -> dict[int, float]:
    """Score many fixed-size panels with one gather and one GEMM.

    Every panel owns a contiguous ``N_PANEL_FEATURES`` row block, so the
    gathered blocks stack into a regular tensor; one matrix product plus a
    reshape replaces a Python loop of per-panel products.
    """
    panel_ids = np.asarray(panel_ids, dtype=np.int64)
    if panel_ids.size == 0:
        return {}
    starts = np.array(
        [store.records[int(pid)].row_start for pid in panel_ids], dtype=np.int64
    )
    n_feat = cfg.N_PANEL_FEATURES
    offsets = np.arange(n_feat, dtype=np.int64)
    rows = (starts[:, None] + offsets[None, :]).reshape(-1)
    sims = store.features[rows] @ query.T
    n_desc = query.shape[0]
    blocks = sims.reshape(panel_ids.size, n_feat, n_desc)
    scores = blocks.max(axis=1).mean(axis=1)
    return {int(pid): float(s) for pid, s in zip(panel_ids, scores)}


def probe_panels(
    store: PanelFeatureStore, query: np.ndarray, n_probe: int = cfg.PROBE_LISTS
) -> np.ndarray:
    """Panels whose features occupy one of the query's nearest clusters."""
    flat = np.ascontiguousarray(query.reshape(-1, store.d_proj))
    list_sets = [
        np.argpartition(desc @ store.centroids.T, -n_probe)[-n_probe:] for desc in flat
    ]
    wanted = set(np.concatenate(list_sets).tolist())
    panel_ids = np.fromiter(
        (
            pid
            for pid, clusters in store.panel_clusters.items()
            if clusters & wanted
        ),
        dtype=np.int64,
    )
    return panel_ids


@dataclass
class PanelMatch:
    panel_id: int
    scroll_id: int
    scan: int
    frame: PanelFrame
    score: float


def match_panels(
    store: PanelFeatureStore,
    query: np.ndarray,
    allowed_panels: np.ndarray | None = None,
) -> list[PanelMatch]:
    """Score every probed panel independently; ties break by panel id."""
    query = np.ascontiguousarray(query, dtype=np.float32)
    reached = probe_panels(store, query)
    if allowed_panels is not None:
        scope = np.asarray(allowed_panels, dtype=np.int64)
        reached = np.intersect1d(reached, scope)
    return _score_reached(store, query, reached)


def match_scoped_panels(
    store: PanelFeatureStore,
    query: np.ndarray,
    scope_panels: np.ndarray,
    skip_probe: bool = False,
) -> list[PanelMatch]:
    """Score a known panel set directly.

    The requisition desk already knows which artifact and scan a ticket
    belongs to, so its hot path only ever compares that artifact's handful
    of pieces. With ``skip_probe`` every scoped panel is scored directly,
    avoiding the per-query GEMM against the whole centroid table; the IVF
    probe intersection remains available for the parity-checking path.
    """
    query = np.ascontiguousarray(query, dtype=np.float32)
    scope = np.asarray(scope_panels, dtype=np.int64)
    if skip_probe:
        score_map = score_panels_vectorized(store, scope, query)
        return [
            PanelMatch(
                panel_id=pid,
                scroll_id=store.frames[pid].scroll_id,
                scan=store.frames[pid].scan,
                frame=store.frames[pid],
                score=score,
            )
            for pid, score in sorted(score_map.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
    reached = np.intersect1d(probe_panels(store, query), scope)
    return _score_reached(store, query, reached)


def _score_reached(
    store: PanelFeatureStore, query: np.ndarray, reached: np.ndarray
) -> list[PanelMatch]:
    matches = [
        PanelMatch(
            panel_id=int(pid),
            scroll_id=store.frames[int(pid)].scroll_id,
            scan=store.frames[int(pid)].scan,
            frame=store.frames[int(pid)],
            score=_panel_score(store, int(pid), query),
        )
        for pid in reached
    ]
    matches.sort(key=lambda m: (-m.score, m.panel_id))
    return matches


def score_shards_inprocess(
    store: PanelFeatureStore,
    query: np.ndarray,
    n_workers: int,
    scope_panels: np.ndarray | None = None,
) -> list[dict[int, float]]:
    """Score every logical shard in turn inside one process.

    Each shard touches only its own panels, so the per-query working set is
    a fraction of the corpus; the four shard maps are later merged exactly
    like the replies of four worker processes. When ``scope_panels`` is
    given (the requisition hot path) the scoped panels are scored directly
    and the global IVF probe GEMM is skipped entirely.
    """
    query = np.ascontiguousarray(query, dtype=np.float32)
    parts: list[dict[int, float]] = []
    scope = None if scope_panels is None else np.asarray(scope_panels, dtype=np.int64)
    for wid in range(n_workers):
        shard = shard_panel_ids(store, wid, n_workers)
        if scope is not None:
            shard = np.intersect1d(shard, scope)
            parts.append(score_panels_vectorized(store, shard, query))
        else:
            matches = match_panels(store, query, allowed_panels=shard)
            parts.append({m.panel_id: m.score for m in matches})
    return parts


def shard_panel_ids(
    store: PanelFeatureStore, worker_id: int, n_workers: int
) -> np.ndarray:
    """Panel-id parity/modulo shards covering every piece exactly once."""
    all_ids = np.array(sorted(store.records), dtype=np.int64)
    return all_ids[all_ids % n_workers == worker_id]


def merge_shard_scores(
    per_shard: list[dict[int, float]],
) -> dict[int, float]:
    """Recombine shard score maps with an element-wise maximum."""
    merged: dict[int, float] = {}
    for part in per_shard:
        for pid, score in part.items():
            if score > merged.get(pid, -np.inf):
                merged[pid] = score
    return merged


def score_gap(
    whole: dict[int, float], merged: dict[int, float]
) -> float:
    """Worst absolute score difference between two score maps."""
    if set(whole) != set(merged):
        return float("inf")
    if not whole:
        return 0.0
    return max(abs(whole[pid] - merged[pid]) for pid in whole)


def build_candidates(
    matches: list[PanelMatch],
    local_xyxy: tuple[int, int, int, int],
    canvas_crack_xyxy: tuple[int, int, int, int] | None = None,
) -> list[CandidateRegion]:
    """Map a crack box drawn inside one panel back to canvas coordinates.

    ``local_xyxy`` is the box in the drawing panel's pixel grid; when the
    same drawing is matched against a different panel frame, its translated
    box is only geometric, not the crack's true location. When the catalog's
    canvas box is supplied it rides every candidate as ``crack_xyxy``, so the
    restricted-zone gate judges the physical crack, not the panel mapping.
    """
    from .geometry import panel_local_to_canvas

    candidates: list[CandidateRegion] = []
    for m in matches:
        mapped = panel_local_to_canvas(m.frame, local_xyxy)
        crack_box = canvas_crack_xyxy if canvas_crack_xyxy is not None else mapped
        candidates.append(
            CandidateRegion(
                panel_id=m.panel_id,
                scroll_id=m.scroll_id,
                scan=m.scan,
                crack_xyxy=crack_box,
                claim_xyxy=m.frame.xyxy,
                score=m.score,
            )
        )
    return candidates

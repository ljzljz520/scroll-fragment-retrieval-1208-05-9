"""Object-level board construction.

Scores live on individual crops; the board merges them back to physical
scrolls. One scroll occupies exactly one row even when it is made of eight
pieces, and opening the row resolves to the highest-scoring piece.
"""

from __future__ import annotations

import numpy as np

from .config import N_CROPS, N_SCROLLS, TOP_K
from .ivf import IVFIndex, crop_max_scores
from .manifest import Manifest
from .store import Board, BoardRow, QueryBatch


def merge_crops_to_scrolls(
    crop_scores: np.ndarray, manifest: Manifest
) -> tuple[np.ndarray, np.ndarray]:
    """Return (scroll_score, winner_crop_id) under the given attribution.

    Scroll score is the maximum over its crops. Ties break deterministically
    by the winner's crop id, so distributed and reference runs agree even
    when two pieces score identically.
    """
    scroll_score = np.full(N_SCROLLS, -np.inf, dtype=np.float32)
    winner = np.full(N_SCROLLS, -1, dtype=np.int64)
    for scroll_id in range(N_SCROLLS):
        crop_ids = np.asarray(manifest.crops_of(scroll_id), dtype=np.int64)
        local = crop_scores[crop_ids]
        finite = np.isfinite(local)
        if not np.any(finite):
            continue
        order = np.lexsort((crop_ids, -local))
        best = order[0]
        scroll_score[scroll_id] = local[best]
        winner[scroll_id] = crop_ids[best]
    return scroll_score, winner


def build_board(query_id: int, crop_scores: np.ndarray, manifest: Manifest) -> Board:
    scroll_score, winner = merge_crops_to_scrolls(crop_scores, manifest)
    finite = np.isfinite(scroll_score)
    # Higher score first; ties break by scroll id for a frozen ordering.
    # Non-finite scrolls (no surviving crop) sort last via a finite sentinel;
    # negating -inf directly would yield +inf and put them first.
    sortable = np.where(finite, scroll_score, np.finfo(np.float32).min)
    order = np.lexsort((np.arange(N_SCROLLS), -sortable))
    top = order[:TOP_K]
    if not finite[top].all():
        raise RuntimeError("fewer than TOP_K scrolls have a finite score")
    rows: list[BoardRow] = []
    for scroll_id in top:
        crop_id = int(winner[scroll_id])
        rec = manifest.by_crop[crop_id]
        rows.append(
            BoardRow(
                scroll_id=int(scroll_id),
                score=float(scroll_score[scroll_id]),
                winner_crop_id=crop_id,
                winner_ord=rec.ord,
                xyxy=tuple(int(v) for v in rec.xyxy),
                tile=rec.tile,
            )
        )
    return Board(query_id=int(query_id), epoch=manifest.epoch, rows=tuple(rows))


class ReferenceEngine:
    """Single-process, single-index inference used as the frozen baseline."""

    def __init__(self, index: IVFIndex, manifest: Manifest):
        self.index = index
        self.manifest = manifest

    def score_query(self, query_features: np.ndarray) -> np.ndarray:
        return crop_max_scores(self.index, query_features, allowed_crops=None)

    def run_batch(self, batch: QueryBatch) -> list[Board]:
        boards: list[Board] = []
        for i, qid in enumerate(batch.query_ids):
            crop_scores = self.score_query(np.ascontiguousarray(batch.features[i]))
            boards.append(build_board(int(qid), crop_scores, self.manifest))
        return boards

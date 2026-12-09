"""Memory-mapped feature stores and board data structures."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import (
    CORPUS_FILENAME,
    CROP_QUERY_FILENAME,
    D_PROJ,
    FULL_QUERY_FILENAME,
    N_CORPUS_FEATURES,
    N_CROPS,
    N_LOCAL,
    PACK_ROOT,
    REFERENCE_FILENAME,
    ROWMAP_FILENAME,
    TOP_K,
)


class CorpusStore:
    """Read-only mmap over the 1.2M projected local features.

    The physical layout is sorted by IVF cluster (and by crop inside each
    cluster); ``row_crop`` maps a stored row back to its physical crop id.
    Nothing is copied into the heap.
    """

    def __init__(self, pack_root: Path | str = PACK_ROOT):
        root = Path(pack_root)
        path = root / CORPUS_FILENAME
        self._mm = np.memmap(path, dtype=np.float32, mode="r")
        if self._mm.size != N_CORPUS_FEATURES * D_PROJ:
            raise ValueError("corpus file does not match frozen dimensions")
        self.features = self._mm.reshape(N_CORPUS_FEATURES, D_PROJ)
        self.row_crop = np.fromfile(root / ROWMAP_FILENAME, dtype=np.int32)
        if self.row_crop.size != N_CORPUS_FEATURES:
            raise ValueError("row map does not match corpus dimensions")
        self._crop_rows: dict[int, np.ndarray] = {}

    @staticmethod
    def block(crop_id: int) -> tuple[int, int]:
        start = crop_id * N_LOCAL
        return start, start + N_LOCAL

    def crop_rows(self, crop_id: int) -> np.ndarray:
        """Physical rows holding a crop's features (non-contiguous on disk)."""
        rows = self._crop_rows.get(crop_id)
        if rows is None:
            rows = np.flatnonzero(self.row_crop == crop_id)
            self._crop_rows[crop_id] = rows
        return rows


@dataclass(frozen=True)
class QueryBatch:
    query_ids: np.ndarray            # (B,) int32
    features: np.ndarray             # (B, L, D_PROJ) float32
    lengths: np.ndarray              # (B,) int32 (fixed, kept for clarity)

    @property
    def size(self) -> int:
        return int(self.query_ids.shape[0])


def load_full_queries(pack_root: Path | str = PACK_ROOT) -> QueryBatch:
    data = np.load(Path(pack_root) / FULL_QUERY_FILENAME)
    return QueryBatch(
        query_ids=data["query_ids"].astype(np.int32),
        features=np.ascontiguousarray(data["features"], dtype=np.float32),
        lengths=data["lengths"].astype(np.int32),
    )


def load_crop_queries(pack_root: Path | str = PACK_ROOT) -> QueryBatch:
    data = np.load(Path(pack_root) / CROP_QUERY_FILENAME)
    return QueryBatch(
        query_ids=data["query_ids"].astype(np.int32),
        features=np.ascontiguousarray(data["features"], dtype=np.float32),
        lengths=data["lengths"].astype(np.int32),
    )


@dataclass(frozen=True)
class BoardRow:
    """One line on the published board: one physical scroll."""

    scroll_id: int
    score: float
    winner_crop_id: int
    winner_ord: int
    xyxy: tuple[int, int, int, int]
    tile: str


@dataclass(frozen=True)
class Board:
    query_id: int
    epoch: int
    rows: tuple[BoardRow, ...]        # exactly TOP_K, one row per scroll

    def scroll_ids(self) -> tuple[int, ...]:
        return tuple(r.scroll_id for r in self.rows)

    def winner_ids(self) -> tuple[int, ...]:
        return tuple(r.winner_crop_id for r in self.rows)

    def scores(self) -> tuple[float, ...]:
        return tuple(r.score for r in self.rows)


def boards_to_payload(boards: list[Board]) -> dict:
    return {
        "boards": [
            {
                "query_id": b.query_id,
                "epoch": b.epoch,
                "rows": [
                    {
                        "scroll_id": r.scroll_id,
                        "score": r.score,
                        "winner_crop_id": r.winner_crop_id,
                        "winner_ord": r.winner_ord,
                        "xyxy": list(r.xyxy),
                        "tile": r.tile,
                    }
                    for r in b.rows
                ],
            }
            for b in boards
        ]
    }


def payload_to_boards(payload: dict) -> list[Board]:
    boards: list[Board] = []
    for item in payload["boards"]:
        rows = tuple(
            BoardRow(
                scroll_id=r["scroll_id"],
                score=float(r["score"]),
                winner_crop_id=r["winner_crop_id"],
                winner_ord=r["winner_ord"],
                xyxy=tuple(r["xyxy"]),
                tile=r["tile"],
            )
            for r in item["rows"]
        )
        boards.append(Board(query_id=item["query_id"], epoch=item["epoch"], rows=rows))
    return boards


def load_reference_boards(epoch: int, pack_root: Path | str = PACK_ROOT) -> dict[str, list[Board]]:
    """Load the frozen single-process reference boards for an epoch."""
    path = Path(pack_root) / REFERENCE_FILENAME.format(epoch=epoch)
    payload = json.loads(path.read_text())
    return {
        "epoch": int(payload["epoch"]),
        "score_tol": float(payload["score_tol"]),
        "full": payload_to_boards({"boards": payload["full"]}),
        "crop": payload_to_boards({"boards": payload["crop"]}),
    }


def assert_topk_shape(boards: list[Board], expected: int) -> None:
    if len(boards) != expected:
        raise AssertionError(f"expected {expected} boards, got {len(boards)}")
    for b in boards:
        if len(b.rows) != TOP_K:
            raise AssertionError(f"board {b.query_id} has {len(b.rows)} rows")
        ids = [r.scroll_id for r in b.rows]
        if len(set(ids)) != TOP_K:
            raise AssertionError(f"board {b.query_id} repeats a scroll: {ids}")

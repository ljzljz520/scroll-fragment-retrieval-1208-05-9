"""Data structures and memory-mapped stores for the requisition desk.

Artifacts are kept as flat uint8 images on disk and only ever read through
numpy memmaps, so requisitioning two 128x128 tiles never materializes a
4096x4096 canvas in the heap. Panel features follow the same mmap pattern as
the long-scroll corpus.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

from . import config as cfg
from .geometry import Box, PanelFrame


@dataclass(frozen=True)
class Crack:
    """One physical crack in original-resolution artifact coordinates."""

    crack_id: str
    scroll_id: int
    # Ordered polyline points; the bounding box is the sealed crack range.
    points: tuple[tuple[int, int], ...]
    high_confidence: bool

    @property
    def xyxy(self) -> Box:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return (min(xs), min(ys), max(xs) + 1, max(ys) + 1)

    def to_dict(self) -> dict:
        return {
            "crack_id": self.crack_id,
            "scroll_id": self.scroll_id,
            "points": [list(p) for p in self.points],
            "high_confidence": self.high_confidence,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Crack":
        return cls(
            crack_id=str(payload["crack_id"]),
            scroll_id=int(payload["scroll_id"]),
            points=tuple((int(x), int(y)) for x, y in payload["points"]),
            high_confidence=bool(payload["high_confidence"]),
        )


@dataclass
class CrackCatalog:
    cracks: list[Crack]
    _by_scroll: dict[int, list[Crack]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        for crack in self.cracks:
            self._by_scroll.setdefault(crack.scroll_id, []).append(crack)

    def for_scroll(self, scroll_id: int) -> list[Crack]:
        return list(self._by_scroll.get(scroll_id, ()))

    def get(self, crack_id: str) -> Crack:
        for crack in self.cracks:
            if crack.crack_id == crack_id:
                return crack
        raise KeyError(crack_id)

    def save(self, pack_root: Path | str = cfg.PACK_ROOT) -> Path:
        path = Path(pack_root) / cfg.CRACK_CATALOG_FILENAME
        payload = {"cracks": [c.to_dict() for c in self.cracks]}
        path.write_text(json.dumps(payload, separators=(",", ":")))
        return path

    @classmethod
    def load(cls, pack_root: Path | str = cfg.PACK_ROOT) -> "CrackCatalog":
        path = Path(pack_root) / cfg.CRACK_CATALOG_FILENAME
        payload = json.loads(path.read_text())
        return cls([Crack.from_dict(item) for item in payload["cracks"]])


class RestrictedZones:
    """Restricted boxes per artifact; any overlap denies the requisition."""

    def __init__(self, zones: dict[int, list[Box]]):
        self.zones = {int(k): [tuple(map(int, b)) for b in v] for k, v in zones.items()}

    def is_restricted(self, scroll_id: int, box: Box) -> bool:
        from .geometry import intersects

        return any(intersects(box, zone) for zone in self.zones.get(scroll_id, ()))

    def save(self, pack_root: Path | str = cfg.PACK_ROOT) -> Path:
        path = Path(pack_root) / cfg.RESTRICTED_FILENAME
        path.write_text(json.dumps({"zones": self.zones}, separators=(",", ":")))
        return path

    @classmethod
    def load(cls, pack_root: Path | str = cfg.PACK_ROOT) -> "RestrictedZones":
        path = Path(pack_root) / cfg.RESTRICTED_FILENAME
        payload = json.loads(path.read_text())
        return cls({int(k): v for k, v in payload["zones"].items()})


class ArtifactImageStore:
    """One flat uint8 file per (scroll, scan), read via memmap.

    Memmaps are cached and reused: re-opening a 16 MiB mapping per tile cut
    dominated the requisition hot path, while the mapping itself keeps no
    image pages resident, so caching costs almost no RSS.
    """

    def __init__(self, pack_root: Path | str = cfg.PACK_ROOT, cache_size: int = 8):
        self.root = Path(pack_root) / cfg.IMAGES_DIRNAME
        self._cache_size = cache_size
        self._cache: dict[tuple[int, int], np.memmap] = {}

    def path_for(self, scroll_id: int, scan: int) -> Path:
        return self.root / f"artifact_{scroll_id:04d}_scan{scan}.u8"

    def open(self, scroll_id: int, scan: int) -> np.memmap:
        key = (scroll_id, scan)
        mm = self._cache.get(key)
        if mm is None:
            mm = np.memmap(self.path_for(key[0], key[1]), dtype=np.uint8, mode="r")
            mm = mm.reshape(cfg.CANVAS_H, cfg.CANVAS_W)
            if len(self._cache) >= self._cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = mm
        return mm

    def cut(self, scroll_id: int, scan: int, box: Box) -> np.ndarray:
        """Original-resolution crop; only the requested bytes are paged in.

        Returns a small contiguous copy of just the tile (128x128), never a
        view that would keep the whole 16 MiB memmap page set alive.
        """
        x0, y0, x1, y1 = box
        canvas = self.open(scroll_id, scan)
        return np.ascontiguousarray(canvas[y0:y1, x0:x1])


@dataclass(frozen=True)
class PanelRecord:
    frame: PanelFrame
    row_start: int
    row_count: int


class PanelFeatureStore:
    """mmap over projected panel descriptors plus a row -> panel map."""

    def __init__(self, pack_root: Path | str = cfg.PACK_ROOT):
        root = Path(pack_root)
        self._mm = np.memmap(root / cfg.FEATURES_FILENAME, dtype=np.float32, mode="r")
        from scroll_search.config import D_PROJ

        self.d_proj = D_PROJ
        self.features = self._mm.reshape(-1, D_PROJ)
        self.row_panel = np.fromfile(root / cfg.RAWMAP_FILENAME, dtype=np.int32)
        if self.row_panel.shape[0] != self.features.shape[0]:
            raise ValueError("panel row map does not match feature dimensions")
        frames_payload = json.loads((root / cfg.PANEL_FRAMES_FILENAME).read_text())
        self.records: dict[int, PanelRecord] = {}
        self.frames: dict[int, PanelFrame] = {}
        for item in frames_payload["panels"]:
            frame = PanelFrame(
                panel_id=int(item["panel_id"]),
                scroll_id=int(item["scroll_id"]),
                scan=int(item["scan"]),
                ord=int(item["ord"]),
                xyxy=tuple(item["xyxy"]),
            )
            rec = PanelRecord(
                frame=frame,
                row_start=int(item["row_start"]),
                row_count=int(item["row_count"]),
            )
            self.records[frame.panel_id] = rec
            self.frames[frame.panel_id] = frame
        self.centroids = np.ascontiguousarray(
            np.fromfile(root / cfg.CENTROIDS_FILENAME, dtype=np.float32).reshape(-1, D_PROJ)
        )
        # Precompute each panel's home clusters once; probing then only
        # intersects integer sets instead of rerunning a GEMM per query.
        self.panel_clusters: dict[int, set[int]] = {}
        for pid, rec in self.records.items():
            block = self.features[rec.row_start : rec.row_start + rec.row_count]
            self.panel_clusters[pid] = set(
                np.argmax(block @ self.centroids.T, axis=1).tolist()
            )

    def panel_rows(self, panel_id: int) -> np.ndarray:
        rec = self.records[panel_id]
        return np.arange(rec.row_start, rec.row_start + rec.row_count, dtype=np.int64)

    def panels_of_scroll(self, scroll_id: int) -> list[int]:
        return sorted(
            pid for pid, frame in self.frames.items() if frame.scroll_id == scroll_id
        )


@dataclass(frozen=True)
class CandidateRegion:
    """One matched region offered to the requisition rule.

    ``claim_xyxy`` is the claimable piece frame on the artifact canvas (the
    matched scan piece's region); ``crack_xyxy`` is the located crack box.
    Every delivered tile must stay inside the winning claim region.
    """

    panel_id: int
    scroll_id: int
    scan: int
    crack_xyxy: Box
    claim_xyxy: Box
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RequisitionTicket:
    crack_id: str
    scroll_id: int
    scan: int
    entry: str
    panel_id: int
    # Sealed crack range and the delivered tile, both in canvas coordinates.
    crack_xyxy: Box
    tile_xyxy: Box
    score: float

    def to_dict(self) -> dict:
        return {
            "crack_id": self.crack_id,
            "scroll_id": self.scroll_id,
            "scan": self.scan,
            "entry": self.entry,
            "panel_id": self.panel_id,
            "crack_xyxy": list(self.crack_xyxy),
            "tile_xyxy": list(self.tile_xyxy),
            "score": self.score,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "RequisitionTicket":
        return cls(
            crack_id=str(payload["crack_id"]),
            scroll_id=int(payload["scroll_id"]),
            scan=int(payload["scan"]),
            entry=str(payload["entry"]),
            panel_id=int(payload["panel_id"]),
            crack_xyxy=tuple(payload["crack_xyxy"]),
            tile_xyxy=tuple(payload["tile_xyxy"]),
            score=float(payload["score"]),
        )


class RequisitionDenied(RuntimeError):
    """Raised when every candidate overlaps a restricted zone."""

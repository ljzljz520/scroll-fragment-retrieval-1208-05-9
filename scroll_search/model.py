"""The frozen matching model: fixed projection plus L2 normalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import D_PROJ, D_RAW, MODEL_FILENAME, PACK_ROOT


class FrozenModel:
    """Deterministic, version-pinned feature projector.

    Raw local descriptors (D_RAW) are projected by a frozen matrix and
    renormalized; all downstream matching is cosine similarity on the
    projected vectors.
    """

    def __init__(self, projection: np.ndarray, version: str):
        if projection.shape != (D_RAW, D_PROJ):
            raise ValueError(f"bad projection shape {projection.shape}")
        self.projection = np.ascontiguousarray(projection, dtype=np.float32)
        self.version = version

    @classmethod
    def load(cls, pack_root: Path | str = PACK_ROOT) -> "FrozenModel":
        data = np.load(Path(pack_root) / MODEL_FILENAME)
        return cls(data["projection"].astype(np.float32), str(data["version"]))

    def encode(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=np.float32)
        if raw.ndim == 1:
            raw = raw[None, :]
        if raw.shape[1] != D_RAW:
            raise ValueError(f"expected {D_RAW}-d raw descriptors, got {raw.shape}")
        out = raw @ self.projection
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.maximum(norms, 1e-12, out=norms)
        out /= norms
        return np.ascontiguousarray(out, dtype=np.float32)

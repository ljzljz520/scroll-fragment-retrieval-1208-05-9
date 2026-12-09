"""Worker process: owns one crop shard and at most one index epoch.

A worker holds exactly one manifest/index pair at any time. When the
attribution is corrected the pair is swapped wholesale; requests stamped
with an older epoch are answered with a rejection instead of being scored
against the new index, so stale late results can never pollute new boards.
"""

from __future__ import annotations

import os

import numpy as np

from .config import EPOCH_V1, N_CROPS, N_WORKERS
from .ivf import IVFIndex, crop_max_scores
from .manifest import Manifest
from .store import CorpusStore


def shard_crop_ids(worker_id: int, n_workers: int = N_WORKERS) -> np.ndarray:
    """Crop-id parity shards: every scroll's eight pieces are split across
    the two processes (four each)."""
    return np.arange(worker_id, N_CROPS, n_workers, dtype=np.int64)


class ScrollWorker:
    def __init__(self, worker_id: int, pack_root: str):
        self.worker_id = worker_id
        self.pack_root = pack_root
        self.epoch: int | None = None
        self.store = CorpusStore(pack_root)
        self.index: IVFIndex | None = None
        self.manifest: Manifest | None = None
        self.shard = shard_crop_ids(worker_id)

    def swap_epoch(self, epoch: int) -> int:
        # Drop the old pair before constructing the new one: two crop-index
        # versions are never resident simultaneously.
        self.index = None
        self.manifest = None
        self.epoch = None
        manifest = Manifest.load(epoch, self.pack_root)
        index = IVFIndex.load(self.store, self.pack_root)
        self.manifest = manifest
        self.index = index
        self.epoch = epoch
        return self.epoch

    def resident_epoch(self) -> int:
        # Invariant: index and manifest either both match one epoch or are
        # both absent together; a half-loaded pair can never be observed.
        if self.index is None or self.manifest is None:
            assert self.index is None and self.manifest is None and self.epoch is None
            return -1
        assert self.manifest.epoch == self.epoch
        return self.epoch

    def score(self, epoch: int, query_id: int, slot: int, features: np.ndarray) -> dict:
        if self.epoch != epoch:
            return {
                "ok": False,
                "reason": "stale_epoch",
                "worker_id": self.worker_id,
                "requested_epoch": epoch,
                "resident_epoch": self.epoch,
                "query_id": query_id,
                "slot": slot,
            }
        scores = crop_max_scores(self.index, features, allowed_crops=self.shard)
        return {
            "ok": True,
            "epoch": epoch,
            "worker_id": self.worker_id,
            "query_id": query_id,
            "slot": slot,
            "scores": scores,
        }


def worker_loop(worker_id: int, pack_root: str, task_q, result_q) -> None:
    # Pin one BLAS thread per process; imported after env vars were set in
    # scroll_search/__init__.py.
    os.sched_setaffinity(0, {worker_id % os.cpu_count()})
    try:
        worker = ScrollWorker(worker_id, pack_root)
        while True:
            task = task_q.get()
            kind = task[0]
            if kind == "stop":
                result_q.put(("stopped", worker_id))
                return
            if kind == "swap":
                epoch = task[1]
                result_q.put(("swapped", worker_id, worker.swap_epoch(epoch)))
                continue
            if kind == "resident":
                result_q.put(("resident", worker_id, worker.resident_epoch()))
                continue
            if kind == "score":
                _, epoch, query_id, slot, features = task
                result_q.put(("score", worker.score(epoch, query_id, slot, features)))
                continue
            raise ValueError(f"unknown task kind {kind}")
    except Exception:  # surface failures instead of silently blocking
        import traceback

        result_q.put(("worker_error", worker_id, traceback.format_exc()))
        raise

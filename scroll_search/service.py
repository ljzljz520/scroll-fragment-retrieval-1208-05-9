"""Coordinator service: two worker processes, out-of-order tolerant merging.

The eight pieces of every scroll are split by crop-id parity across two
processes. Each process scores its own shard; the coordinator recombines
partial per-crop score vectors with an element-wise maximum and then runs
the *same* object-level merge as the single-process engine.

Chunks are deliberately handed out in an interleaved order and results may
arrive back out of order; every envelope carries query id and epoch, so
recombination is order-independent.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

from .config import EPOCH_V1, N_WORKERS, PACK_ROOT
from .engine import build_board
from .manifest import Manifest
from .store import Board, QueryBatch
from .worker import worker_loop


def _spawn_pythonpath() -> str:
    roots = [str(Path(__file__).resolve().parent.parent)]
    for entry in sys.path:
        if entry and entry not in roots:
            roots.append(entry)
    existing = os.environ.get("PYTHONPATH", "")
    merged = os.pathsep.join(roots + ([existing] if existing else []))
    return merged


class StaleResultError(RuntimeError):
    """Raised when a worker returns an answer stamped with an old epoch."""


class DistributedService:
    def __init__(self, pack_root: Path | str = PACK_ROOT, n_workers: int = N_WORKERS, epoch: int = EPOCH_V1):
        self.pack_root = str(pack_root)
        self.n_workers = n_workers
        self.epoch: int | None = None
        # fork deadlocks against the OpenBLAS runtime already loaded in the
        # parent; spawn starts clean interpreters with single-thread BLAS.
        self._ctx = mp.get_context("spawn")
        os.environ["PYTHONPATH"] = _spawn_pythonpath()
        self._task_qs = [self._ctx.Queue() for _ in range(n_workers)]
        self._result_q = self._ctx.Queue()
        self._workers = [
            self._ctx.Process(
                target=worker_loop,
                args=(wid, self.pack_root, self._task_qs[wid], self._result_q),
                name=f"scroll-worker-{wid}",
            )
            for wid in range(n_workers)
        ]
        for p in self._workers:
            p.start()
        self.swap_epoch(epoch)

    def swap_epoch(self, epoch: int) -> None:
        for q in self._task_qs:
            q.put(("swap", epoch))
        acks = []
        while len(acks) < self.n_workers:
            msg = self._result_q.get()
            if msg[0] != "swapped":
                raise RuntimeError(f"unexpected message during swap: {msg[:2]}")
            acks.append(msg)
        self.epoch = epoch

    def _drain(self, expected: int, timeout: float = 120.0) -> list:
        messages = []
        deadline = time.monotonic() + timeout
        while len(messages) < expected:
            remaining = max(0.0, deadline - time.monotonic())
            msg = self._result_q.get(timeout=remaining)
            messages.append(msg)
        return messages

    def run_batch(
        self,
        batch: QueryBatch,
        manifest: Manifest,
        shuffled_dispatch: bool = True,
        chunk_size: int = 25,
    ) -> list[Board]:
        if manifest.epoch != self.epoch:
            raise StaleResultError(
                f"manifest epoch {manifest.epoch} != resident epoch {self.epoch}"
            )
        n = batch.size
        chunk_starts = list(range(0, n, chunk_size))
        if shuffled_dispatch:
            # Reverse half the chunks so results deliberately come back out
            # of query order; every query still reaches both workers.
            order = list(range(len(chunk_starts)))
            order[1::2] = order[1::2][::-1]
            chunk_starts = [chunk_starts[i] for i in order]

        # Keyed by array slot, not query id: a stress batch may legitimately
        # repeat a query id, and slots are always unique.
        partial: dict[int, list[np.ndarray]] = {i: [] for i in range(n)}

        def _enqueue(start: int, end: int) -> int:
            count = 0
            for i in range(start, end):
                qid = int(batch.query_ids[i])
                # The slot rides along for recombination; the worker only
                # scores (epoch, features) and echoes the envelope fields.
                envelope = (
                    "score",
                    self.epoch,
                    qid,
                    i,
                    np.ascontiguousarray(batch.features[i]),
                )
                # Both workers must score the query, each on its parity shard.
                for wid in range(self.n_workers):
                    self._task_qs[wid].put(envelope)
                count += self.n_workers
            return count

        def _collect(how_many: int) -> None:
            for _ in range(how_many):
                kind, payload = self._result_q.get(timeout=300)
                if kind == "worker_error":
                    raise RuntimeError(f"worker {payload[0]} failed:\n{payload[1]}")
                if kind != "score":
                    raise RuntimeError(f"unexpected message kind {kind}")
                if not payload["ok"]:
                    raise StaleResultError(
                        f"worker {payload['worker_id']} rejected query {payload['query_id']}: "
                        f"requested epoch {payload['requested_epoch']}, "
                        f"resident epoch {payload['resident_epoch']}"
                    )
                if payload["epoch"] != self.epoch:
                    raise StaleResultError(
                        f"envelope epoch {payload['epoch']} != resident {self.epoch}"
                    )
                partial[payload["slot"]].append(payload["scores"])

        # Pipelined: keep at most two chunks in flight per worker so the OS
        # pipes never fill and block the producers.
        max_in_flight = 2
        next_chunk = 0
        in_flight = 0
        while next_chunk < len(chunk_starts) or in_flight > 0:
            while next_chunk < len(chunk_starts) and in_flight < max_in_flight:
                start = chunk_starts[next_chunk]
                end = min(start + chunk_size, n)
                in_flight += _enqueue(start, end)
                next_chunk += 1
            drain = min(in_flight, chunk_size * self.n_workers)
            _collect(drain)
            in_flight -= drain

        boards: list[Board] = []
        for i in range(n):
            qid = int(batch.query_ids[i])
            pieces = partial[i]
            if len(pieces) != self.n_workers:
                raise AssertionError(f"query {qid} got {len(pieces)} shard replies")
            # Element-wise maximum recombines the two parity shards. The
            # union is the same set of crops regardless of arrival order.
            crop_scores = np.maximum.reduce(pieces)
            boards.append(build_board(qid, crop_scores, manifest))
        return boards

    def submit_stale(self, epoch: int, query_id: int, features: np.ndarray, target_worker: int = 0) -> dict:
        """Simulate a lagging worker request from before an attribution fix."""
        # slot -1 marks an out-of-band late envelope that is never merged.
        self._task_qs[target_worker].put(
            ("score", epoch, query_id, -1, np.ascontiguousarray(features))
        )
        _, payload = self._result_q.get(timeout=60)
        return payload

    def close(self) -> None:
        for q in self._task_qs:
            q.put(("stop",))
        for p in self._workers:
            p.join(timeout=30)
        for p in self._workers:
            if p.is_alive():
                p.terminate()
        self._workers.clear()

    def __enter__(self) -> "DistributedService":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

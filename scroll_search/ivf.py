"""IVF retrieval fused into a single GEMM over a cluster-sorted corpus.

The corpus file groups rows by coarse cluster and, inside each cluster, by
crop id. Each query descriptor probes its N_PROBE nearest clusters; the union
of probed clusters determines which crops are reachable (candidate selection
needs no similarity GEMM -- membership follows from the layout alone).

Every reachable crop's fixed 500-row block is then gathered and scored in one
matrix product; the per-crop score is the mean, over query descriptors, of
the maximum cosine similarity across the crop's locals. Because all probed
rows lie inside those blocks, this single GEMM subsumes the traditional
coarse and fine stages without changing any value.

The identical code path serves the single-process reference and the sharded
workers: probe decisions are global, and only the reachable row set is masked
to a worker's parity shard afterward, so both runs compute byte-identical
similarities in the same order.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import (
    CENTROIDS_FILENAME,
    D_PROJ,
    N_CORPUS_FEATURES,
    N_CROPS,
    N_LISTS,
    N_LOCAL,
    N_PROBE,
    PACK_ROOT,
)


def train_centroids(features: np.ndarray, n_lists: int = N_LISTS, seed: int = 71) -> np.ndarray:
    """Deterministic mini-batch k-means over the frozen corpus."""
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(features.shape[0], size=min(60_000, features.shape[0]), replace=False)
    sample = np.asarray(features[sample_idx], dtype=np.float32)
    init_idx = rng.choice(sample.shape[0], size=n_lists, replace=False)
    centroids = np.array(sample[init_idx], dtype=np.float32)
    for _ in range(12):
        assignments = np.empty(sample.shape[0], dtype=np.int32)
        for start in range(0, sample.shape[0], 12_000):
            block = sample[start : start + 12_000]
            assignments[start : start + block.shape[0]] = np.argmax(block @ centroids.T, axis=1)
        new_centroids = np.zeros_like(centroids)
        for cluster in range(n_lists):
            members = sample[assignments == cluster]
            if members.shape[0]:
                vec = members.mean(axis=0)
                norm = np.linalg.norm(vec)
                new_centroids[cluster] = vec / max(norm, 1e-12)
            else:
                new_centroids[cluster] = centroids[cluster]
        if np.array_equal(new_centroids, centroids):
            break
        centroids = new_centroids
    return np.ascontiguousarray(centroids, dtype=np.float32)


def save_centroids(centroids: np.ndarray, pack_root: Path | str = PACK_ROOT) -> Path:
    path = Path(pack_root) / CENTROIDS_FILENAME
    centroids.astype(np.float32).tofile(path)
    return path


class IVFIndex:
    """Cluster-sorted IVF view over the mmap corpus."""

    def __init__(self, corpus, centroids: np.ndarray):
        self.corpus = corpus
        self.centroids = np.ascontiguousarray(centroids, dtype=np.float32)
        self._built = False
        # All indices stay within int32 range (1.2M rows / 2400 crops), so the
        # index tables use int32 to keep the per-worker private heap small.
        self.cluster_offsets = np.zeros(N_LISTS + 1, dtype=np.int32)
        self.row_crop = np.empty(N_CORPUS_FEATURES, dtype=np.int32)
        self.crop_row_starts = np.zeros(N_CROPS + 1, dtype=np.int32)
        self.crop_rows_sorted = np.empty(N_CORPUS_FEATURES, dtype=np.int32)

    @classmethod
    def load(cls, corpus, pack_root: Path | str = PACK_ROOT) -> "IVFIndex":
        centroids = np.fromfile(Path(pack_root) / CENTROIDS_FILENAME, dtype=np.float32)
        centroids = centroids.reshape(N_LISTS, D_PROJ)
        return cls(corpus, centroids)

    def build(self) -> None:
        if self._built:
            return
        # The pack builder stored rows cluster-sorted; verify the boundaries
        # against freshly computed assignments rather than assuming them.
        assign = np.empty(N_CORPUS_FEATURES, dtype=np.int32)
        for start in range(0, N_CORPUS_FEATURES, 200_000):
            block = self.corpus.features[start : start + 200_000]
            assign[start : start + block.shape[0]] = np.argmax(block @ self.centroids.T, axis=1)
        boundaries = np.searchsorted(assign, np.arange(N_LISTS + 1))
        self.cluster_offsets = boundaries.astype(np.int32)
        self.row_crop = self.corpus.row_crop
        # One global sort gives every crop's physical row segment once.
        order = np.argsort(self.row_crop, kind="stable").astype(np.int32)
        sorted_crops = self.row_crop[order]
        crop_bounds = np.searchsorted(sorted_crops, np.arange(N_CROPS + 1))
        self.crop_row_starts = crop_bounds.astype(np.int32)
        self.crop_rows_sorted = order
        # Per-shard, cluster-sorted physical rows and crop ids, built lazily so
        # each worker only materializes its own parity shard's layout.
        self._shard_cache: dict[int, dict] = {}
        self._built = True

    def shard_layout(self, shard_crops: np.ndarray) -> dict:
        """Cached cluster-sorted (rows, crops, offsets) for one parity shard.

        The corpus is already cluster-sorted, so selecting the shard's rows
        keeps cluster order; the per-cluster offsets are computed once and
        reused by every query, removing per-query boolean masking.
        """
        key = int(np.asarray(shard_crops).min())
        cached = self._shard_cache.get(key)
        if cached is not None:
            return cached
        in_shard = np.zeros(N_CROPS, dtype=bool)
        in_shard[np.asarray(shard_crops, dtype=np.int64)] = True
        rows = np.flatnonzero(in_shard[self.row_crop]).astype(np.int32)
        crops = self.row_crop[rows]
        # Per-cluster boundaries over the kept (still cluster-sorted) rows.
        cluster_id = np.searchsorted(self.cluster_offsets, rows, side="right") - 1
        offsets = np.searchsorted(cluster_id, np.arange(N_LISTS + 1)).astype(np.int32)
        cached = {"rows": rows, "crops": crops, "offsets": offsets}
        self._shard_cache[key] = cached
        return cached

    def probe_lists(self, query_desc: np.ndarray) -> np.ndarray:
        """Indices of the N_PROBE nearest coarse lists (sorted)."""
        top = np.argpartition(query_desc @ self.centroids.T, -N_PROBE)[-N_PROBE:]
        top.sort()
        return top

    def crop_rows(self, crop_id: int) -> np.ndarray:
        a = int(self.crop_row_starts[crop_id])
        b = int(self.crop_row_starts[crop_id + 1])
        return self.crop_rows_sorted[a:b]

    def reached_crops(
        self, query_features: np.ndarray, allowed_crops: np.ndarray | None = None
    ) -> np.ndarray:
        """Crops in scope that intersect at least one probed cluster.

        Probe *decisions* are global and identical in every process. This set
        is exactly the fine-stage candidate set, and it needs no similarity
        GEMM: membership follows from the cluster-sorted layout alone.
        """
        self.build()
        flat_q = np.ascontiguousarray(query_features.reshape(-1, D_PROJ))
        per_desc_lists = [self.probe_lists(desc) for desc in flat_q]
        list_union = np.unique(np.concatenate(per_desc_lists))

        if allowed_crops is None:
            lay_crops = self.row_crop
            lay_offsets = self.cluster_offsets
        else:
            layout = self.shard_layout(allowed_crops)
            lay_crops = layout["crops"]
            lay_offsets = layout["offsets"]

        crop_parts: list[np.ndarray] = []
        for k in list_union:
            lo = int(lay_offsets[k])
            hi = int(lay_offsets[k + 1])
            if hi > lo:
                crop_parts.append(lay_crops[lo:hi])
        if not crop_parts:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate(crop_parts))


def crop_max_scores(
    index: IVFIndex,
    query_features: np.ndarray,
    allowed_crops: np.ndarray | None = None,
) -> np.ndarray:
    """Per-crop mean of per-descriptor max cosine similarities.

    Single fused GEMM. The IVF probe decides which crops are reachable; each
    reached crop's full fixed-size block is then scored in one matrix product.
    Every coarse-stage row lies inside those blocks, so this one GEMM subsumes
    the old coarse GEMM and returns byte-identical per-crop scores.
    ``allowed_crops`` bounds the reachable set to a worker's parity shard;
    None evaluates the whole corpus (the single-process reference path).
    """
    index.build()
    flat_q = np.ascontiguousarray(query_features.reshape(-1, D_PROJ))
    n_desc = flat_q.shape[0]
    reached = index.reached_crops(query_features, allowed_crops=allowed_crops)
    out = np.full(N_CROPS, -np.inf, dtype=np.float32)
    if reached.size == 0:
        return out

    # One GEMM over each reached crop's full 500-row block. The rows are
    # gathered crop by crop, so the result reshapes into regular segments and
    # the per-crop maximum is a plain tensor reduction.
    row_blocks = [index.crop_rows(int(cid)) for cid in reached]
    rows = np.concatenate(row_blocks)
    sims = index.corpus.features[rows] @ flat_q.T
    seg_max = sims.reshape(reached.size, N_LOCAL, n_desc).max(axis=1)
    out[reached] = seg_max.mean(axis=1).astype(np.float32)
    return out

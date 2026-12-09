#!/usr/bin/env python3
"""Build the frozen test pack.

Layout written under testpack/:
  frozen_model.npz        frozen projection + model version tag
  corpus_features.f32     1.2M x D_PROJ normalized local features (mmap)
  ivf_centroids.f32       frozen IVF coarse centroids
  full_queries.npz        300 full-image query sets (40 descriptors each)
  crop_queries.npz        500 single-crop query sets (8 descriptors each)
  manifest_v1.json        original attribution (eight pieces per scroll)
  manifest_v2.json        corrected attribution after two crop moves
  tiles/                  one tiny synthetic tile per physical crop
"""

from __future__ import annotations

import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scroll_search.config import (  # noqa: E402
    CENTROIDS_FILENAME,
    CORPUS_FILENAME,
    ROWMAP_FILENAME,
    CROP_QUERY_FILENAME,
    D_PROJ,
    D_RAW,
    EPOCH_V1,
    FULL_QUERY_FILENAME,
    MANIFEST_FILENAME,
    MODEL_FILENAME,
    N_CROPS,
    N_CROPS_PER_SCROLL,
    N_LISTS,
    N_LOCAL,
    N_SCROLLS,
    PACK_ROOT,
    Q_FEATURES_CROP,
    Q_FEATURES_FULL,
    REATTR_DONOR_A,
    REATTR_DONOR_B,
)
from scroll_search.ivf import save_centroids, train_centroids  # noqa: E402
from scroll_search.manifest import Manifest, build_v1_manifest, reattribute  # noqa: E402
from scroll_search.model import FrozenModel  # noqa: E402

SEED = 20261209
MODEL_VERSION = "frozen-match-1.0"


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    return (mat / norms).astype(np.float32)


def _write_tile(path: Path, crop_id: int) -> None:
    """Write a deterministic 16x16 grayscale PNG without image libraries."""
    width = height = 16
    base = (crop_id * 37) % 256
    rows = []
    for y in range(height):
        row = bytearray([0])  # filter type 0
        for x in range(width):
            row.append((base + x * 7 + y * 13) % 256)
        rows.append(bytes(row))
    raw = b"".join(rows)
    compressed = zlib.compress(raw, 9)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def build(pack_root: Path = PACK_ROOT) -> None:
    pack_root.mkdir(parents=True, exist_ok=True)
    (pack_root / "tiles").mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Frozen matching model.
    projection, _ = np.linalg.qr(rng.standard_normal((D_RAW, D_RAW)).astype(np.float32))
    projection = np.ascontiguousarray(projection[:, :D_PROJ], dtype=np.float32)
    np.savez(pack_root / MODEL_FILENAME, projection=projection, version=MODEL_VERSION)
    model = FrozenModel(projection, MODEL_VERSION)

    # 2. Home-cluster generation. Each scroll owns one of N_LISTS coarse
    #    neighborhoods; its local features are random preimages whose
    #    projection lands on that neighborhood's projected anchor, so after
    #    the frozen projection each IVF cluster holds only a handful of
    #    scrolls and probe lists stay highly selective.
    raw_anchors = _normalize(rng.standard_normal((N_LISTS, D_RAW)).astype(np.float32))
    proj_anchors = raw_anchors @ projection
    proj_anchors = _normalize(proj_anchors)
    # Pseudo-inverse maps a desired projected vector back to a raw descriptor;
    # rows of the orthogonal factor make this numerically clean.
    pinv = projection.T  # projection has orthonormal columns (QR factor)
    scroll_home = rng.integers(0, N_LISTS, size=N_SCROLLS)
    home = np.repeat(scroll_home, N_CROPS_PER_SCROLL * N_LOCAL).astype(np.int64)

    desired = proj_anchors[home] + 0.12 * rng.standard_normal(
        (N_CROPS * N_LOCAL, D_PROJ)
    ).astype(np.float32)
    raw = desired @ pinv
    # Add energy in the projection's null space so raw descriptors are not
    # degenerate while leaving the projected feature unchanged.
    null_basis = np.eye(D_RAW, dtype=np.float32) - projection @ projection.T
    raw += (rng.standard_normal((N_CROPS * N_LOCAL, D_RAW)).astype(np.float32) @ null_basis) * 0.3

    # 3. Engineered exact ties inside the two donor scrolls: their two last
    #    pieces share descriptors, so re-attribution visibly moves a
    #    genuinely tied-for-first crop.
    tied_pairs = [
        (REATTR_DONOR_A * N_CROPS_PER_SCROLL + 6, REATTR_DONOR_A * N_CROPS_PER_SCROLL + 7),
        (REATTR_DONOR_B * N_CROPS_PER_SCROLL + 6, REATTR_DONOR_B * N_CROPS_PER_SCROLL + 7),
    ]
    for cid_a, cid_b in tied_pairs:
        a0, a1 = cid_a * N_LOCAL, (cid_a + 1) * N_LOCAL
        b0, b1 = cid_b * N_LOCAL, (cid_b + 1) * N_LOCAL
        raw[b0:b1] = raw[a0:a1]

    corpus = model.encode(raw)

    # 5. Frozen IVF centroids, then physically reorder the corpus: cluster
    #    first and crop inside cluster. The row map preserves the identity
    #    of every feature for attribution swaps later.
    centroids = train_centroids(corpus, n_lists=N_LISTS, seed=SEED)
    save_centroids(centroids, pack_root)
    assign = np.empty(corpus.shape[0], dtype=np.int32)
    for start in range(0, corpus.shape[0], 100_000):
        block = corpus[start : start + 100_000]
        assign[start : start + block.shape[0]] = np.argmax(block @ centroids.T, axis=1)
    order = np.lexsort((np.arange(corpus.shape[0]) // N_LOCAL, assign))
    corpus_sorted = np.ascontiguousarray(corpus[order], dtype=np.float32)
    row_crop = (order // N_LOCAL).astype(np.int32)
    corpus_sorted.tofile(pack_root / CORPUS_FILENAME)
    row_crop.tofile(pack_root / ROWMAP_FILENAME)
    del corpus_sorted, row_crop, order, assign

    # 6. Full-image queries: projected features sampled across all eight
    #    pieces of the queried scroll, re-observed with small measurement
    #    noise in the matching space so probe lists stay reliable.
    full_ids = np.arange(N_SCROLLS, dtype=np.int32)
    full_enc = np.empty((N_SCROLLS, Q_FEATURES_FULL, D_PROJ), dtype=np.float32)
    for scroll_id in full_ids:
        crop_ids = np.arange(
            scroll_id * N_CROPS_PER_SCROLL,
            (scroll_id + 1) * N_CROPS_PER_SCROLL,
        )
        # Five descriptors drawn from each of the eight pieces.
        per_crop = Q_FEATURES_FULL // N_CROPS_PER_SCROLL
        picked_rows = np.concatenate(
            [
                cid * N_LOCAL + rng.integers(0, N_LOCAL, per_crop)
                for cid in crop_ids
            ]
        )
        picks = corpus[picked_rows]
        q = picks + 0.03 * rng.standard_normal(picks.shape).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        full_enc[scroll_id] = q
    np.savez(
        pack_root / FULL_QUERY_FILENAME,
        query_ids=full_ids,
        features=full_enc,
        lengths=np.full(N_SCROLLS, Q_FEATURES_FULL, dtype=np.int32),
    )

    # 7. Crop queries: one random piece from 500 random scroll/piece pairs.
    chosen_crops = rng.choice(N_CROPS, size=500, replace=False).astype(np.int32)
    chosen_crops.sort()
    crop_enc = np.empty((500, Q_FEATURES_CROP, D_PROJ), dtype=np.float32)
    for i, cid in enumerate(chosen_crops):
        base = cid * N_LOCAL
        picks = corpus[base : base + Q_FEATURES_CROP]
        q = picks + 0.03 * rng.standard_normal(picks.shape).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        crop_enc[i] = q
    np.savez(
        pack_root / CROP_QUERY_FILENAME,
        query_ids=chosen_crops,
        features=crop_enc,
        lengths=np.full(500, Q_FEATURES_CROP, dtype=np.int32),
    )
    del corpus

    # 8. Manifests: v1 original, v2 after the two re-attributions.
    v1 = build_v1_manifest()
    v1.save(pack_root)
    v2 = reattribute(v1, [(REATTR_DONOR_A, REATTR_DONOR_B), (REATTR_DONOR_B, REATTR_DONOR_A)])
    assert v2.epoch == EPOCH_V1 + 1
    v2.save(pack_root)

    # 9. Synthetic tiles keyed by physical crop id.
    for cid in range(N_CROPS):
        _write_tile(pack_root / "tiles" / f"crop_{cid:04d}.png", cid)

    meta = {
        "model_version": MODEL_VERSION,
        "seed": SEED,
        "n_scrolls": N_SCROLLS,
        "n_crops": N_CROPS,
        "n_local_per_crop": N_LOCAL,
        "n_corpus_features": N_CROPS * N_LOCAL,
        "ivf_lists": N_LISTS,
        "tied_pairs": tied_pairs,
        "reattribution_moves": [
            {"from": REATTR_DONOR_A, "to": REATTR_DONOR_B},
            {"from": REATTR_DONOR_B, "to": REATTR_DONOR_A},
        ],
    }
    (pack_root / "pack_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"pack built at {pack_root}: {N_CROPS * N_LOCAL:,} corpus features, "
        f"{N_SCROLLS} full queries, 500 crop queries"
    )


if __name__ == "__main__":
    build()

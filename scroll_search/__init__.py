"""Long-scroll retrieval desk: object-level merging over sharded crop shards."""

import os

# Two worker processes are the whole compute budget; keep every BLAS
# invocation single-threaded so the two processes never oversubscribe.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

from .config import (  # noqa: E402
    CORPUS_FILENAME,
    FULL_QUERY_FILENAME,
    CROP_QUERY_FILENAME,
    MANIFEST_FILENAME,
    MODEL_FILENAME,
    REFNORM_FILENAME,
    CENTROIDS_FILENAME,
    REFERENCE_FILENAME,
    TILES_DIRNAME,
    PACK_ROOT,
    D_RAW,
    D_PROJ,
    N_SCROLLS,
    N_CROPS_PER_SCROLL,
    N_LISTS,
    N_PROBE,
    TOP_K,
    N_WORKERS,
    EPOCH_V1,
    EPOCH_V2,
    SCORE_TOL,
)

__all__ = [
    "CORPUS_FILENAME",
    "FULL_QUERY_FILENAME",
    "CROP_QUERY_FILENAME",
    "MANIFEST_FILENAME",
    "MODEL_FILENAME",
    "REFNORM_FILENAME",
    "CENTROIDS_FILENAME",
    "REFERENCE_FILENAME",
    "TILES_DIRNAME",
    "PACK_ROOT",
    "D_RAW",
    "D_PROJ",
    "N_SCROLLS",
    "N_CROPS_PER_SCROLL",
    "N_LISTS",
    "N_PROBE",
    "TOP_K",
    "N_WORKERS",
    "EPOCH_V1",
    "EPOCH_V2",
    "SCORE_TOL",
]

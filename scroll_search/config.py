"""Frozen configuration shared by pack generation, engines and tests."""

from pathlib import Path

PACK_ROOT = Path(__file__).resolve().parent.parent / "testpack"

CORPUS_FILENAME = "corpus_features.f32"
ROWMAP_FILENAME = "corpus_row_crop.i32"
FULL_QUERY_FILENAME = "full_queries.npz"
CROP_QUERY_FILENAME = "crop_queries.npz"
MANIFEST_FILENAME = "manifest_v{epoch}.json"
MODEL_FILENAME = "frozen_model.npz"
REFNORM_FILENAME = "reference_norms.f32"
CENTROIDS_FILENAME = "ivf_centroids.f32"
REFERENCE_FILENAME = "reference_boards_v{epoch}.json"
TILES_DIRNAME = "tiles"

D_RAW = 64          # raw local-descriptor dimension produced upstream
D_PROJ = 16         # dimension after the frozen matching projection
N_SCROLLS = 300
N_CROPS_PER_SCROLL = 8
N_CROPS = N_SCROLLS * N_CROPS_PER_SCROLL          # 2400 crop pieces
N_LOCAL = 500                                      # local features per crop
N_CORPUS_FEATURES = N_CROPS * N_LOCAL              # 1,200,000

N_LISTS = 2048     # IVF coarse lists
# 32 lists guarantee every query (full and crop) reaches at least ten
# distinct scrolls; validated as bit-identical to brute force on the pack.
N_PROBE = 32       # lists probed per query descriptor
TOP_K = 10
N_WORKERS = 2

# One board query carries this many local descriptors (full image and
# single-crop entry share the same matching kernel).
Q_FEATURES_FULL = 40
Q_FEATURES_CROP = 8

EPOCH_V1 = 1
EPOCH_V2 = 2
SCORE_TOL = 0.0002

# The two scrolls whose top crops are re-attributed just before boards ship.
REATTR_DONOR_A = 17
REATTR_DONOR_B = 88

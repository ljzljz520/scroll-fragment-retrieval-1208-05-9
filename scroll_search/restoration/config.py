"""Frozen configuration for the zone-based restoration requisition desk.

The requisition desk reuses the long-scroll matching model on a separate
pack: one artifact is scanned twice (v1 in overlapping wide pieces, v2 as
narrow non-overlapping pieces) and every requisition resolves a drawn crack
back to original-resolution artifact coordinates.
"""

from __future__ import annotations

from pathlib import Path

# Dedicated pack; nothing here shares a file with the retrieval test pack.
PACK_ROOT = Path(__file__).resolve().parent.parent.parent / "testpack_restoration"

SCAN_V1 = 1
SCAN_V2 = 2
SCANS = (SCAN_V1, SCAN_V2)

# Two requisition entry points share one matching kernel.
ENTRY_FULL = "full"        # overview of the whole artifact
ENTRY_ZOOM = "zoom"        # local magnified piece

# Artifact canvas (original-resolution coordinate space).
CANVAS_W = 4096
CANVAS_H = 4096
N_SCROLLS_DEFAULT = 12          # artifacts in the committed test pack
BENCH_SCROLLS = 300             # full-scale benchmark target
CROP_TILE = 128                 # handed-out requisition tile is 128x128
CRACKS_PER_SCROLL = 4
N_PANEL_FEATURES = 400          # local descriptors stored per scan piece
N_CRACK_FEATURES = 8
N_LOCAL_NEIGH = 12              # descriptors sampled along a crack
PROBE_LISTS = 16

# A panel id is a physical piece identity; scan + ord name its frame.
V1_PANEL_W = 2080               # two overlapping wide pieces
V1_OVERLAP = 64
V2_PANEL_W = 512                # eight non-overlapping narrow pieces
V2_PANELS = 8

# Hard acceptance gates from the desk specification.
BOUNDARY_PX = 1                 # max coordinate mapping error, in pixels
SHARD_GAP = 0.00015             # shard-merge single-object score tolerance
TILE_PAD_CAP = 0                # tight tiles must not extend past the canvas

# Requisition tickets that touch a restricted zone are never issued.
RESTRICTED_FILENAME = "restricted_zones.json"
CRACK_CATALOG_FILENAME = "crack_catalog.json"
LEDGER_FILENAME = "requisition_ledger.json"
MODEL_FILENAME = "frozen_model.npz"
FEATURES_FILENAME = "panel_features.f32"
RAWMAP_FILENAME = "panel_row_map.i32"
CENTROIDS_FILENAME = "panel_centroids.f32"
PANEL_FRAMES_FILENAME = "panel_frames.json"
IMAGES_DIRNAME = "images"
TILES_DIRNAME = "tiles"

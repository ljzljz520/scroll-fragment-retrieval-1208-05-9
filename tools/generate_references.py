#!/usr/bin/env python3
"""Freeze single-process reference boards for both query entry points.

For every attribution epoch the ReferenceEngine (one process, the whole
corpus, no sharding) scores each full-image and each single-crop query and
writes the resulting top-10 object-level boards to
``reference_boards_v{epoch}.json``. Distributed runs are later checked
against these frozen baselines; the file is an artifact of the frozen pack
and must be regenerated only when the pack itself is rebuilt.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".pylibs"))

from scroll_search.config import (  # noqa: E402
    EPOCH_V1,
    EPOCH_V2,
    PACK_ROOT,
    REFERENCE_FILENAME,
    SCORE_TOL,
)
from scroll_search.ivf import IVFIndex  # noqa: E402
from scroll_search.engine import ReferenceEngine  # noqa: E402
from scroll_search.manifest import Manifest  # noqa: E402
from scroll_search.store import (  # noqa: E402
    CorpusStore,
    boards_to_payload,
    load_crop_queries,
    load_full_queries,
)


def generate(epoch: int, pack_root: Path) -> Path:
    manifest = Manifest.load(epoch, pack_root)
    store = CorpusStore(pack_root)
    index = IVFIndex.load(store, pack_root)
    index.build()
    engine = ReferenceEngine(index, manifest)

    full = load_full_queries(pack_root)
    crop = load_crop_queries(pack_root)
    full_boards = engine.run_batch(full)
    crop_boards = engine.run_batch(crop)

    payload = {
        "epoch": epoch,
        "score_tol": SCORE_TOL,
        "full": boards_to_payload(full_boards)["boards"],
        "crop": boards_to_payload(crop_boards)["boards"],
    }
    out = pack_root / REFERENCE_FILENAME.format(epoch=epoch)
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print(
        f"epoch {epoch}: wrote {len(full_boards)} full + {len(crop_boards)} crop "
        f"reference boards -> {out.name}",
        flush=True,
    )
    return out


def main() -> None:
    for epoch in (EPOCH_V1, EPOCH_V2):
        generate(epoch, PACK_ROOT)


if __name__ == "__main__":
    main()

"""Shared fixtures for restoration requisition tests.

The restoration pack is generated on demand into a per-run temp directory so
tests never depend on committed multi-hundred-megabyte images; every test
class gets a fresh pack copy so the persisted ledger cannot leak between
classes.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from scroll_search.restoration import config as cfg

_BUILT_PACK: Path | None = None


def ensure_pack_built() -> Path:
    """Build the canonical 12-artifact pack once, outside any test copy."""
    global _BUILT_PACK
    if _BUILT_PACK is not None and _BUILT_PACK.exists():
        return _BUILT_PACK
    cache = Path(tempfile.gettempdir()) / "restoration_pack_cache"
    if not (cache / "pack_meta.json").exists():
        from tools.build_restoration_pack import build

        build(cache, n_scrolls=cfg.N_SCROLLS_DEFAULT)
    _BUILT_PACK = cache
    return cache


def fresh_pack() -> Path:
    """Private copy of the cached pack for one test class.

    The cached pack is read-only reference data; every ledger write lands in
    the copy, so test classes can never pollute each other through it.
    """
    source = ensure_pack_built()
    target = Path(tempfile.mkdtemp(prefix="restoration_pack_"))
    shutil.copytree(source, target, dirs_exist_ok=True)
    reset_ledger(target)
    return target


def reset_ledger(pack: Path) -> None:
    """Drop in-memory and persisted tickets so tests cannot see each other."""
    ledger = Path(pack) / cfg.LEDGER_FILENAME
    if ledger.exists():
        ledger.unlink()


def load_queries(pack: Path):
    data = np.load(pack / "crack_queries.npz", allow_pickle=True)
    rows = {}
    for i in range(data["features"].shape[0]):
        key = (str(data["crack_id"][i]), int(data["scan"][i]))
        rows[key] = {
            "features": np.ascontiguousarray(data["features"][i]),
            "scroll_id": int(data["scroll_id"][i]),
            "home_panel": int(data["home_panel"][i]),
            "local_xyxy": tuple(int(v) for v in data["local_xyxy"][i]),
        }
    return rows

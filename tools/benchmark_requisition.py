#!/usr/bin/env python3
"""Benchmark zone requisition against whole-image delivery.

Scenario from the desk specification: four worker processes, 300
4096x4096 artifacts, two 128x128 tiles requisitioned per artifact. Whole
delivery materializes each full canvas; zone delivery mmaps only the two
tiles. Each mode runs in its own clean subprocess and reports wall time
plus incremental peak RSS over that process's pre-workload baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".pylibs"))

from scroll_search.restoration import config as cfg

TIME_RATIO_LIMIT = 0.25
RSS_LIMIT_MIB = 160.0


def _run_in_subprocess(mode: str, pack: Path, n_scrolls: int, tiles_per: int) -> dict:
    worker = Path(__file__).with_name("_benchmark_worker.py")
    cmd = f"{sys.executable} {worker} {mode} {pack} {n_scrolls} {tiles_per}"
    with os.popen(cmd) as pipe:
        return json.loads(pipe.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", default=str(cfg.PACK_ROOT))
    parser.add_argument("--n-scrolls", type=int, default=cfg.BENCH_SCROLLS)
    parser.add_argument("--tiles-per", type=int, default=2)
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="measure first-touch (cold page cache) behavior instead of steady state",
    )
    args = parser.parse_args()
    pack = Path(args.pack)

    if not args.no_warmup:
        # Page each image pack in once for both modes so the reported ratio
        # compares steady-state compute, not which process faulted first.
        _run_in_subprocess("whole", pack, args.n_scrolls, args.tiles_per)
        _run_in_subprocess("zone", pack, args.n_scrolls, args.tiles_per)

    zone = _run_in_subprocess("zone", pack, args.n_scrolls, args.tiles_per)
    whole = _run_in_subprocess("whole", pack, args.n_scrolls, args.tiles_per)
    ratio = zone["elapsed_s"] / whole["elapsed_s"]
    rss_delta = float(zone["incremental_peak_rss_mib"])
    report = {
        "n_scrolls": args.n_scrolls,
        "tiles_per_scroll": args.tiles_per,
        "warmed": not args.no_warmup,
        "zone": zone,
        "whole": whole,
        "time_ratio": ratio,
        "time_ratio_limit": TIME_RATIO_LIMIT,
        "zone_incremental_peak_rss_mib": rss_delta,
        "rss_limit_mib": RSS_LIMIT_MIB,
        "passes_time": ratio < TIME_RATIO_LIMIT,
        "passes_rss": rss_delta <= RSS_LIMIT_MIB,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

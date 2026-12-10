"""Resource red lines for zone requisition.

The full-scale contract is four cores, 300 4096x4096 artifacts and two
128x128 tiles per artifact: zone requisition must finish in under a quarter
of whole-image delivery time while adding at most 160 MiB of peak RSS. The
small pack keeps the ordinary suite fast; set RESTORATION_FULL_BENCH=1 to
exercise the real 300-artifact benchmark end to end.
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401

from scroll_search.restoration import config as cfg

from _fixtures import ensure_pack_built

WORKSPACE = Path(__file__).resolve().parent.parent.parent
BENCH = WORKSPACE / "tools" / "benchmark_requisition.py"
WORKER = WORKSPACE / "tools" / "_benchmark_worker.py"

TIME_RATIO_LIMIT = 0.25
RSS_LIMIT_MIB = 160.0
# The 12-artifact pack is too small for whole delivery to show its fixed
# per-canvas cost; 120 artifacts make the time/memory gap representative
# while keeping the ordinary suite well inside its budget.
MEDIUM_SCROLLS = 120


def _medium_pack() -> Path:
    pack = Path(os.environ.get(
        "RESTORATION_MEDIUM_PACK", "/tmp/restoration_medium_pack"
    ))
    if not (pack / "pack_meta.json").exists():
        from tools.build_restoration_pack import build

        build(pack, n_scrolls=MEDIUM_SCROLLS)
    return pack


def _run_worker(mode: str, pack: Path, n_scrolls: int, tiles_per: int = 2) -> dict:
    out = subprocess.run(
        [sys.executable, str(WORKER), mode, str(pack), str(n_scrolls), str(tiles_per)],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        raise AssertionError(
            f"worker {mode} failed (rc={out.returncode}):\n{out.stderr}"
        )
    return json.loads(out.stdout.strip().splitlines()[-1])


class ResourceLimitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.small_pack = ensure_pack_built()
        cls.pack = _medium_pack()
        cls.n_scrolls = MEDIUM_SCROLLS
        # Warm both image packs so the comparison measures steady-state
        # compute rather than first-touch page faults of either mode.
        _run_worker("whole", cls.pack, cls.n_scrolls)
        _run_worker("zone", cls.pack, cls.n_scrolls)

    def _compare_modes(self, n_scrolls: int):
        zone = _run_worker("zone", self.pack, n_scrolls)
        whole = _run_worker("whole", self.pack, n_scrolls)
        self.assertEqual(zone["tiles"], 2 * n_scrolls)
        self.assertEqual(whole["tiles"], 2 * n_scrolls)
        ratio = zone["elapsed_s"] / whole["elapsed_s"]
        return zone, whole, ratio

    def test_zone_under_quarter_of_whole_delivery_time(self):
        _, _, ratio = self._compare_modes(self.n_scrolls)
        self.assertLess(
            ratio, TIME_RATIO_LIMIT,
            f"zone/whole time ratio {ratio:.3f} >= {TIME_RATIO_LIMIT}",
        )

    def test_zone_incremental_peak_rss_under_160_mib(self):
        zone, whole, _ = self._compare_modes(self.n_scrolls)
        self.assertLessEqual(
            zone["incremental_peak_rss_mib"], RSS_LIMIT_MIB,
            f"zone added {zone['incremental_peak_rss_mib']:.1f} MiB",
        )
        # Whole delivery retains every full canvas; the zone desk must avoid
        # that order of magnitude of resident memory.
        self.assertLess(zone["peak_rss_mib"], whole["peak_rss_mib"])

    def test_zone_delivers_only_tile_bytes(self):
        zone, whole, _ = self._compare_modes(self.n_scrolls)
        expected = 2 * self.n_scrolls * cfg.CROP_TILE * cfg.CROP_TILE
        self.assertEqual(zone["bytes_delivered"], expected)
        self.assertEqual(whole["bytes_delivered"], expected)
        # Whole delivery additionally materializes one canvas per artifact.
        self.assertEqual(
            whole["canvas_bytes"],
            self.n_scrolls * cfg.CANVAS_W * cfg.CANVAS_H,
        )

    @unittest.skipUnless(
        os.environ.get("RESTORATION_FULL_BENCH") == "1",
        "set RESTORATION_FULL_BENCH=1 to run the 300-artifact benchmark",
    )
    def test_full_scale_300_artifacts(self):
        full_pack = Path(os.environ.get(
            "RESTORATION_BENCH_PACK", "/tmp/restoration_bench_pack"
        ))
        if not (full_pack / "pack_meta.json").exists():
            from tools.build_restoration_pack import build

            build(full_pack, n_scrolls=cfg.BENCH_SCROLLS)
        out = subprocess.run(
            [
                sys.executable, str(BENCH),
                "--pack", str(full_pack),
                "--n-scrolls", str(cfg.BENCH_SCROLLS),
                "--tiles-per", "2",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        report = json.loads(out.stdout)
        self.assertTrue(report["passes_time"], report)
        self.assertTrue(report["passes_rss"], report)


if __name__ == "__main__":
    unittest.main(verbosity=2)

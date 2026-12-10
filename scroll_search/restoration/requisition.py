"""The zone-based requisition desk.

Both entry points (whole-artifact overview and magnified local piece) run
the same panel matching kernel, filter restricted zones, then hand back the
tight original-resolution tile of the winning candidate. A persisted ledger
keeps tickets keyed by (scan, crack) so a new scan can never overwrite a
piece already signed under an older one.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config as cfg
from .geometry import Box, tight_tile_within
from .matching import (
    PanelMatch,
    build_candidates,
    match_panels,
    match_scoped_panels,
    merge_shard_scores,
    score_gap,
    score_shards_inprocess,
    shard_panel_ids,
)
from .store import (
    ArtifactImageStore,
    CandidateRegion,
    CrackCatalog,
    PanelFeatureStore,
    RequisitionDenied,
    RequisitionTicket,
    RestrictedZones,
)


class RequisitionLedger:
    """Persisted ticket store; one ticket per (scan, crack)."""

    def __init__(self, tickets: list[RequisitionTicket] | None = None):
        self._tickets: dict[tuple[int, str], RequisitionTicket] = {}
        for ticket in tickets or []:
            self._tickets[(ticket.scan, ticket.crack_id)] = ticket

    @classmethod
    def load(cls, pack_root: Path | str = cfg.PACK_ROOT) -> "RequisitionLedger":
        path = Path(pack_root) / cfg.LEDGER_FILENAME
        if not path.exists():
            return cls()
        payload = json.loads(path.read_text())
        return cls([RequisitionTicket.from_dict(item) for item in payload["tickets"]])

    def save(self, pack_root: Path | str = cfg.PACK_ROOT) -> Path:
        path = Path(pack_root) / cfg.LEDGER_FILENAME
        ordered = [
            self._tickets[key]
            for key in sorted(self._tickets, key=lambda k: (k[0], k[1]))
        ]
        path.write_text(
            json.dumps({"tickets": [t.to_dict() for t in ordered]}, separators=(",", ":"))
        )
        return path

    def has(self, scan: int, crack_id: str) -> bool:
        return (scan, crack_id) in self._tickets

    def get(self, scan: int, crack_id: str) -> RequisitionTicket:
        return self._tickets[(scan, crack_id)]

    def record(self, ticket: RequisitionTicket) -> None:
        self._tickets[(ticket.scan, ticket.crack_id)] = ticket

    def record_and_persist(self, ticket: RequisitionTicket, pack_root: Path | str = cfg.PACK_ROOT) -> None:
        self.record(ticket)
        self.save(pack_root)

    def all(self) -> list[RequisitionTicket]:
        return [self._tickets[k] for k in sorted(self._tickets)]


@dataclass
class RequisitionResult:
    ticket: RequisitionTicket
    tile: np.ndarray
    candidates: tuple[CandidateRegion, ...]
    denied: tuple[CandidateRegion, ...]
    shard_gap: float


def _score_shard(
    pack_root: str, panel_ids: np.ndarray, query: np.ndarray
) -> dict[int, float]:
    store = PanelFeatureStore(pack_root)
    matches = match_panels(store, query, allowed_panels=panel_ids)
    return {m.panel_id: m.score for m in matches}


class RequisitionDesk:
    def __init__(
        self,
        pack_root: Path | str = cfg.PACK_ROOT,
        n_workers: int = 4,
        restricted: RestrictedZones | None = None,
        ledger: RequisitionLedger | None = None,
        catalog: CrackCatalog | None = None,
    ):
        self.pack_root = str(pack_root)
        self.n_workers = n_workers
        self.store = PanelFeatureStore(pack_root)
        self.images = ArtifactImageStore(pack_root)
        self.restricted = restricted or RestrictedZones.load(pack_root)
        self.ledger = ledger or RequisitionLedger.load(pack_root)
        self.catalog = catalog or CrackCatalog.load(pack_root)
        # A persistent four-core pool is created lazily for the explicit
        # multi-process sharding path; the hot requisition path stays in
        # process so no pool spin-up cost is paid per ticket.
        self._pool: ProcessPoolExecutor | None = None

    @property
    def pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=self.n_workers)
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    # -- inference -------------------------------------------------------

    def infer_whole(self, query: np.ndarray) -> list:
        return match_panels(self.store, query, allowed_panels=None)

    def infer_sharded(self, query: np.ndarray) -> tuple[list, float]:
        """Split panels into ``n_workers`` logical shards and merge them.

        The shards are scored in process; each shard only gathers its own
        panels' descriptor blocks, which is the memory-saving behavior the
        desk is built for. Returns the whole-store match ordering and the
        worst single-object score gap of the merge.
        """
        whole_matches = self.infer_whole(query)
        whole_scores = {m.panel_id: m.score for m in whole_matches}
        parts = score_shards_inprocess(self.store, query, self.n_workers)
        merged = merge_shard_scores(parts)
        gap = score_gap(whole_scores, merged)
        ordered = sorted(
            whole_matches,
            key=lambda m: (-merged.get(m.panel_id, -np.inf), m.panel_id),
        )
        return ordered, gap

    def infer_sharded_multiprocess(self, query: np.ndarray) -> tuple[list, float]:
        """Same merge executed by real worker processes on a persistent pool."""
        whole_matches = self.infer_whole(query)
        whole_scores = {m.panel_id: m.score for m in whole_matches}
        shards = [
            shard_panel_ids(self.store, wid, self.n_workers)
            for wid in range(self.n_workers)
        ]
        parts = list(
            self.pool.map(
                _score_shard,
                [self.pack_root] * self.n_workers,
                shards,
                [np.ascontiguousarray(query, dtype=np.float32)] * self.n_workers,
            )
        )
        merged = merge_shard_scores(parts)
        gap = score_gap(whole_scores, merged)
        ordered = sorted(
            whole_matches,
            key=lambda m: (-merged.get(m.panel_id, -np.inf), m.panel_id),
        )
        return ordered, gap

    def _artifact_panels(self, scroll_id: int, scan: int) -> np.ndarray:
        cache = self.__dict__.setdefault("_panel_cache", {})
        key = (scroll_id, scan)
        panels = cache.get(key)
        if panels is None:
            panels = np.array(
                sorted(
                    pid
                    for pid, frame in self.store.frames.items()
                    if frame.scroll_id == scroll_id and frame.scan == scan
                ),
                dtype=np.int64,
            )
            cache[key] = panels
        return panels

    def infer_artifact_sharded(
        self, query: np.ndarray, scroll_id: int, scan: int
    ) -> tuple[list, float]:
        """Hot path: logical shards scoped to one artifact's pieces.

        The four shards are merged back like worker replies, then compared
        against a single scoped reference run so the returned gap measures
        the split-and-merge error on this one object. Work stays
        proportional to the artifact's panels, not the whole corpus.
        """
        scope = self._artifact_panels(scroll_id, scan)
        parts = score_shards_inprocess(
            self.store, query, self.n_workers, scope_panels=scope
        )
        merged = merge_shard_scores(parts)
        reference = {
            m.panel_id: m.score
            for m in match_scoped_panels(self.store, query, scope, skip_probe=True)
        }
        gap = score_gap(reference, merged)
        ordered = [
            PanelMatch(
                panel_id=pid,
                scroll_id=self.store.frames[pid].scroll_id,
                scan=self.store.frames[pid].scan,
                frame=self.store.frames[pid],
                score=score,
            )
            for pid, score in sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        return ordered, gap

    # -- requisition -----------------------------------------------------

    def requisition(
        self,
        *,
        crack_id: str,
        scroll_id: int,
        scan: int,
        entry: str,
        query: np.ndarray,
        drawn_local_xyxy: Box,
        use_shards: bool = True,
    ) -> RequisitionResult:
        if entry not in (cfg.ENTRY_FULL, cfg.ENTRY_ZOOM):
            raise ValueError(f"unknown entry {entry}")

        if use_shards:
            matches, gap = self.infer_artifact_sharded(query, scroll_id, scan)
            if gap >= cfg.SHARD_GAP:
                raise RuntimeError(
                    f"shard merge gap {gap:.6f} exceeds {cfg.SHARD_GAP}"
                )
        else:
            scope = self._artifact_panels(scroll_id, scan)
            matches = match_scoped_panels(self.store, query, scope, skip_probe=True)
            gap = 0.0

        if not matches:
            raise RequisitionDenied("matching model found no panel on the artifact")

        # The catalog carries the crack's true original-resolution canvas
        # box; every candidate is judged against that physical location.
        crack = self.catalog.get(crack_id)
        if crack.scroll_id != scroll_id:
            raise RequisitionDenied(
                f"crack {crack_id} does not belong to artifact {scroll_id}"
            )
        true_canvas_box = crack.xyxy
        candidates = build_candidates(
            matches, drawn_local_xyxy, canvas_crack_xyxy=true_canvas_box
        )

        # Restricted zones are the hard outer gate: they must reject a
        # requisition even when an older ticket already exists in the ledger.
        if all(
            self.restricted.is_restricted(scroll_id, c.crack_xyxy)
            for c in candidates
        ):
            raise RequisitionDenied(
                f"crack {crack_id} only matches restricted zones on scroll {scroll_id}"
            )

        # An already signed ticket under this scan is then handed back
        # unchanged; a newer crop frame can never silently replace it.
        if self.ledger.has(scan, crack_id):
            signed = self.ledger.get(scan, crack_id)
            tile = self.images.cut(scroll_id, scan, signed.tile_xyxy)
            return RequisitionResult(
                ticket=signed,
                tile=tile,
                candidates=tuple(candidates),
                denied=tuple(
                    c
                    for c in candidates
                    if self.restricted.is_restricted(scroll_id, c.crack_xyxy)
                ),
                shard_gap=gap,
            )

        unrestricted = [
            c for c in candidates
            if not self.restricted.is_restricted(scroll_id, c.crack_xyxy)
        ]
        coverers = [c for c in unrestricted if self._candidate_covers(c, c.crack_xyxy)]
        if coverers:
            winner = max(coverers, key=lambda c: (c.score, -c.panel_id))
            tile_box = tight_tile_within(winner.crack_xyxy, winner.claim_xyxy)
            denied = tuple(c for c in candidates if c not in coverers)
        else:
            # A crack straddling a panel boundary cannot fit one piece frame;
            # use the highest-scoring panel containing its center and shift
            # the tile inside that claim region.
            cx = (true_canvas_box[0] + true_canvas_box[2]) // 2
            cy = (true_canvas_box[1] + true_canvas_box[3]) // 2
            centerers = [
                c for c in unrestricted
                if c.claim_xyxy[0] <= cx < c.claim_xyxy[2]
                and c.claim_xyxy[1] <= cy < c.claim_xyxy[3]
            ]
            if not centerers:
                raise RequisitionDenied(
                    f"crack {crack_id} has no claimable panel on scroll {scroll_id}"
                )
            winner = max(centerers, key=lambda c: (c.score, -c.panel_id))
            tile_box = self._tile_inside(true_canvas_box, winner.claim_xyxy)
            denied = tuple(c for c in candidates if c not in centerers)

        crack_box = winner.crack_xyxy
        if not self._candidate_covers(winner, tile_box):
            raise RuntimeError("delivered tile falls outside the winning candidate region")
        if self.restricted.is_restricted(scroll_id, tile_box):
            raise RequisitionDenied("tightened tile intersects a restricted zone")

        tile = self.images.cut(scroll_id, scan, tile_box)
        ticket = RequisitionTicket(
            crack_id=crack_id,
            scroll_id=scroll_id,
            scan=scan,
            entry=entry,
            panel_id=winner.panel_id,
            crack_xyxy=crack_box,
            tile_xyxy=tile_box,
            score=winner.score,
        )
        self.ledger.record_and_persist(ticket, self.pack_root)
        return RequisitionResult(
            ticket=ticket,
            tile=tile,
            candidates=tuple(candidates),
            denied=denied,
            shard_gap=gap,
        )

    @staticmethod
    def _candidate_covers(candidate: CandidateRegion, box: Box) -> bool:
        cx0, cy0, cx1, cy1 = candidate.claim_xyxy
        x0, y0, x1, y1 = box
        return cx0 <= x0 and cy0 <= y0 and x1 <= cx1 and y1 <= cy1

    @staticmethod
    def _tile_inside(crack_box: Box, bounds: Box) -> Box:
        """128x128 tile centered on the crack but shifted inside ``bounds``."""
        x0, y0, x1, y1 = crack_box
        bx0, by0, bx1, by1 = bounds
        tx0 = (x0 + x1) // 2 - cfg.CROP_TILE // 2
        ty0 = (y0 + y1) // 2 - cfg.CROP_TILE // 2
        tx0 = max(bx0, min(tx0, bx1 - cfg.CROP_TILE))
        ty0 = max(by0, min(ty0, by1 - cfg.CROP_TILE))
        return (tx0, ty0, tx0 + cfg.CROP_TILE, ty0 + cfg.CROP_TILE)

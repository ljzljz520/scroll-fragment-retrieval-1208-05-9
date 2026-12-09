"""Crop attribution manifest: which physical crop belongs to which scroll.

A crop id is the *physical* identity of a local piece and never changes.
A new epoch may change its owner scroll, ordinal inside that scroll and the
coordinates at which it is displayed; the crop id stays stable so boards
signed under an old epoch can still claim the original physical piece.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

from .config import (
    EPOCH_V1,
    MANIFEST_FILENAME,
    N_CROPS_PER_SCROLL,
    N_CROPS,
    N_SCROLLS,
    PACK_ROOT,
)


@dataclass(frozen=True)
class CropRecord:
    crop_id: int
    scroll_id: int
    ord: int
    xyxy: tuple[int, int, int, int]
    tile: str


class Manifest:
    def __init__(self, epoch: int, crops: list[CropRecord]):
        self.epoch = epoch
        self.crops = crops
        self.by_crop = {c.crop_id: c for c in crops}
        # scroll_id -> ordered crop ids under this epoch's attribution
        self.by_scroll: dict[int, list[int]] = {s: [] for s in range(N_SCROLLS)}
        for c in crops:
            self.by_scroll[c.scroll_id].append(c.crop_id)
        for ids in self.by_scroll.values():
            ids.sort(key=lambda cid: self.by_crop[cid].ord)

    @classmethod
    def load(cls, epoch: int, pack_root: Path | str = PACK_ROOT) -> "Manifest":
        path = Path(pack_root) / MANIFEST_FILENAME.format(epoch=epoch)
        payload = json.loads(path.read_text())
        crops = [
            CropRecord(
                crop_id=item["crop_id"],
                scroll_id=item["scroll_id"],
                ord=item["ord"],
                xyxy=tuple(item["xyxy"]),
                tile=item["tile"],
            )
            for item in payload["crops"]
        ]
        return cls(int(payload["epoch"]), crops)

    def save(self, pack_root: Path | str = PACK_ROOT) -> Path:
        path = Path(pack_root) / MANIFEST_FILENAME.format(epoch=self.epoch)
        payload = {
            "epoch": self.epoch,
            "n_scrolls": N_SCROLLS,
            "crops": [asdict(c) for c in self.crops],
        }
        path.write_text(json.dumps(payload, separators=(",", ":")))
        return path

    def owner(self, crop_id: int) -> int:
        return self.by_crop[crop_id].scroll_id

    def crops_of(self, scroll_id: int) -> list[int]:
        return list(self.by_scroll[scroll_id])


def default_coordinates(scroll_id: int, ord: int, width: int = 4096, height: int = 512) -> tuple[int, int, int, int]:
    """V1 layout: a horizontal handscroll sliced into eight equal panels."""
    panel = width // N_CROPS_PER_SCROLL
    x0 = ord * panel
    return (x0, 0, x0 + panel, height)


def build_v1_manifest() -> Manifest:
    crops: list[CropRecord] = []
    for crop_id in range(N_CROPS):
        scroll_id, ord = divmod(crop_id, N_CROPS_PER_SCROLL)
        crops.append(
            CropRecord(
                crop_id=crop_id,
                scroll_id=scroll_id,
                ord=ord,
                xyxy=default_coordinates(scroll_id, ord),
                tile=f"tiles/crop_{crop_id:04d}.png",
            )
        )
    return Manifest(EPOCH_V1, crops)


def reattribute(v1: Manifest, moves: list[tuple[int, int]]) -> Manifest:
    """Build the corrected manifest.

    ``moves`` lists (donor_scroll, recipient_scroll) pairs. Each donor's
    highest-ordinal crop changes owner; on the recipient it is appended with
    a fresh ordinal and display coordinates. Everything else is copied
    verbatim so crop ids remain stable. All moves are snapshotted before any
    record changes, so crossed moves (A->B and B->A) cannot interfere.
    """
    planned: list[tuple[CropRecord, int]] = []
    for donor, recipient in moves:
        donor_crops = sorted(
            (c for c in v1.crops if c.scroll_id == donor), key=lambda c: c.ord
        )
        planned.append((donor_crops[-1], recipient))

    crops = [
        CropRecord(
            crop_id=c.crop_id,
            scroll_id=c.scroll_id,
            ord=c.ord,
            xyxy=tuple(c.xyxy),
            tile=c.tile,
        )
        for c in v1.crops
    ]
    by_id = {c.crop_id: c for c in crops}
    for moving, recipient in planned:
        recipient_crops = [c for c in crops if c.scroll_id == recipient]
        new_ord = max(c.ord for c in recipient_crops) + 1
        # Reframed panel on the recipient: append to the right of the scroll.
        x0 = 4096
        by_id[moving.crop_id] = CropRecord(
            crop_id=moving.crop_id,
            scroll_id=recipient,
            ord=new_ord,
            xyxy=(x0, 0, x0 + 512, 512),
            tile=moving.tile,
        )
    return Manifest(v1.epoch + 1, [by_id[cid] for cid in sorted(by_id)])

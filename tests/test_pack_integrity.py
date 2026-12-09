"""Frozen pack integrity: model, corpus dimensions and manifest invariants."""

import unittest
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from scroll_search.config import (
    D_PROJ,
    D_RAW,
    EPOCH_V1,
    EPOCH_V2,
    N_CORPUS_FEATURES,
    N_CROPS,
    N_CROPS_PER_SCROLL,
    N_LOCAL,
    N_SCROLLS,
    PACK_ROOT,
)
from scroll_search.manifest import Manifest
from scroll_search.model import FrozenModel
from scroll_search.store import CorpusStore


class PackIntegrityTest(unittest.TestCase):
    def test_frozen_model_projects_and_normalizes(self):
        model = FrozenModel.load(PACK_ROOT)
        self.assertEqual(model.projection.shape, (D_RAW, D_PROJ))
        raw = np.random.default_rng(0).normal(size=(5, D_RAW)).astype(np.float32)
        enc = model.encode(raw)
        self.assertEqual(enc.shape, (5, D_PROJ))
        norms = np.linalg.norm(enc, axis=1)
        np.testing.assert_allclose(norms, np.ones(5), atol=1e-6)

    def test_corpus_dimensions_and_mmap(self):
        store = CorpusStore(PACK_ROOT)
        self.assertEqual(store.features.shape, (N_CORPUS_FEATURES, D_PROJ))
        self.assertEqual(store.row_crop.shape, (N_CORPUS_FEATURES,))
        self.assertEqual(np.unique(store.row_crop).size, N_CROPS)
        # Every crop owns exactly N_LOCAL rows.
        counts = np.bincount(store.row_crop, minlength=N_CROPS)
        self.assertTrue(bool((counts == N_LOCAL).all()))

    def test_manifest_eight_crops_per_scroll_both_epochs(self):
        for epoch in (EPOCH_V1, EPOCH_V2):
            man = Manifest.load(epoch, PACK_ROOT)
            self.assertEqual(len(man.crops), N_CROPS)
            for scroll in range(N_SCROLLS):
                self.assertEqual(len(man.crops_of(scroll)), N_CROPS_PER_SCROLL)
            self.assertEqual(len(set(man.by_crop)), N_CROPS)

    def test_tile_files_present(self):
        man = Manifest.load(EPOCH_V1, PACK_ROOT)
        missing = [c.tile for c in man.crops if not (Path(PACK_ROOT) / c.tile).exists()]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

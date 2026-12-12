"""Opt-in grouped Bernoulli IS fits; never deduplicate matching paths."""

import numpy as np

from priorlens.core import seed_for
from priorlens.inference.provider import PosteriorProvider


class CountProvider(PosteriorProvider):
    """Reuse coefficient fits for identical logistic counts, not patient effects."""

    def __init__(self, model, settings, stream):
        super().__init__(model, settings)
        self.stream = stream
        self.hits = 0

    def fit(self, data, prior, seed=123, anchor=None):
        """Sort predictor-response pairs for caching without merging path selections."""
        # Patient identities are not part of the coefficient likelihood. Keep
        # preprocessing metadata, and never reuse this for patient-level targets.
        x = np.asarray(data["x"])
        y = np.asarray(data["y"])
        order = np.lexsort((y, x))
        canonical = dict(
            data, x=x[order].tolist(), y=y[order].tolist(), unit_ids=[f"row_{i}" for i in range(len(y))]
        )
        paired_seed = seed_for(
            self.stream, "lupus_count_fit", canonical["x"], canonical["y"], scheme="sha256_64_v2"
        )
        key = self.key(canonical, prior, paired_seed)
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
        # No anchor reweighting: this preset always fits a fresh prior/count
        # combination at fixed IS18 precision; the bounded LRU is per worker.
        return super().fit(canonical, prior, paired_seed)

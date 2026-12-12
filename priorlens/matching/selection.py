"""Selection rules for two-arm paths and signed grids of losses or risks."""

from dataclasses import dataclass

import numpy as np

from priorlens.core import DefinitionError, NumericalFailure


@dataclass(frozen=True)
class BidirectionalSelector:
    """Select a signed offset from the two arms of one complete path.

    A directional tie policy prioritizes its named arm before size.
    The symmetric rule prioritizes size and splits remaining ties.
    With an adequacy threshold, no qualifying row means unmatched;
    a nonfinite loss instead indicates numerical failure.
    """

    tie: str = "positive"
    delta: float | None = None
    secondary: str = "gap"

    def __call__(self, rows):
        if self.tie not in {"positive", "negative", "symmetric"}:
            raise DefinitionError("Tie rule must be positive, negative or symmetric")
        if not rows or any(not np.isfinite(r["loss"]) for r in rows):
            raise NumericalFailure("Incomplete/nonfinite directional objective array")
        if self.delta is not None and not 0 <= self.delta <= 1:
            raise DefinitionError("delta must lie in [0,1]")
        candidates = rows if self.delta is None else [r for r in rows if r["adequacy"] <= self.delta]
        if not candidates:
            return {
                "status": "unmatched",
                "signed_m": None,
                "selected_direction": None,
                "boundary_selected": False,
            }
        if self.secondary not in {"gap", "min_m"}:
            raise DefinitionError("Adequacy secondary rule must be gap or min_m")

        def key(r):
            objective = r["loss"] if self.delta is None else r["gap"] if self.secondary == "gap" else r["m"]
            if self.tie == "symmetric":
                return objective, r["m"]
            return objective, 0 if r["direction"] == self.tie else 1, r["m"]

        best = min(candidates, key=key)
        if self.tie == "symmetric" and any(
            key(r) == key(best) and r["direction"] != best["direction"] for r in candidates
        ):
            return {
                "status": "matched",
                "signed_m": 0,
                "selected_direction": "split",
                "selected_loss": best["loss"],
                "selected_adequacy": best.get("adequacy"),
                "boundary_selected": best["m"] == max(r["m"] for r in rows),
            }
        return {
            "status": "matched",
            "signed_m": best["m"] * (1 if best["direction"] == "positive" else -1),
            "selected_direction": best["direction"],
            "selected_loss": best["loss"],
            "selected_adequacy": best.get("adequacy"),
            "boundary_selected": best["m"] == max(r["m"] for r in rows),
        }


def signed_minimum(grid, gaps, axis=-1):
    """Choose a signed offset along the candidate axis of a finite loss array.

    Break exact ties by smallest absolute offset. If both signs remain,
    return zero even when zero is absent or is not itself a minimizer.
    The output has the shape of gaps with the candidate axis removed.

    Examples
    --------
    >>> int(signed_minimum([-3, 2], [0.1, 0.1]))
    2
    >>> int(signed_minimum([-2, 0, 2], [0.1, 0.3, 0.1]))
    0
    """
    m, gaps = np.asarray(grid), np.asarray(gaps)
    if m.ndim != 1 or not len(m) or gaps.shape[axis] != len(m) or not np.isfinite(gaps).all():
        raise ValueError("Expected finite risk gaps aligned with a nonempty candidate grid")
    gaps = np.moveaxis(gaps, axis, -1)
    winner = gaps == gaps.min(axis=-1, keepdims=True)
    magnitude = np.where(winner, np.abs(m), np.inf).min(axis=-1, keepdims=True)
    return np.sum(np.where(winner & (np.abs(m) == magnitude), m, 0), axis=-1)


def risk_index(grid, gaps, family="reimherr", axis=-1):
    """Index of the reported value when it exists on the grid (legacy API)."""
    if family not in {"reimherr", "wiesenfarth"}:
        raise ValueError("Unknown risk family")
    m = np.asarray(grid)
    match = m == np.asarray(signed_minimum(m, gaps, axis))[..., None]
    if not match.any(axis=-1).all():
        raise ValueError("Split tie reports zero off-grid; use signed_minimum")
    return match.argmax(axis=-1)

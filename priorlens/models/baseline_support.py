"""Resolve a support policy once, on named natural parameters of the baseline only."""

from copy import deepcopy
from math import isfinite
from numbers import Real

from priorlens.core import DefinitionError

REAL = (-1e6, 1e6)
POSITIVE = (1e-6, 1e6)
_KNOWN = {
    ("normal_known", "flat"): {"mu": REAL},
    ("normal_known", "jeffreys"): {"mu": REAL},
    ("poisson_gamma", "flat"): {"lambda": POSITIVE},
    ("poisson_gamma", "jeffreys"): {"lambda": POSITIVE},
    ("nig", "jeffreys"): {"mu": REAL, "sigma2": POSITIVE},
    ("nig", "flat_mu_ig"): {"mu": REAL},  # its inverse-Gamma variance prior is proper
}


class BoxBaseline(dict):
    """Internal effective prior. Bounds participate in fit/cache fingerprints."""


def resolve_baseline(
    model, baseline, option, methods, *, lin_knn=False, clarke_knn=False, clarke_variant="full"
):
    """Return the effective baseline and its audit record for the entire grid.

    Only recognized improper built-in baselines receive automatic support
    bounds. This resolves a model
    choice, not a posterior propriety or finite-moment certificate.
    """
    original = deepcopy(baseline)
    record = dict(applied=False, original_baseline=original, parameters={})
    if option is not False and option != "auto" and not isinstance(option, dict):
        raise DefinitionError("baseline_truncation must be 'auto', false, or a mapping of parameter bounds")
    if option is False:
        return baseline, dict(record, reason="disabled")
    family = (baseline or {}).get("family")
    defaults = _KNOWN.get((model, family), {}) if model is not None and isinstance(family, str) else {}
    if isinstance(option, dict) and (not option or set(option) - defaults.keys()):
        raise DefinitionError(
            "Only named parameters of a known improper built-in baseline can have baseline_truncation overrides"
        )
    if not defaults or set(methods) == {"curvature"}:
        return baseline, dict(
            record,
            reason="baseline_not_used" if set(methods) == {"curvature"} else "not_a_known_improper_baseline",
        )
    unsupported = set(methods) & {"lin", "clarke"}
    if lin_knn:
        unsupported.discard("lin")  # Uses the actual bounded posterior provider.
    if clarke_knn:
        unsupported.discard("clarke")
    if unsupported:
        advice = []
        if "lin" in unsupported:
            advice.append('For Lin, use lin_estimator="knn" to keep the bounded baseline.')
        if "clarke" in unsupported:
            if clarke_variant == "full":
                advice.append(
                    'For full-KL Clarke, use clarke_estimator="knn" to keep the bounded baseline. '
                    "Start with a small positive candidate grid: Clarke enumerates multisets."
                )
            else:
                advice.append(
                    f'Clarke variant "{clarke_variant}" has no bounded-baseline estimator; '
                    "the kNN alternative estimates full KL only."
                )
        advice.append(
            "For analytic KL, specify a supported proper conjugate baseline, or explicitly set "
            "baseline_truncation=False to use the original improper baseline with an admissible candidate grid."
        )
        raise DefinitionError(
            f"Unsupported baseline truncation combination: {model}/{family} with {sorted(unsupported)}. "
            "The analytic formulas do not apply to the bounded baseline. " + " ".join(advice)
        )
    bounds = {}
    for name, default in defaults.items():
        supplied = isinstance(option, dict) and name in option
        pair = option[name] if supplied else default
        try:
            if (
                not isinstance(pair, (tuple, list))
                or len(pair) != 2
                or any(isinstance(v, bool) or not isinstance(v, (Real, str)) for v in pair)
            ):
                raise ValueError
            # YAML may load scientific notation as text.
            lo, hi = map(float, pair)
            if not lo < hi or not isfinite(hi - lo) or (default == POSITIVE and lo <= 0):
                raise ValueError
        except (ValueError, OverflowError):
            raise DefinitionError(f"Invalid natural-scale bounds for {name}: {pair!r}")
        bounds[name] = [lo, hi]
        record["parameters"][name] = dict(
            bounds=bounds[name], scale="natural", source="user" if supplied else "default"
        )
    record.update(
        applied=True,
        reason="known_improper_baseline",
        methods=[m for m in methods if m != "curvature"],
        effective_law="original kernel restricted and normalized",
    )
    return BoxBaseline(baseline, _support_box=bounds), record

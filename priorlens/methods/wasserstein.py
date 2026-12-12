"""Jones EPSS on two arms of target-predictive augmentation.

matching.paths generates the additions. matching.bidirectional compares
the resulting posteriors using matching.losses.Wasserstein and applies
the directional tie rule separately on each path.
"""

from priorlens.matching.bidirectional import matching
from priorlens.matching.losses import Wasserstein
from priorlens.presets import SCALAR


def _rule(impl):
    return "jones_source_faithful" if impl.name in SCALAR else "jones_source_adaptation_v2"


def _settings(provider, rule, reps):
    from priorlens.methods.registry import resolve_method

    s = provider.settings
    spec = resolve_method(
        dict(
            preset=rule,
            paths=reps,
            posterior_draws=s["posterior_draws"],
            projections=s.get("projections", Wasserstein.projections),
            projection_rule=Wasserstein.projection_rule,
            quantile_grid_size=s.get("jones_quantiles", 2000),
        )
    )
    return spec


def _output(output, detail):
    result, curve, paths = output
    if detail:
        for row in paths:
            m = row["signed_m"]
            detail.path(row["path"], m, abs(m), row["selected_direction"], row["selected_loss"])
        if detail.candidates:
            for row in curve:
                m = row["m"] if row["direction"] == "positive" else -row["m"]
                detail.candidate(row["path"], m, row["direction"], row["loss"])
    return {"epss": result["epss"]}


def estimate_targets(impl, data, info, baseline, targets, grid, reps, seed, provider, writers):
    """Compare targets on the same predictive paths, selecting sizes separately.

    Generate predictions from full parameter draws, not from a separate
    marginal fit per target. Return the rule label and summaries in
    the caller's target order.
    """
    rule = _rule(impl)
    spec = _settings(provider, rule, reps)
    outputs = matching(
        impl,
        data,
        info,
        baseline,
        targets[0],
        spec,
        grid,
        provider,
        seed,
        bank=(
            provider.predictive_bank(data, info, grid, reps) if hasattr(provider, "predictive_bank") else None
        ),
        other_targets=targets[1:],
    )
    return rule, [_output(out, w) for out, w in zip(outputs, writers)]


def estimate(impl, data, info, baseline, target, grid, reps, seed, provider, detail=None):
    """Match observed-data posteriors by two-arm predictive augmentation.

    Draw one full parameter vector from the target posterior per path.
    Conditional on it, generate fresh additions independently for each
    size and arm. Unlike Lin, do not reuse shorter prefixes. Both sides
    retain all observations.

    Positive m adds to the baseline; negative m adds to the target.
    Use scalar W2 or joint sliced W2. Choose the smallest minimizing size
    within each arm, then prefer the positive arm on equal minima.
    Return the rule name and mean signed selection, not the minimizer
    of a mean distance curve.
    """
    rule = _rule(impl)
    bank = provider.predictive_bank(data, info, grid, reps) if hasattr(provider, "predictive_bank") else None
    spec = _settings(provider, rule, reps)
    result = _output(
        matching(impl, data, info, baseline, target, spec, grid, provider, seed, bank=bank), detail
    )
    return rule, result


def run_manifest(model, data, info, base, target, method, grid, provider, seed):
    """Run the resolved Jones preset with the manifest's numerical settings."""
    return matching(model, data, info, base, target, method, grid, provider, seed)

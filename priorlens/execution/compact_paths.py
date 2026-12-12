"""Admissibility and data paths shared across compact prior-grid cells."""

import numpy as np

from priorlens.core import DefinitionError, InadmissiblePosterior, UndefinedMoment
from priorlens.matching.moments import check_target_moments
from priorlens.matching.path_policy import PathPolicy
from priorlens.models.builtin import BuiltinModel


def admissible_grid(
    key, grid, *, automatic, model, data, baseline, interests, targets, moment, invalid_path_policy=None
):
    """Check each target's candidate grid before sharing paths.

    For a joint target, every coordinate must meet the moment conditions.
    For separate targets, never silently take the intersection: doing so
    could change a marginal estimate just by requesting another target.
    If the defaults differ, use separate calls or an explicit common grid.
    """
    if key not in {"coverage", "lin", "moment"}:
        return grid
    n = len(data["y"])
    varying_baseline = key == "moment" and moment["preset"] == "reimherr_project_bootstrap_v2"
    priors = [baseline, *interests] if key == "coverage" else [baseline] if varying_baseline else interests
    if (
        key == "coverage"
        and automatic
        and invalid_path_policy != "redraw_whole_path"
        and isinstance(model, BuiltinModel)
        and model.name == "nig"
        and any(p["family"] == "jeffreys" for p in priors)
    ):
        # Without replacement, a nonempty subset can be constant exactly when
        # its size is at most the largest multiplicity. Check full and empty
        # samples separately so an invalid full posterior still raises.
        _, counts = np.unique(data["y"], return_counts=True)
        grid = grid[(grid == 0) | (grid == n) | (n - grid > counts.max(initial=0))]
    grids = [
        _target_grid(key, grid, automatic, model, data, n, varying_baseline, priors, target, moment)
        for target in targets
    ]
    if any(not np.array_equal(g, grids[0]) for g in grids[1:]):

        def describe(g):
            return f"{g[0]}:{g[-1]}" if np.all(np.diff(g) == 1) else str(g.tolist())

        choices = "; ".join(f"{t.id}={describe(g)}" for t, g in zip(targets, grids))
        raise DefinitionError(
            f"Targets have different automatic candidate grids for {key}: {choices}. "
            "Use separate calls or specify explicit candidates admissible for every target."
        )
    return grids[0]


def _target_grid(key, grid, automatic, model, data, n, varying_baseline, priors, target, moment):
    """Check one target, including all its coordinates if it is joint."""
    accepted = []
    for m in grid:
        size = n + int(m) if varying_baseline else n - int(m)
        if size < 0:
            raise DefinitionError(f"Candidate m={m} requests a negative data size")
        try:
            for prior in priors:
                if callable(getattr(model, "check_candidate_size", None)):
                    if model.check_candidate_size(size, prior) is not None:
                        raise DefinitionError(
                            "check_candidate_size must return None or raise on an impossible size"
                        )
                if size == 0:
                    if target.focal_unit_id:
                        raise InadmissiblePosterior("Cannot remove a required focal unit")
                    check = getattr(model, "check_posterior_admissibility", None)
                    if not callable(check) or not (
                        type(model) is BuiltinModel or getattr(model, "supports_empty_data", False)
                    ):
                        raise InadmissiblePosterior(
                            "Empty data require a capable adapter (supports_empty_data and a propriety check)"
                        )
                    check(model.subset(data, []), prior)
                elif size == 1 and isinstance(model, BuiltinModel) and model.name == "nig":
                    model.check_posterior_admissibility(model.subset(data, [0]), prior)
                if key == "moment" and isinstance(model, BuiltinModel):
                    check_target_moments(
                        model,
                        data,
                        prior,
                        target,
                        2 if moment["risk"] == "posterior_mse" else 1,
                        sample_size=size,
                    )
                elif key == "moment" and size == 0:
                    check_target_moments(
                        model,
                        model.subset(data, []),
                        prior,
                        target,
                        2 if moment["risk"] == "posterior_mse" else 1,
                    )
        except (InadmissiblePosterior, UndefinedMoment):
            if not automatic or m == 0:
                raise
            continue
        accepted.append(m)
    return np.asarray(accepted)


def prepare_paths(
    key,
    model,
    impl,
    data,
    baseline,
    interests,
    group,
    moment,
    grid,
    n,
    reps,
    seed,
    invalid_path_policy,
    max_path_redraws,
    bootstrap_orders,
    audit,
):
    """Prepare paths once per method, before visiting the individual prior locations.

    Return (deletion permutations, admissibility gate). CP uses the same
    retained subset in both arms; nested moment sampling uses the gate's
    risk bank. Unused components are None. A configured whole-path redraw
    replaces the sequence for every affected candidate and prior together.
    """
    orders = gate = None
    if key in {"coverage", "moment"}:
        redraw_baseline = key == "moment" and moment.get("risk_invalid_policy") == "redraw_baseline_proper"
        policy = invalid_path_policy or (
            "redraw_whole_path"
            if redraw_baseline
            or (key == "moment" and model == "gaussian_scale" and moment["sampling"] == "bootstrap")
            else "error"
        )
        if key == "coverage":
            priors = [baseline, *interests]
            req = {n - int(k): priors for k in grid}
            empirical = True
            if callable(getattr(impl, "check_posterior_admissibility", None)):
                for p in priors:
                    impl.check_posterior_admissibility(data, p)
        else:
            rh = moment["preset"] == "reimherr_project_bootstrap_v2"
            req = {(n + int(m) if rh else n - int(m)): ([baseline] if rh else interests) for m in grid}
            req[n] = [*req[n], *(interests if rh else [baseline])]
            empirical = moment["sampling"] == "bootstrap"
            # Preserve the conditional NIG bootstrap stream unless the caller
            # explicitly requests the unconditional path law.
            if policy == "error":
                moment.pop("risk_invalid_policy", None)
        audit_row = audit["path_admissibility"][key] = {}
        gate = PathPolicy(impl, data, req, policy, max_path_redraws, audit_row, empirical)
        if key == "moment":
            audit_row["bootstrap_stream"] = "nested" if bootstrap_orders is None else "supplied_orders"
            if bootstrap_orders is not None:
                gate.set_bootstrap_orders(bootstrap_orders, reps, n, max(req))
            for count, priors in req.items():
                for p in priors:
                    order = 2 if moment["risk"] == "posterior_mse" else 1
                    for t in group:
                        if isinstance(impl, BuiltinModel):
                            check_target_moments(impl, data, p, t, order, sample_size=count)
                        elif count == 0:
                            check_target_moments(impl, impl.subset(data, []), p, t, order)
        if key == "coverage":
            orders = gate.permutations(n, reps, seed)
    return orders, gate

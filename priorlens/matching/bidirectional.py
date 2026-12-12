"""Shared two-arm path evaluation and pathwise signed selection for CP and Jones."""

from collections import OrderedDict

import numpy as np

from priorlens.core import DefinitionError, digest, sampling_data, seed_for
from priorlens.matching.losses import Coverage, Wasserstein
from priorlens.matching.moments import check_target_moments
from priorlens.matching.paths import build_paths
from priorlens.matching.selection import BidirectionalSelector


def matching(model, data, info, base, target, method, grid, provider, seed, bank=None, *, other_targets=()):
    """Score the two arms on a supplied or generated path bank, then select within each path.

    Used by Jones and manifest CP; the compact CP entry has its own paired-deletion
    evaluator.
    """
    from priorlens.matching.focal import validate_focal

    targets = (target, *other_targets)
    if other_targets and (
        method["name"] != "jones"
        or any(t.focal_unit_id for t in targets)
        or len({t.id for t in targets}) != len(targets)
    ):
        raise DefinitionError("Grouped matching needs distinct population Jones targets")
    focal = validate_focal(model, data, target, method)
    p0, q0 = provider.fit(data, info, seed), provider.fit(data, base, seed)
    if bank is None:
        if hasattr(model, "check_posterior_admissibility"):

            def check(current):
                for prior in (info, base):
                    model.check_posterior_admissibility(current, prior)

        else:
            check = None
        bank = build_paths(
            model,
            data,
            p0,
            q0,
            grid,
            method["scheme"],
            method.get("paths", 8),
            np.random.default_rng(method.get("cp_path_seed", seed)),
            target.focal_unit_id,
            source_seed=(
                method.get("jones_path_seed", seed)
                if method["name"] == "jones" and method["scheme"] == "source_factorized"
                else None
            ),
            admissibility_check=check,
            invalid_path_policy=method.get("invalid_path_policy", "error"),
            max_path_redraws=method.get("max_path_redraws", 1000),
        )
    if focal:
        for candidate in bank.candidates:
            focal.check(candidate["positive_data"])
            focal.check(candidate["negative_data"])
    compare = (
        Wasserstein(
            grid_size=method.get("quantile_grid_size", 2000),
            projections=method.get("projections", Wasserstein.projections),
            projection_rule=method.get("projection_rule", Wasserstein.projection_rule),
            squared=method.get("squared", False),
            seed=method.get("projection_seed", 20260312),
            integration_rule=method.get("integration_rule", "quantile"),
        )
        if method["name"] == "jones"
        else Coverage(
            tuple(method.get("alphas", [0.05])),
            method.get("region", "equal_tail"),
            method.get("gap_weight", 1.0),
            method.get("alpha_weights"),
            method.get("quantile_rule", "weighted_cdf"),
            method.get("loss_family", "historical"),
            method.get("cap_nominal", False),
            method.get("cache_regions", False),
        )
    )
    selector = BidirectionalSelector(method["tie"], method.get("delta"), method.get("secondary", "gap"))
    draws = method.get("posterior_draws", 1024)
    measures = OrderedDict()

    def measure(post, target):
        if method["name"] == "jones":
            check_target_moments(model, post.data, post.prior, target, 2)
        key = digest([sampling_data(post.data), post.prior, post.engine, target.id])
        if provider.settings.get("grouped_logistic_is18"):
            key = (key, post.accuracy["seed"])
        if key not in measures:
            measures[key] = post.target(target, draws, seed_for(seed, "target", key))
        elif provider.settings.get("school_engine") == "batched":
            measures.move_to_end(key)
        if provider.settings.get("school_engine") == "batched":
            while len(measures) > provider.settings.get("school_cache_size", 256):
                measures.popitem(last=False)
        if provider.settings.get("grouped_logistic_is18") or provider.settings.get("bounded_scale_measures"):
            measures.move_to_end(key)
            while len(measures) > 8:
                measures.popitem(last=False)
        return measures[key]

    rows_by_target = [[] for _ in targets]
    path_posts, active_path = {}, None
    for candidate in bank.candidates:
        m, path = candidate["m"], candidate["path"]
        deletion = method["scheme"].endswith("deletion")
        if provider.settings.get("school_engine") == "batched" and path != active_path:
            active_path, path_posts = path, {}
            path_candidates = [r for r in bank.candidates if r["path"] == path]
            for direction in ["positive", "negative"]:
                selected_prior = info if (direction == "positive") == deletion else base
                anchor = p0 if selected_prior is info else q0
                posts = provider.fit_many(
                    [r[direction + "_data"] for r in path_candidates],
                    selected_prior,
                    [seed_for(seed, "fit", path, direction, r["m"]) for r in path_candidates],
                    anchor,
                )
                path_posts.update({(direction, r["m"]): post for r, post in zip(path_candidates, posts)})
        for direction in ["positive", "negative"]:
            selected_prior = info if (direction == "positive") == deletion else base
            anchor = p0 if selected_prior is info else q0
            current = candidate[direction + "_data"]
            try:
                if m == 0 and provider.settings.get("grouped_logistic_is18") and not deletion:
                    post = anchor  # no augmentation: reuse the actual full-data IS cloud
                else:
                    post = (
                        path_posts[(direction, m)]
                        if path_posts
                        else provider.fit(
                            current, selected_prior, seed_for(seed, "fit", path, direction, m), anchor
                        )
                    )
                fixed = q0 if selected_prior is info else p0
                for t, rows in zip(targets, rows_by_target):
                    a, b = measure(fixed, t), measure(post, t)
                    components = compare(a, b)
                    rows.append({"path": path, "m": m, "direction": direction, **components})
            except Exception as error:
                error.context = {"path": path, "m": m, "direction": direction}
                raise
    outputs = [_matching_summary(rows, selector, method, bank, focal) for rows in rows_by_target]
    return outputs if other_targets else outputs[0]


def _matching_summary(rows, selector, method, bank, focal):
    by_path = {}
    for row in rows:
        by_path.setdefault(row["path"], []).append(row)
    selected = [{"path": path, **selector(by_path[path])} for path in sorted(by_path)]
    matched = [r["signed_m"] for r in selected if r["status"] == "matched"]
    result = {
        "epss": float(np.mean(matched)) if matched else None,
        "epss_meaning": (
            "conditional_on_matched" if method.get("delta") is not None else "mean_pathwise_signed_m"
        ),
        "match_rate": len(matched) / len(selected),
        "unmatched_rate": 1 - len(matched) / len(selected),
        "numerical_failure_rate": 0.0,
        "boundary_rate": np.mean([r["boundary_selected"] for r in selected]),
        "path_checksum": bank.checksum,
        "source_checksum": bank.source_checksum,
        "path_diagnostics": bank.diagnostics,
        "status": "matched" if matched else "unmatched",
        "n_paths": len(selected),
    }
    if focal:
        result["focal_design"] = focal.audit()
    return result, rows, selected

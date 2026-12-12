"""Clarke KL matching over empirical multisets drawn with replacement.

EmpiricalSearch prepares the analytic search. knn_cell estimates KL via
matching.neighbors. The manifest entry also supports region-based KL.
"""

from itertools import combinations_with_replacement
from math import comb

import numpy as np
from scipy.special import digamma, gammaln, ndtri

from priorlens.core import DefinitionError, InadmissiblePosterior, NumericalFailure, seed_for
from priorlens.matching.losses import kl

VARIANTS = ("full", "baseline_only", "each_own")


class EmpiricalSearch:
    """Reusable sufficient statistics. Splitting a multiset preserves every possible sum."""

    def __init__(self, y, grid, model, *, budget=100000):
        self.support = np.unique(y)
        self.grid = np.asarray(grid)
        if (
            not len(self.support)
            or not np.isfinite(self.support).all()
            or self.grid.ndim != 1
            or not len(self.grid)
            or self.grid.dtype.kind not in "iu"
            or self.grid[0] < 1
            or np.any(np.diff(self.grid.astype(float)) <= 0)
        ):
            raise ValueError("Clarke needs finite observed data and increasing positive integer sizes")
        self.model = model
        self.banks = {0: np.zeros(1)}
        if model == "normal_known":
            for k in sorted({int(j) for m in self.grid for j in (m // 2, m - m // 2)} - {0}):
                count = comb(len(self.support) + k - 1, k)
                if count > budget or k > 1024:
                    raise ValueError("Gaussian Clarke half-multiset search exceeds its budget")
                self.banks[k] = np.unique(
                    np.fromiter(
                        (sum(x) for x in combinations_with_replacement(self.support, k)), float, count=count
                    )
                )
        elif model == "poisson_gamma":
            if np.any(self.support < 0) or np.any(self.support != np.floor(self.support)):
                raise ValueError("Poisson data must be nonnegative integer counts")
            sums = np.zeros(1)
            for k in range(1, int(self.grid[-1]) + 1):
                if sums.size * len(self.support) > budget or k > budget:
                    raise ValueError("Poisson Clarke sum search exceeds its budget")
                sums = np.unique((sums[:, None] + self.support).ravel())
                if k in self.grid:
                    self.banks[k] = sums
        else:
            raise ValueError("Analytic Clarke matching requires normal_known or poisson_gamma")

    def _nearest(self, m, desired):
        a, b = self.banks[m // 2], self.banks[m - m // 2]
        # For each left half sum only the two bracketing right sums can win.
        keys, rev = np.unique(desired, return_inverse=True)
        best = []
        for key in keys:
            j = np.searchsorted(b, key - a)
            cand = np.concatenate((a + b[np.maximum(j - 1, 0)], a + b[np.minimum(j, len(b) - 1)]))
            dist = abs(cand - key)
            best.append(np.min(cand[dist == dist.min()]))
        return np.asarray(best)[rev]

    def evaluate(self, priors, baseline, *, variant="full", alpha=0.05, sigma=1.0):
        """Minimize KL over attainable multiset sums for each size and prior.

        The baseline posterior is the first KL argument; the target prior
        is the second. Return minimum losses and corresponding sufficient
        sums, both indexed by (candidate size, target prior).
        """
        if variant not in VARIANTS or not isinstance(alpha, (float, int)) or not 0 < alpha < 1:
            raise ValueError("Unknown Clarke variant or invalid excluded HDR probability")
        fam = baseline["family"]
        gaussian = self.model == "normal_known"
        if gaussian:
            if fam not in {"normal", "flat", "jeffreys"} or any(p["family"] != "normal" for p in priors):
                raise ValueError("Gaussian Clarke requires a normal target and a flat or normal baseline")
            mu = np.array([p["mean"] for p in priors])
            sd = np.array([p["sd"] for p in priors])
            w = (sigma / baseline["sd"]) ** 2 if fam == "normal" else 0.0
            offset = w * baseline.get("mean", 0.0)
            z = -ndtri(alpha / 2)
            central_var = 1 - 2 * z * np.exp(-z * z / 2) / (np.sqrt(2 * np.pi) * (1 - alpha))
        else:
            if (
                variant != "full"
                or fam not in {"gamma", "jeffreys", "flat"}
                or any(p["family"] != "gamma" for p in priors)
            ):
                raise ValueError(
                    "Poisson Clarke supports full KL with a Gamma target; use Gaussian for truncated modes"
                )
            a0, b0 = (
                (baseline["shape"], baseline["rate"])
                if fam == "gamma"
                else (0.5 if fam == "jeffreys" else 1.0, 0.0)
            )
            a = np.array([p["shape"] for p in priors])
            b = np.array([p["rate"] for p in priors])
        losses, stats = [], []
        for m in self.grid:
            if gaussian:
                s = self._nearest(m, (m + w) * mu - offset)
                delta = (s + offset) / (m + w) - mu
                sp = sigma / np.sqrt(m + w)
                ratio = (sp / sd) ** 2
                loss = (
                    np.log(sd / sp)
                    + 0.5 * (delta / sd) ** 2
                    + 0.5 * (ratio - 1) * (1 if variant == "full" else central_var)
                )
                if variant == "baseline_only":
                    loss -= np.log1p(-alpha)
                if variant == "each_own":
                    extent, width = abs(delta) + z * sp, z * sd
                    finite = extent <= width + 16 * np.finfo(float).eps * np.maximum(extent, width)
            else:
                bank = self.banks[m]
                ap, bp = bank[:, None] + a0, m + b0
                kl = (
                    (ap - a) * digamma(ap)
                    - gammaln(ap)
                    + gammaln(a)
                    + a * np.log(bp / b)
                    + ap * (b - bp) / bp
                )
                ix = np.argmin(kl, axis=0)
                s, loss = bank[ix], kl[ix, np.arange(len(priors))]
            # The finite both-truncated formula applies ONLY under containment.
            checked = loss[finite] if variant == "each_own" else loss
            if not np.isfinite(loss).all() or (checked < -1e-8).any():
                raise ArithmeticError("Invalid analytic Clarke KL (not an all-infinite support mismatch)")
            loss = np.maximum(loss, 0)
            if variant == "each_own":
                loss = np.where(finite, loss, np.inf)
            losses.append(loss)
            stats.append(s)
        return np.asarray(losses), np.asarray(stats)

    def select_curve(self, losses, sums):
        """Choose the smallest minimizing size per prior on an increasing grid.

        An all-infinite column gets status all_infinite_kl and NaN EPSS,
        not an estimate at the largest candidate.
        """
        ix = np.argmin(losses, axis=0)  # sorted m: smallest m on an exact tie
        col = np.arange(losses.shape[1])
        best = losses[ix, col]
        ok = np.isfinite(best)
        return dict(
            epss=np.where(ok, self.grid[ix], np.nan),
            min_kl=best,
            best_sum=np.where(ok, sums[ix, col], np.nan),
            status=np.where(ok, "ok", "all_infinite_kl"),
        )

    def select(self, priors, baseline, **options):
        """Evaluate the multiset search and return one selection per target prior."""
        return self.select_curve(*self.evaluate(priors, baseline, **options))


def empirical_kl_cell(
    model, data, prior, baseline, target, grid, variant, alpha=0.05, *, prepared=None, budget=100000
):
    """Compare a scalar target prior with empirical baseline posteriors.

    Each candidate is a positive sample size. Rows may repeat: finding
    the best multiset with replacement is not subsampling or averaging
    over bootstrap paths. Return the summary, candidate curve and an
    empty list of pathwise selections.
    """
    if (
        target.dimension != 1
        or target.coordinates[0].variable != model.variables[0]
        or target.coordinates[0].transform != "identity"
        or target.focal_unit_id
    ):
        raise ValueError(
            "Analytic Clarke matching requires the natural scalar parameter, optionally linearly scaled"
        )
    search = prepared or EmpiricalSearch(data["y"], grid, model.name, budget=budget)
    loss, sums = search.evaluate(
        [prior], baseline, variant=variant, alpha=alpha, sigma=model.options.get("sigma", 1.0)
    )
    result = {k: v[0] for k, v in search.select_curve(loss, sums).items()}
    rows = [
        dict(
            m=int(m),
            loss=float(d),
            best_sum=float(s) if np.isfinite(d) else None,
            status="ok" if np.isfinite(d) else "all_infinite_kl",
        )
        for m, d, s in zip(grid, loss[:, 0], sums[:, 0])
    ]
    return result, rows, []


def knn_workload(n, grid, locations, limit):
    """Reject an infeasible exhaustive search before fitting even the target prior."""
    import warnings

    count = sum(comb(n + int(m) - 1, int(m)) for m in grid)
    total = count * locations
    if total > limit:
        raise ValueError(
            f"Exhaustive Clarke kNN needs {total} baseline fits across locations, above "
            f"clarke_max_fits={limit}; reduce the candidate grid or explicitly raise the limit"
        )
    warnings.warn(
        f"Clarke kNN enumerates {count} observed-row multisets per prior setting "
        f"({total} baseline fits); nonconjugate fits can be very time consuming.",
        UserWarning,
        stacklevel=2,
    )
    return count


def knn_cell(provider, data, prior, baseline, target, grid, seed, budget, k):
    """Full KL: candidate baseline posterior P versus the proper, unupdated target prior Q."""
    from priorlens.core import InadmissiblePosterior, seed_for
    from priorlens.matching.neighbors import KNNReference, target_cloud
    from priorlens.models.baseline_support import BoxBaseline

    model = provider.model

    def points(d, p, kind, *tag):
        stamp = seed_for(seed, "clarke_knn", kind, *tag)
        post = provider.fit(d, p, stamp % (2**32 - 1))
        result = target_cloud(post, target, budget, np.random.default_rng(seed_for(stamp, "draws")))
        provider.cache.clear()
        return result

    q = points(model.subset(data, []), prior, "prior")
    curve = []
    for size in grid:
        best, indices, omitted = np.inf, None, 0
        for ix in combinations_with_replacement(range(len(data["y"])), int(size)):
            try:
                p = points(model.subset(data, ix, auxiliary=True), baseline, "baseline", list(ix))
            except InadmissiblePosterior:
                if isinstance(baseline, BoxBaseline):
                    raise  # A bounded sampler limitation does not establish impropriety.
                omitted += 1
                continue
            loss = KNNReference(p, k).divergence(q)
            if loss < best:
                best, indices = loss, ix
        curve.append(dict(m=int(size), loss=best, best_indices=indices, excluded_improper=omitted))
    winner = min(curve, key=lambda row: (row["loss"], row["m"]))
    if winner["best_indices"] is None:
        raise InadmissiblePosterior("No admissible baseline multiset for Clarke kNN")
    return (
        dict(
            epss=winner["m"],
            min_kl=winner["loss"],
            status="ok",
            best_indices=winner["best_indices"],
            excluded_improper=sum(row["excluded_improper"] for row in curve),
        ),
        curve,
        [],
    )


def validate_clarke_settings(method):
    """Check the Clarke search mode and numerical controls before fitting."""
    regions = method.get("region", "hdr")
    regions = list(regions.values()) if isinstance(regions, dict) else [regions]
    if not regions or any(r not in {"hdr", "central"} for r in regions):
        raise DefinitionError("Clarke truncation region must be hdr or central")
    if "region" in method and not method.get("truncated", False):
        raise DefinitionError("A Clarke region requires truncated: true")
    if method.get("preset") == "clarke_central_tkl_v2" and (
        not method.get("truncated") or any(r != "central" for r in regions)
    ):
        raise DefinitionError("clarke_central_tkl_v2 must retain central truncation")
    if method.get("truncated", False):
        alpha = method.get("alpha", 0.05)
        if not np.isscalar(alpha) or not np.isfinite(alpha) or not 0 < alpha < 1:
            raise DefinitionError("Clarke alpha must lie in (0,1)")
    if method.get("density_engine", "exact_density") not in {"exact_density", "kde"}:
        raise DefinitionError("Unknown Clarke density engine")
    if "central" in regions:
        from priorlens.matching.central_tkl import validate_controls

        validate_controls(
            method.get("central_tkl_orders", (16, 32, 64, 128, 256, 512)),
            method.get("central_tkl_tolerance", 1e-6),
        )
        if method.get("quantile_rule", "weighted_cdf") not in {"weighted_cdf", "numpy_linear"}:
            raise DefinitionError("Unknown central TKL quantile rule")
    elif {"central_tkl_orders", "central_tkl_tolerance"} & method.keys():
        raise DefinitionError("central_tkl controls require a central truncation region")


def clarke(model, data, info, base, target, method, grid, provider, seed):
    """Evaluate a resolved Clarke manifest on empirical multisets with replacement.

    Record excluded improper candidates separately from numerical failures; return
    summary, candidate rows and path records.
    """
    if method.get("preset") == "clarke_empirical_exact":
        result, rows, paths = empirical_kl_cell(
            model,
            data,
            info,
            base,
            target,
            grid,
            method["clarke_variant"],
            method.get("alpha", 0.05),
            budget=method.get("max_candidates", 100000),
        )
        result["clarke_status"] = result["status"]
        result["status"] = "matched" if result["clarke_status"] == "ok" else "unmatched"
        return result, rows, paths
    from priorlens.matching.focal import PROTOCOL, validate_focal

    focal = validate_focal(model, data, target, method)
    if focal and method.get("focal_protocol") != PROTOCOL:
        raise DefinitionError("Conditional Clarke requires explicit focal_protocol")
    validate_clarke_settings(method)
    n = len(data["y"])
    pool = focal.pool if focal else np.arange(n)
    budget = method.get("max_candidates", 100000)
    expected = sum((comb(len(pool) + int(m) - 1, int(m)) if len(pool) else 0) if m else 1 for m in grid)
    if expected > budget:
        raise DefinitionError(f"Clarke requires {expected} candidates, exceeding explicit budget {budget}")
    empty = focal.anchor if focal else model.subset(data, [])
    p_info = provider.fit(empty, info, seed).target(target, method.get("posterior_draws", 2048), seed)
    rows, candidate_id = [], 0
    totals = {"enumerated": 0, "admissible": 0, "excluded_improper": 0, "numerical_failed": 0}
    for m in grid:
        best, best_id, best_diagnostics = np.inf, None, None
        counts = dict.fromkeys(totals, 0)
        for indices in combinations_with_replacement(pool, int(m)):
            current_id = candidate_id
            candidate_id += 1  # IDs/seeds retain the FULL enumeration, including exclusions.
            counts["enumerated"] += 1
            current = model.subset(data, indices, auxiliary=True)
            if focal:
                current = focal.attach(current)
            try:
                posterior = provider.fit(current, base, seed_for(seed, "clarke", current_id))
            except InadmissiblePosterior:
                counts["excluded_improper"] += 1
                continue
            except NumericalFailure as error:
                counts["admissible"] += 1
                counts["numerical_failed"] += 1
                error.context = {"m": int(m), "candidate_id": current_id, "counts_at_m": counts}
                raise
            counts["admissible"] += 1
            try:
                measure = posterior.target(
                    target, method.get("posterior_draws", 2048), seed_for(seed, "clarke_target", current_id)
                )
                diagnostics = None
                if method.get("region") == "central":
                    from priorlens.matching.central_tkl import central_truncated_kl

                    comparison = central_truncated_kl(
                        measure,
                        p_info,
                        method.get("alpha", 0.05),
                        method.get("density_engine", "exact_density"),
                        method.get("quantile_rule", "weighted_cdf"),
                        method.get("central_tkl_orders", (16, 32, 64, 128, 256, 512)),
                        method.get("central_tkl_tolerance", 1e-6),
                    )
                    value, diagnostics = comparison["loss"], comparison["region_diagnostics"]
                else:
                    value = kl(
                        measure,
                        p_info,
                        method.get("truncated", False),
                        method.get("alpha", 0.05),
                        method.get("density_engine", "exact_density"),
                    )
                if not np.isfinite(value):
                    raise NumericalFailure("Clarke candidate comparison is nonfinite")
            except NumericalFailure as error:
                counts["numerical_failed"] += 1
                error.context = {
                    **getattr(error, "context", {}),
                    "m": int(m),
                    "candidate_id": current_id,
                    "counts_at_m": counts,
                }
                raise
            if value < best:
                best, best_id, best_diagnostics = value, current_id, diagnostics
        rows.append(
            {
                "m": int(m),
                "loss": best if best_id is not None else None,
                "candidate_id": best_id,
                "status": "admissible" if best_id is not None else "no_admissible_candidate",
                **counts,
            }
        )
        if best_diagnostics is not None:
            rows[-1]["region_diagnostics"] = best_diagnostics
        for key in totals:
            totals[key] += counts[key]
    feasible = [r for r in rows if r["candidate_id"] is not None]
    audit = {
        "candidate_count": candidate_id,
        "candidate_counts": totals,
        "feasible_domain": "baseline_posterior_proper",
    }
    if focal:
        audit.update(
            focal_design=focal.audit(),
            interpretation="conditional_anchor_Clarke_project_adaptation",
            informative_object="p_info(theta_j | anchor)",
            candidate_object="p_base(theta_j | anchor, auxiliary_data)",
        )
    if not feasible:
        return (
            {
                "epss": None,
                "status": "inadmissible",
                "error": "No proper baseline candidate posterior",
                **audit,
            },
            rows,
            [],
        )
    best = min(feasible, key=lambda r: (r["loss"], r["m"]))
    if method.get("region") == "central":
        audit.update(truncation_region="central", selected_region_diagnostics=best["region_diagnostics"])
    return (
        {"epss": best["m"], "status": "matched", **audit, "boundary_rate": float(best["m"] == max(grid))},
        rows,
        [],
    )

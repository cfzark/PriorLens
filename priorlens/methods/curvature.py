"""Morita EPSS from pre-data curvature comparisons.

Use builtin_curve for model formulas, predictive_curve for custom
parameters, and morita_presets for versioned information calculations.
"""

import numpy as np
from scipy.special import expit

from priorlens.core import DefinitionError, seed_for
from priorlens.matching.moments import check_target_moments
from priorlens.methods.morita_presets import VERSIONS, run_version, select_curve
from priorlens.presets import SCALAR


def _stencil(anchor, columns, scales, step):
    # Check two spacings: a bad derivative must not silently select an EPSS.
    h = np.asarray(step if step is not None else 0.002 * np.maximum(1.0, abs(anchor)), float)
    if h.ndim == 0:
        h = np.full(anchor.shape, h)
    if h.shape != anchor.shape or not np.all(np.isfinite(h) & (h > 0)):
        raise ValueError("curvature_step must be positive, scalar or one per natural parameter")
    delta = np.diag(h)[columns]
    points = np.concatenate(
        ([anchor], anchor + delta, anchor - delta, anchor + delta / 2, anchor - delta / 2)
    )

    def information(log_density, arg):
        values = np.asarray(log_density(points, arg), float)
        if values.shape != (len(points),) or not np.isfinite(values).all():
            raise ValueError(
                "Nonfinite or incorrectly shaped log density on curvature stencil; check support and curvature_step"
            )
        p, n, p2, n2 = np.split(values[1:] - values[0], 4)
        wide = -(p + n) / h[columns] ** 2
        narrow = -4 * (p2 + n2) / h[columns] ** 2
        # Compare each diagonal before summing; do not mask cancellation.
        if not np.allclose(wide, narrow, rtol=0.005, atol=1e-6):
            raise ValueError(
                "Curvature estimates disagree at two step sizes; check smoothness and curvature_step"
            )
        return float(np.dot(scales**2, (4 * narrow - wide) / 3))

    return information


def predictive_curve(model, data, prior, epsilon, target, grid, reps, seed, step=None):
    """Estimate expected prior-predictive curvature before choosing a sample size.

    Generate at a full target-prior draw, but evaluate curvature at the fixed
    full prior mean. Only the selected coordinate block enters the trace;
    nuisance coordinates are held fixed, not integrated out. The epsilon
    prior is distinct from a posterior-matching baseline.
    """
    for name in ("prior_mean", "draw_prior", "curvature_design_fields"):
        if not hasattr(model, name):
            raise ValueError(f"Custom curvature requires adapter.{name}")
    if any(c.transform != "identity" for c in target.coordinates):
        raise ValueError("Custom curvature requires natural or linearly scaled parameter coordinates")
    model.validate_prior(epsilon)
    anchor = np.asarray(model.prior_mean(prior), float)
    weak_mean = np.asarray(model.prior_mean(epsilon), float)
    if (
        anchor.shape != (model.dimension,)
        or weak_mean.shape != anchor.shape
        or not np.isfinite(anchor).all()
        or not np.allclose(anchor, weak_mean, rtol=1e-9, atol=1e-10)
    ):
        raise ValueError(
            "Target and epsilon prior must have the same finite full prior mean (see epsilon_field for grids)"
        )
    cols = [model.variables.index(c.variable) for c in target.coordinates]
    info = _stencil(anchor, cols, np.array([c.scale for c in target.coordinates]), step)
    desired, start = info(model.logprior, prior), info(model.logprior, epsilon)
    fields = model.curvature_design_fields
    if isinstance(fields, str) or "y" in fields or any(k not in data for k in fields):
        raise ValueError("curvature_design_fields must name only available pre-outcome design fields")
    design = {k: data[k] for k in fields}
    rng = np.random.default_rng(seed)
    # Online mean and MC variance; never retain pseudo-outcomes or fit posteriors.
    mean, ss = np.zeros(len(grid)), np.zeros(len(grid))
    positive = [(i, int(m)) for i, m in enumerate(grid) if m]
    for r in range(1, reps + 1):
        sample = np.full(len(grid), start)
        if positive:
            theta = np.asarray(model.draw_prior(prior, rng), float)
            if theta.shape != anchor.shape or not np.isfinite(theta).all():
                raise ValueError("draw_prior must return one finite full parameter vector")
            bank = model.simulate(theta, int(grid[-1]), rng, design)
            if len(bank["y"]) != grid[-1]:
                raise ValueError("simulate returned the wrong number of hypothetical observations")
            for i, m in positive:
                prefix = bank if m == grid[-1] else model.subset(bank, np.arange(m))
                sample[i] += info(model.loglik, prefix)
        diff = sample - mean
        mean += diff / r
        ss += diff * (sample - mean)
    rows = [
        dict(
            m=int(m),
            information=float(v),
            mcse=(float(np.sqrt(max(0.0, s) / (reps * (reps - 1)))) if reps > 1 else (None if m else 0.0)),
        )
        for m, v, s in zip(grid, mean, ss)
    ]
    result = select_curve(rows, desired, "information")
    result["diagnostics"] = dict(
        target_information=desired,
        epsilon_information=start,
        evaluation_point=anchor.tolist(),
        block=[c.variable for c in target.coordinates],
        scope="whole" if len(cols) == model.dimension else "block",
        design_fields=list(fields),
        epsilon_prior=epsilon,
        epss_grid=int(result["epss_grid"]),
        curve=rows,
    )
    return result


def builtin_curve(model, data, prior, target, grid, provider, seed, epsilon_c):
    """Construct the compact pre-data information curve for a preset.

    For logistic regression, evaluate the requested coefficient block at
    the prior location. Average p*(1-p) times squared design coordinates
    over patients, then multiply by candidate size. The design matters;
    the observed responses do not. epsilon_c divides the prior curvature
    to give the weak-prior contribution. Return the match and curve.
    """
    if model.name in SCALAR or model.name == "nig":
        preset = "morita_nig_joint_trace_project_v2" if model.name == "nig" else "morita_2008_conjugate_1d_v2"
        return run_version(
            model, data, prior, target, dict(preset=preset, epsilon_c=epsilon_c), grid, provider, seed
        )[:2]
    if model.name != "lupus_logistic" or any(c.transform != "identity" for c in target.coordinates):
        raise ValueError("No pre-data curvature rule registered for this model/target")
    loc, scale, df = np.asarray(prior["loc"]), np.asarray(prior["scale"]), prior["df"]
    design = np.column_stack([np.ones(len(data["y"])), data["x"]])
    eta = design @ loc
    cols = [model.variables.index(c.variable) for c in target.coordinates]
    units = np.array([c.scale for c in target.coordinates]) ** 2
    desired = np.sum(units * (df + 1) / (df * scale[cols] ** 2))
    slope = np.mean((expit(eta) * expit(-eta)) * ((design[:, cols] ** 2) @ units))
    if slope <= 0:
        raise ValueError("Predictor design supplies no information for this target")
    rows = [dict(m=m, information=desired / epsilon_c + m * slope) for m in grid]
    return select_curve(rows, desired, "information"), rows


def run_manifest(model, data, info, base, target, method, grid, provider, seed):
    """Advanced manifest: named analytic/MC preset or explicit epsilon-prior curvature."""
    if method.get("preset") in VERSIONS:
        return run_version(model, data, info, target, method, grid, provider, seed)
    if "epsilon_prior" not in method:
        raise DefinitionError("Morita requires explicit epsilon_prior; external baseline is not used")
    epsilon = method["epsilon_prior"]
    if target.dimension < model.dimension:
        # A marginal log-density Hessian is not the joint Hessian block.
        # Keep the manifest's discrete minimum/tie convention.
        if target.focal_unit_id or any(c.variable not in model.variables for c in target.coordinates):
            raise DefinitionError("Generic Morita block requires named population parameter coordinates")
        estimate = predictive_curve(
            model,
            data,
            info,
            epsilon,
            target,
            grid,
            method.get("prior_predictive_reps", 16),
            seed,
            method.get("hessian_step"),
        )
        diag = estimate["diagnostics"]
        rows = [
            dict(
                m=row["m"],
                prior_curvature=diag["target_information"],
                candidate_curvature=row["information"],
                loss=row["loss"],
            )
            for row in diag["curve"]
        ]
        best = min(rows, key=lambda row: (row["loss"], row["m"]))
        return (
            dict(
                epss=best["m"],
                status="matched",
                boundary_rate=float(best["m"] == max(grid)),
                scope="fixed_nuisance_block",
                evaluation_point=diag["evaluation_point"],
            ),
            rows,
            [],
        )
    empty = model.subset(data, [])
    pprior = provider.fit(empty, info, seed)
    check_target_moments(model, empty, info, target, 1)
    p = pprior.target(target, method.get("posterior_draws", 2048), seed)
    if (p.logpdf or p.log_kernel) is None or not np.all(np.isfinite(p.mean)):
        raise DefinitionError("Morita requires a target prior mean and differentiable target density")
    point = p.mean
    h = method.get("hessian_step", 1e-4)

    def curvature(measure):
        if (measure.logpdf or measure.log_kernel) is None:
            raise DefinitionError("Morita target density unavailable")
        lp = measure.logpdf or measure.log_kernel
        result = 0.0
        for step in np.eye(target.dimension) * h:
            result -= float(
                (lp((point + step)[None, :])[0] - 2 * lp(point[None, :])[0] + lp((point - step)[None, :])[0])
                / h**2
            )
        return result

    desired = curvature(p)
    rows = []
    for m in grid:
        rng = np.random.default_rng(seed + 1000 + int(m))
        values = []
        for b in range(method.get("prior_predictive_reps", 16)):
            draw = pprior.sample(1, rng)
            theta = [draw[v][0] for v in model.variables]
            current = model.simulate(theta, int(m), rng, data)
            post = provider.fit(current, epsilon, seed_for(seed, "morita", int(m), b))
            values.append(curvature(post.target(target, method.get("posterior_draws", 2048), seed)))
        mean = float(np.mean(values))
        rows.append(
            {
                "m": int(m),
                "prior_curvature": desired,
                "candidate_curvature": mean,
                "loss": abs(desired - mean),
            }
        )
    best = min(rows, key=lambda r: (r["loss"], r["m"]))
    return {"epss": best["m"], "status": "matched", "boundary_rate": float(best["m"] == max(grid))}, rows, []

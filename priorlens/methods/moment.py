"""Moment-based EPSS: options, risk banks, aggregation and signed selection."""
import numpy as np
from priorlens.core import Coordinate, digest, seed_for, sampling_data
from priorlens.matching.losses import posterior_risk, risk_from_moments
from priorlens.matching.moments import check_target_moments, marginal_summary
from priorlens.matching.risk_components import RiskSampler, RiskDatasetBank, resolve_reference, sampling_for, validate_risk_moments
from priorlens.matching.risk_selection import signed_minimum


def _vector(value, size, name):
    a = np.atleast_1d(value)
    if a.shape != (size,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain {size} finite numeric value(s)")
    return a.astype(float).tolist()


def moment_options(style, model, target, reference, sampling, loss, varying_side, theta_star):
    """Translate the public risk style and overrides into a manifest risk rule.

    The varying side determines whether the candidate sample has N+m or N−m rows.
    """
    rh = style == "reimherr"
    defaults = ("bootstrap", "posterior_mse", "baseline") if rh else ("likelihood", "squared_mean", "target")
    sampling, loss, side = (d if v is None else v for d, v in zip(defaults, (sampling, loss, varying_side)))
    for key, value, allowed in (("sampling", sampling, ("bootstrap", "likelihood")),
                                ("loss", loss, ("posterior_mse", "squared_mean")),
                                ("varying_side", side, ("baseline", "target"))):
        if value not in allowed:
            raise ValueError(f"{key} must be one of {allowed}")
    preset = "reimherr_project_bootstrap_v2" if side == "baseline" else "wiesenfarth_project_plugin_v2"
    spec = dict(preset=preset, sampling=sampling, risk=loss)
    if isinstance(reference, str) and reference != "baseline_mean":
        raise ValueError("reference must be baseline_mean or a value in target coordinates")
    if reference is not None and not isinstance(reference, str):
        spec["target_reference"] = _vector(reference, target.dimension, "reference")
        if sampling == "likelihood" and theta_star is None:
            if ([c.variable for c in target.coordinates] != list(model.variables)
                    or any(c.transform != "identity" or c.scale != 1 for c in target.coordinates)):
                raise ValueError("Also supply theta_star in full model coordinates for likelihood sampling with this reference")
            theta_star = spec["target_reference"]
    if theta_star is not None:
        if sampling != "likelihood":
            raise ValueError("theta_star is used only with likelihood sampling")
        spec["theta_star"] = _vector(theta_star, model.dimension, "theta_star")
    if model.name == "nig" and sampling == "bootstrap" and side == "baseline":
        spec["risk_invalid_policy"] = "redraw_baseline_proper"
    return spec


def risk_matching(model, data, info, base, target, method, grid, provider, seed, *, raw_risks=None, bank_factory=None, reuse_baseline=False, numerical=None):
    """Mean-risk reference, optionally exporting each full pseudo-data loss bank.

    raw_risks is a caller-owned list, not a scientific setting. It receives
    one independent array per estimate call (fixed first, then grid order).
    Existing scalar-only caches are recomputed if their raw bank is unavailable.
    No RNG calls, posterior loss, averaging or selection rules are changed.
    """
    from priorlens.matching.focal import validate_focal
    focal = validate_focal(model, data, target, method)
    rng = np.random.default_rng(seed)
    n = len(data["y"])
    validate_risk_moments(model, data, info, base, target, method, grid)
    theta, reference, reference_audit = resolve_reference(model, data, base, target, method, provider, seed)
    if numerical is not None:
        reference=numerical.reference(data,base)
        reference_audit["target_reference"]=reference.tolist()
    sampling = sampling_for(method)
    policy = method.get("risk_invalid_policy", "error")
    sampler = RiskSampler(model, data, sampling, theta, target.focal_unit_id,
        invalid_policy=policy, admissibility_prior=base if policy != "error" else None,
        max_redraws=method.get("risk_max_redraws", 1000))
    coupling = method.get("risk_coupling", "independent")
    sizes = [n, *(n + int(m) if method["name"] == "reimherr" else n - int(m) for m in grid)]
    bank = ((bank_factory or RiskDatasetBank)(sampler, method.get("risk_data_seed", seed), sizes if coupling == "nested" else None)
            if coupling in {"nested", "shared_by_size"} else None)
    moment_mode = method.get("risk_moments", "legacy_joint")
    metric = method.get("risk", "posterior_mse")
    order = 1 if metric == "squared_mean" else 2
    moment_engines = set()
    risk_cache_hits = 0
    B = method.get("risk_reps", 16)
    raw_cache = {}
    def estimate(prior, count, baseline_side=False):
        nonlocal risk_cache_hits
        values = []
        # Cache on the actual accepted nested bank, never on the seed alone.
        # Thus a changed deletion/redraw law, grid, dataset or worker cannot
        # borrow a result from a different bank. Only baseline rows are kept.
        shared_key = None
        if reuse_baseline and baseline_side and bank is not None and coupling == "nested":
            shared_key = digest([prior, int(count), B, target.id, [vars(c) for c in target.coordinates],
                target.focal_unit_id, metric, reference, moment_mode, method.get("posterior_draws",1024),
                method.get("risk_data_seed",seed), provider.settings])
            stored = bank.baseline_risks.get(shared_key)
            if stored is not None and (raw_risks is None or stored[1] is not None):
                average, raw, engines = stored
                moment_engines.update(engines)
                risk_cache_hits += 1
                if raw_risks is not None:
                    raw_risks.append(raw.copy())
                return average
        # Sampling remains sequential in the old RNG order. Posterior engines
        # consume separate seeds, so collecting a batch does not change paths.
        datasets = [bank.draw(count, b) if bank is not None else sampler.draw(count, rng) for b in range(B)]
        if numerical is not None:
            datasets=[numerical.canonical(d) for d in datasets]
        fit_seed = method.get("risk_data_seed", seed) if bank is not None else seed
        for b, current in enumerate(datasets):
            try:
                if hasattr(model, "check_posterior_admissibility"):
                    model.check_posterior_admissibility(current, prior)
                check_target_moments(model, current, prior, target, order)
            except Exception as error:
                error.context = {**getattr(error, "context", {}), "sample_size": int(count), "risk_rep": b, "prior": prior}
                raise
        risk_key = None
        if provider.settings.get("school_cache_by_data", False):
            risk_key = digest([prior, [(c.variable, c.transform, c.scale, c.reference) for c in target.coordinates],
                target.focal_unit_id, metric, reference, moment_mode, method.get("posterior_draws", 1024), fit_seed,
                [sampling_data(d) for d in datasets]])
            if risk_key in provider.risk_cache and (raw_risks is None or risk_key in raw_cache):
                cached, engines = provider.risk_cache[risk_key]
                provider.risk_cache.move_to_end(risk_key)
                moment_engines.update(engines)
                risk_cache_hits += 1
                provider.accuracy.append({"engine": "school_risk_estimate_cache", "converged": True,
                    "cache_hit": True, "risk_cache_key": risk_key})
                if raw_risks is not None:
                    raw_risks.append(raw_cache[risk_key].copy())
                return cached
        try:
            seeds = [seed_for(fit_seed, "risk", digest(sampling_data(d))) for d in datasets]
            if provider.settings.get("lupus_paper_is18"):
                posts = (provider.fit(d,prior,s) for d,s in zip(datasets,seeds))
            else:
                posts = iter(provider.fit_many(datasets, prior, seeds))
        except Exception as error:
            error.context = {**getattr(error, "context", {}), "sample_size": int(count), "prior": prior, "stage": "risk_batch_fit"}
            raise
        row_engines = set()
        for b in range(B):
            current = datasets[b]
            try:
                post = next(posts)
                target_seed = seed_for(fit_seed, "risk_target", b, count)
                if numerical is not None:
                    value=numerical.risk(post,reference)
                    row_engines.add("paper_posterior_mse")
                elif moment_mode == "marginal":
                    mean, variance, audit = marginal_summary(post, target, order, method.get("posterior_draws", 1024), target_seed)
                    row_engines.update(audit["engines"])
                    value = risk_from_moments(mean, variance, reference, metric)
                else:
                    value = posterior_risk(post.target(target, method.get("posterior_draws", 1024), target_seed), reference, metric)
                    row_engines.add("legacy_joint_measure")
                values.append(value)
            except Exception as error:
                error.context = {**getattr(error, "context", {}), "sample_size": int(count), "risk_rep": b, "prior": prior}
                raise
        value = float(np.mean(values))
        moment_engines.update(row_engines)
        if shared_key is not None:
            bank.baseline_risks[shared_key] = (value,
                np.asarray(values, dtype=float) if raw_risks is not None else None, tuple(row_engines))
        if raw_risks is not None:
            raw_risks.append(np.asarray(values, dtype=float).copy())
            if risk_key is not None:
                raw_cache[risk_key] = raw_risks[-1].copy()
        if risk_key is not None:
            provider.risk_cache[risk_key] = (value, sorted(moment_engines))
            while len(provider.risk_cache) > provider.settings.get("school_cache_size", 256):
                provider.risk_cache.popitem(last=False)
        return value
    if method["name"] == "reimherr":
        fixed = estimate(info, n)
        values = [estimate(base, n + int(m), True) for m in grid]
    else:
        fixed = estimate(base, n, True)
        values = [estimate(info, n - int(m)) for m in grid]
    errors = np.abs(np.asarray(values) - fixed)
    chosen = int(signed_minimum(grid, errors))
    rows = [{"m": int(m), "reference_risk": fixed, "candidate_risk": value, "loss": float(error)} for m, value, error in zip(grid, values, errors)]
    return {"epss": chosen, "status": "matched", "boundary_rate": float(chosen in (grid[0], grid[-1])), "risk": metric,
        **({"focal_design": focal.audit()} if focal else {}),
        "risk_components": {"sampling": sampling, "loss": metric, **reference_audit,
            "matching": "baseline_n_plus_m_vs_informative_n" if method["name"] == "reimherr" else "informative_n_minus_m_vs_baseline_n",
            "aggregation": "mean", "coupling": coupling, "risk_moments": moment_mode,
            "risk_cache_hits": risk_cache_hits,
            "moment_engines": sorted(moment_engines), "moment_order_required": order,
            "data_seed": bank.seed if bank is not None else None,
            "data_law_hash": bank.law if bank is not None else None,
            **({"bootstrap_admissibility": sampler.diagnostics()} if policy != "error" else {}),
            "data_checksums": bank.checksums() if bank is not None else None,
            "selection": "discrete_absolute_gap_min_abs_split_zero"}}, rows, []


def estimate(impl, data, info, baseline, target, grid, reps, seed, moment, provider, detail, gate):
    """Compute one compact moment cell using the resolved risk law.

    Reduce risks across replications before selecting the signed offset:
    median for the compact Lupus model, mean otherwise. When requested,
    archive fixed and candidate risks, not fictitious pathwise optima.
    """
    from priorlens.methods.registry import resolve_method
    spec = resolve_method(dict(moment, risk_reps=reps, risk_data_seed=seed))
    rule = spec["preset"]
    defaults = resolve_method(rule)
    if ("target_reference" in spec or "theta_star" in spec or
            any(spec[k] != defaults[k] for k in ("sampling","risk"))):
        side = "baseline" if spec["name"]=="reimherr" else "target"
        rule = f"moment_{side}_{spec['sampling']}_{spec['risk']}"
    use_median = impl.name == "lupus_logistic"
    banks = [] if use_median or (detail and detail.candidates) else None
    paper_gaussian_risk = (impl.name=="gaussian_scale" and provider.settings.get("ig_paper_rep") is not None
        and target.coordinates==(Coordinate("sigma","log",reference=10),)
        and all(p["mu_mean"]==0 and p["mu_sd"]==25 for p in (info,baseline))
        and baseline["tau_df"]==4 and info["ig_shape"]==info["ig_scale"]
        and spec["risk"]=="posterior_mse" and spec.get("reference_rule")=="baseline_posterior_mean"
        and "target_reference" not in spec and "theta_star" not in spec)
    if paper_gaussian_risk:
        from priorlens.replay.ig_replay import gaussian_moment
        result,banks = gaussian_moment(data,info,baseline,grid,gate)
    else:
        from priorlens.replay.paper_numerics import PaperRisk
        use_paper_risk=(("geometry_rep" in provider.settings or "lupus_paper_rep" in provider.settings)
            and spec["name"]=="reimherr" and spec["sampling"]=="bootstrap" and spec["risk"]=="posterior_mse"
            and "target_reference" not in spec and "theta_star" not in spec and
            (impl.name!="nig" or all(c.transform=="identity" for c in target.coordinates)))
        result = risk_matching(impl,data,info,baseline,target,spec,grid,provider,seed,raw_risks=banks,
                               bank_factory=gate.risk_bank if gate else None,reuse_baseline=gate is not None,
                               numerical=PaperRisk(provider,data,target) if use_paper_risk else None)[0]
    if use_median:
        med = np.median(banks,axis=1)
        result["epss"] = int(signed_minimum(grid, abs(med[1:]-med[0])))
        result["risk_components"]["aggregation"] = "median"
    if detail and detail.candidates:
        reduced = (np.median if use_median else np.mean)(banks,axis=1)
        for j,m in enumerate(grid,1):
            detail.candidate(None,m,"",abs(reduced[0]-reduced[j]),fixed_risk=reduced[0],candidate_risk=reduced[j])
            for i,(fixed,varied) in enumerate(zip(banks[0],banks[j])):
                detail.candidate(i,m,"",None,fixed_risk=fixed,candidate_risk=varied)
    rule += "_median" if use_median else "_mean"
    return rule, result

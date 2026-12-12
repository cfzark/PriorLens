"""Resolve compact model, target and posterior-computation settings."""

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from priorlens.core import TargetSpec
from priorlens.execution.request import AnalysisRequest
from priorlens.execution.validation import method_plan, row_options
from priorlens.inference.provider import load_adapter
from priorlens.inference.stan_experiment import StanExperiment
from priorlens.inference.stan_rows import StanRows
from priorlens.methods import lin
from priorlens.methods.clarke import VARIANTS
from priorlens.models.baseline_support import resolve_baseline
from priorlens.models.builtin import BuiltinModel
from priorlens.models.truncation import bounded_stan_source
from priorlens.presets import MODELS, SCALAR, candidate_grid, compact_target, locations, prior_at


@dataclass(frozen=True)
class AnalysisPlan:
    """Resolved inputs shared by all methods, including the complete prior grid."""

    config: AnalysisRequest
    methods: list[str]
    budgets: dict[str, int]
    seeds: dict[str, int]
    targets: list[TargetSpec]
    locations: list
    interests: list[dict]
    support: dict
    scale_only: bool
    neighbors: bool
    builtin_curvature: bool


def resolve_request(request: AnalysisRequest, *, worker=False):
    """Resolve defaults without fitting models or narrowing a worker's prior grid."""
    methods, budgets, seeds, target, nuts_options = method_plan(request)
    data = request.data
    if not isinstance(data, dict):
        data = json.loads(Path(data).read_text(encoding="utf-8"))
    model = "stan" if request.model is None and request.stan else request.model
    options = dict(request.model_options or {})
    row_fields = row_options(request, data)
    request, neighbors, builtin_curvature = _method_controls(request, model, methods, target)
    target, field, interest, baseline = model_defaults(
        model,
        methods,
        options,
        stan=request.stan,
        adapter=request.adapter,
        target=target,
        field=request.field,
        interest=request.interest,
        baseline=request.baseline,
        location=request.location,
        location_grid=request.location_grid,
        stan_prior_mean_field=request.stan_prior_mean_field,
        stan_finite_moments=request.stan_finite_moments,
        invalid_path_policy=request.invalid_path_policy,
    )
    group, locs, interests = target_grid(
        model, target, request.targets, interest, field, request.location, request.step, request.location_grid
    )
    if request.clarke_estimator == "knn" and not worker:
        _check_clarke_budget(request, model, len(data["y"]), len(locs))
    baseline, interests, support, scale_only = _resolve_support(
        request, model, methods, baseline, interests, neighbors, worker
    )
    config = replace(
        request,
        data=data,
        model=model,
        model_options=options,
        row_fields=row_fields,
        nuts_options=nuts_options,
        field=field,
        interest=interest,
        baseline=baseline,
    )
    return AnalysisPlan(
        config=config,
        methods=methods,
        budgets=budgets,
        seeds=seeds,
        targets=group,
        locations=locs,
        interests=interests,
        support=support,
        scale_only=scale_only,
        neighbors=neighbors,
        builtin_curvature=builtin_curvature,
    )


def _method_controls(request, model, methods, target):
    neighbors, knn_k, lin_estimator, clarke_estimator = discrepancy_controls(
        model,
        methods,
        target,
        request.clarke_estimator,
        request.clarke_max_fits,
        request.lin_estimator,
        request.cp_region,
        request.knn_k,
        request.posterior_draws,
    )
    lin_aggregation, clarke_variant, clarke_alpha = kl_controls(
        methods,
        model,
        lin_estimator,
        request.lin_aggregation,
        clarke_estimator,
        request.clarke_variant,
        request.clarke_alpha,
    )
    builtin_curvature, epsilon_c = curvature_controls(
        methods,
        model,
        request.epsilon_c,
        request.epsilon_prior,
        request.epsilon_field,
        request.curvature_step,
    )
    resolved = replace(
        request,
        epsilon_c=epsilon_c,
        knn_k=knn_k,
        lin_estimator=lin_estimator,
        lin_aggregation=lin_aggregation,
        clarke_estimator=clarke_estimator,
        clarke_variant=clarke_variant,
        clarke_alpha=clarke_alpha,
    )
    return resolved, neighbors, builtin_curvature


def _check_clarke_budget(request, model, n, locations):
    from priorlens.methods.clarke import knn_workload

    supplied = (
        request.candidates.get("clarke") if isinstance(request.candidates, dict) else request.candidates
    )
    knn_workload(n, candidate_grid("clarke", supplied, n, model), locations, request.clarke_max_fits)


def _resolve_support(request, model, methods, baseline, interests, neighbors, worker):
    """Resolve baseline bounds once for the complete prior grid."""
    baseline, support = resolve_baseline(
        model if model in MODELS else None,
        baseline,
        request.baseline_truncation,
        methods,
        lin_knn=request.lin_estimator == "knn",
        clarke_knn=request.clarke_estimator == "knn",
        clarke_variant=request.clarke_variant,
    )
    scale_only = model == "gaussian_scale" or (
        model == "eight_schools" and any(p.get("family") == "ig_epsilon" for p in [baseline, *interests])
    )
    if scale_only:
        from priorlens.models.scale_prior import resolve_prior

        if neighbors:
            raise ValueError("kNN is not implemented for the special independent-scale preset")
        if set(methods) - {"coverage", "wasserstein", "moment"}:
            raise ValueError("The independent-scale preset supports coverage, wasserstein and moment")
        interests = [resolve_prior(p, model) for p in interests]
        baseline = resolve_prior(baseline, model)
        if request.school_batch:
            raise ValueError("school_batch does not support the independent-scale prior pair")
    if support["applied"] and not worker:
        limits = {name: v["bounds"] for name, v in support["parameters"].items()}
        logging.getLogger("priorlens").warning(
            "PriorLens restricted the %s/%s baseline only: %s (natural units). "
            "Check these limits or set baseline_truncation=False.",
            model,
            baseline["family"],
            limits,
        )

    return baseline, interests, support, scale_only


def discrepancy_controls(
    model,
    methods,
    target,
    clarke_estimator,
    clarke_max_fits,
    lin_estimator,
    cp_region,
    knn_k,
    posterior_draws,
):
    """Resolve the estimator for the declared target, separately from the sampler."""
    if clarke_estimator not in (None, "analytic", "knn") or (clarke_estimator and "clarke" not in methods):
        raise ValueError("clarke_estimator is for clarke: analytic or knn")
    # The analytical KL presets are scalar. Existing 1D/2D calls retain
    # their previous estimator selection; only newly admitted targets opt in.
    if target is not None and compact_target(target, model).dimension > 2:
        if "clarke" in methods and clarke_estimator is None:
            clarke_estimator = "knn"
        if "lin" in methods and lin_estimator is None:
            lin_estimator = "knn"
    if type(clarke_max_fits) is not int or clarke_max_fits < 1:
        raise ValueError("clarke_max_fits must be a positive integer")
    if lin_estimator not in (None, "analytic", "knn") or (lin_estimator and "lin" not in methods):
        raise ValueError("lin_estimator is for lin: analytic or knn")
    if cp_region not in (None, "central", "knn_hdr") or (cp_region and "coverage" not in methods):
        raise ValueError("cp_region is for coverage: central or knn_hdr")
    neighbors = lin_estimator == "knn" or cp_region == "knn_hdr" or clarke_estimator == "knn"
    if knn_k is not None and (not neighbors or type(knn_k) is not int or knn_k < 1):
        raise ValueError("knn_k must be a positive integer for a kNN method")
    knn_k = 5 if knn_k is None else knn_k
    if neighbors and (
        knn_k >= posterior_draws or (cp_region == "knn_hdr" and posterior_draws // 3 < max(20, knn_k + 1))
    ):
        raise ValueError("posterior_draws too small for the requested kNN estimator")
    return neighbors, knn_k, lin_estimator, clarke_estimator


def kl_controls(
    methods, model, lin_estimator, lin_aggregation, clarke_estimator, clarke_variant, clarke_alpha
):
    """Resolve the two KL methods without changing their distinct experiments."""
    if "lin" in methods:
        if lin_estimator != "knn" and model not in lin.MODELS:
            raise ValueError("KL-based Lin supports the three built-in scalar conjugate models")
        lin_aggregation = lin.ORDERS[0] if lin_aggregation is None else lin_aggregation
        if lin_aggregation not in lin.ORDERS:
            raise ValueError(f"Choose lin_aggregation from {lin.ORDERS}")
    elif lin_aggregation is not None:
        raise ValueError("lin_aggregation requires method lin")
    if "clarke" in methods:
        if clarke_estimator != "knn" and model not in {"normal_known", "poisson_gamma"}:
            raise ValueError(
                "Analytic Clarke matching supports normal_known and poisson_gamma. "
                "For continuous targets with posterior samples, see clarke_estimator='knn' in docs/preset.md."
            )
        clarke_variant = "full" if clarke_variant is None else clarke_variant
        if clarke_estimator == "knn" and (clarke_variant != "full" or clarke_alpha is not None):
            raise ValueError("Clarke kNN implements full KL only, not support-truncated KL")
        clarke_alpha = 0.05 if clarke_alpha is None else clarke_alpha
        if clarke_variant not in VARIANTS or (model == "poisson_gamma" and clarke_variant != "full"):
            raise ValueError("Choose full, baseline_only or each_own for Gaussian; full for Poisson")
    elif clarke_variant is not None or clarke_alpha is not None:
        raise ValueError("clarke_variant and clarke_alpha apply only to Clarke")
    return lin_aggregation, clarke_variant, clarke_alpha


def curvature_controls(methods, model, epsilon_c, epsilon_prior, epsilon_field, curvature_step):
    """Validate the weak-prior or built-in curvature specification."""
    builtin_curvature = "curvature" in methods and model in SCALAR | {"nig", "lupus_logistic"}
    if epsilon_c is not None and not builtin_curvature:
        raise ValueError(
            "epsilon_c applies only to built-in curvature presets; custom curvature uses epsilon_prior"
        )
    if builtin_curvature:
        if epsilon_c is None:
            epsilon_c = 10000
        # PyYAML can read scientific notation such as 5e6 as a string.
        if not isinstance(epsilon_c, (int, float, np.integer, np.floating, str)) or isinstance(
            epsilon_c, bool
        ):
            raise ValueError("epsilon_c must be a finite number greater than 1")
        try:
            epsilon_c = float(epsilon_c)
        except (ValueError, OverflowError) as exc:
            raise ValueError("epsilon_c must be a finite number greater than 1") from exc
        if not np.isfinite(epsilon_c) or epsilon_c <= 1:
            raise ValueError("epsilon_c must be a finite number greater than 1")
    if any(x is not None for x in (epsilon_prior, epsilon_field, curvature_step)) and (
        "curvature" not in methods or model in MODELS
    ):
        raise ValueError("Explicit epsilon_prior/epsilon_field/curvature_step require custom curvature")
    if model not in MODELS and "curvature" in methods and not isinstance(epsilon_prior, dict):
        raise ValueError(
            "Custom curvature requires an explicit epsilon_prior, distinct from the posterior-matching baseline"
        )
    return builtin_curvature, epsilon_c


def target_grid(model, target, targets, interest, field, location, step, location_grid):
    """Resolve ordered targets and prior settings.

    Return the target group, locations and
    corresponding interest priors; do not generate paths.
    """
    group = [compact_target(t, model) for t in (targets or [target])]
    if len({t.id for t in group}) != len(group):
        raise ValueError("Grouped targets must have distinct IDs")
    if any(t.focal_unit_id for t in group) or (
        model == "eight_schools"
        and any(c.variable.startswith("theta[") for t in group for c in t.coordinates)
    ):
        raise ValueError(
            "School-specific effects require a task manifest with a fixed observed school. "
            "Use priorlens.run and set focal_unit_id to the original school ID. "
            "See docs/architecture.md#school-specific-effects."
        )
    # A flat target has no location. It can still be compared as one pair.
    fixed = model in MODELS and interest.get("family") in {"flat", "jeffreys"}
    if isinstance(location, (tuple, list)) and len(location) > 2 and location_grid is None:
        location_grid, location = location, None
    if fixed and (location is not None or step is not None or location_grid is not None):
        raise ValueError("A flat/Jeffreys target has no prior location to vary")
    if location_grid is not None:
        if (
            location is not None
            or step is not None
            or not isinstance(location_grid, (list, tuple))
            or not location_grid
        ):
            raise ValueError("Use a nonempty location_grid instead of location and step")
        if any(isinstance(v, (tuple, list)) for v in location_grid):
            raise ValueError("location_grid must be a flat list")
        locs = [locations(v)[0] for v in location_grid]
        if len(set(locs)) != len(locs):
            raise ValueError("location_grid must contain distinct finite numbers")
    else:
        locs = (
            [None] if fixed else locations(prior_at(interest, field) if location is None else location, step)
        )
    interests = [interest if fixed else prior_at(interest, field, loc) for loc in locs]
    return group, locs, interests


def prepare_model(plan, stack, audit):
    """Build the selected preset, adapter or Stan row model and validate its inputs.

    Temporary bounded Stan source and compiled-model resources belong to
    the caller's exit stack. Return the model and its validated data; do not
    fit candidate posteriors or treat sampler diagnostics as proof of propriety.
    """
    request = plan.config
    model, data, options = request.model, request.data, request.model_options
    scale_only, methods, group = plan.scale_only, plan.methods, plan.targets
    row_fields, nuts_options = request.row_fields, request.nuts_options
    interests, baseline = plan.interests, request.baseline
    stan = request.stan
    truncation = request.truncation
    adapter = request.adapter
    if scale_only:
        from priorlens.models.scale_prior import ScaleModel
    if stan:
        import hashlib

        audit["stan_sha256"] = hashlib.sha256(Path(stan).read_bytes()).hexdigest()
        if truncation is not None:
            fitted = bounded_stan_source(Path(stan).read_text(), truncation)
            stan = Path(stack.enter_context(TemporaryDirectory())) / "bounded.stan"
            stan.write_text(fitted)
            audit.update(
                truncation=truncation, fitted_stan_sha256=hashlib.sha256(stan.read_bytes()).hexdigest()
            )
    if model in MODELS:
        impl = ScaleModel(model) if scale_only else BuiltinModel(model, **options)
    elif adapter:
        impl = load_adapter(
            dict(adapter=adapter, stan=stan, options=options), curvature_only=methods == ["curvature"]
        )
        audit["adapter_sha256"] = hashlib.sha256(Path(adapter).read_bytes()).hexdigest()
    else:
        impl = StanRows(
            stan,
            data,
            row_fields,
            stack,
            **(
                {"nuts": nuts_options}
                if request.stan_backend == "nuts"
                else {"sobol_power": request.sobol_power or 12}
            ),
        )
        audit["stan_fit_diagnostics"] = impl.diagnostics
        if methods != ["coverage"]:
            impl = StanExperiment(
                impl,
                data,
                interests[0],
                response=request.stan_response,
                placeholder=request.stan_response_placeholder,
                moments=request.stan_finite_moments,
                mean_field=request.stan_prior_mean_field,
            )
            audit["stan_rows"] = dict(
                design="empirical_whole_rows_with_replacement",
                response=request.stan_response,
                placeholder=request.stan_response_placeholder,
                finite_moment_order_declared=request.stan_finite_moments,
                prior_mean_field=request.stan_prior_mean_field,
                parameter_order=impl.variables,
            )
    if model not in MODELS:
        audit["posterior_propriety"] = (
            "adapter rule available"
            if callable(getattr(impl, "check_posterior_admissibility", None))
            else "not verified"
        )
    if not isinstance(impl, StanRows):
        data = impl.validate_data(data)
        if methods != ["curvature"]:
            impl.validate_prior(baseline)
        for p in interests:
            impl.validate_prior(p)
        if not {c.variable for t in group for c in t.coordinates} <= set(impl.variables):
            raise ValueError(f"Choose target coordinates from {impl.variables}")
    return impl, data


def fit_settings(plan, impl, audit):
    """Set up posterior computation once per dataset and record its backend."""
    request = plan.config
    model, nuts_options = request.model, request.nuts_options
    scale_only, group = plan.scale_only, plan.targets
    sobol_power, projections = request.sobol_power, request.projections
    settings = (
        dict(backend="importance", sobol_power=sobol_power or 15, sobol_max_power=sobol_power or 15)
        if request.adapter
        else dict(backend="optimized")
    )
    if projections is not None:
        settings["projections"] = projections
    if model == "lupus_logistic":
        settings = dict(backend="importance", sobol_power=18, sobol_max_power=18, grouped_logistic_is18=True)
        if request.lupus_count_cache:
            settings["lupus_count_cache"] = True
    if scale_only:
        for t in group:
            impl.validate_scale_target(t)
        if model == "eight_schools":
            settings.update(school_grid_size=3201)
        settings["jones_quantiles"] = 8000
        settings["bounded_scale_measures"] = True
    settings["posterior_draws"] = request.posterior_draws
    if request.school_batch:
        settings.update(
            school_engine="batched",
            school_batch_size=16,
            school_cache_by_data=True,
            school_cache_size=256,
            school_grid_size=3201 if scale_only else 801,
            school_cache_quantiles=True,
            school_quantile_engine="vectorized_newton",
        )
    if isinstance(impl, (StanRows, StanExperiment)):
        audit["inference"] = (
            dict(backend="cmdstan_nuts", **nuts_options)
            if request.stan_backend == "nuts"
            else dict(backend="bridgestan_importance", sobol_power=sobol_power or 12)
        )
    else:
        audit["inference"] = settings
    return settings


def model_defaults(
    model,
    methods,
    options,
    *,
    stan,
    adapter,
    target,
    field,
    interest,
    baseline,
    location,
    location_grid,
    stan_prior_mean_field,
    stan_finite_moments,
    invalid_path_policy,
):
    """Resolve the prior pair and check model-specific options before any fit."""
    if model in MODELS:
        if stan or adapter:
            raise ValueError("Use either a built-in model or custom Stan, not both")
        default_target, default_field, ip, bp = MODELS[model]
        if model == "beta_binomial":
            options.setdefault("trials", 1)
        if set(options) - (
            {"sigma"} if model == "normal_known" else {"trials"} if model == "beta_binomial" else set()
        ):
            raise ValueError("Unexpected model_options for built-in model")
        if (
            "trials" in options
            and (type(options["trials"]) is not int or options["trials"] < 1)
            or "sigma" in options
            and not (np.isfinite(options["sigma"]) and options["sigma"] > 0)
        ):
            raise ValueError("trials must be a positive integer and sigma a positive standard deviation")
        interest, baseline = (ip if interest is None else interest), (bp if baseline is None else baseline)
        if interest.get("family") == "ig_epsilon":
            default_field = "epsilon"
            if "epsilon" not in interest and (location_grid is not None or location is not None):
                interest = {"epsilon": 1.0, **interest}
        target, field = target or default_target, field or default_field
    elif not (
        stan
        and Path(stan).is_file()
        and target
        and field
        and interest
        and (baseline or methods == ["curvature"])
    ):
        raise ValueError(
            f"Choose one of {list(MODELS)}, or supply stan, target, field, interest and (except for curvature alone) baseline"
        )
    elif not adapter and "curvature" in methods and not stan_prior_mean_field:
        raise ValueError(
            "Stan curvature requires stan_prior_mean_field for the same finite full mean of both priors"
        )
    elif not adapter and "wasserstein" in methods and stan_finite_moments < 2:
        from priorlens.core import UncertifiedMoment

        raise UncertifiedMoment(
            "Stan Jones requires stan_finite_moments=2 (a user declaration for all compared posteriors)"
        )
    elif model not in MODELS and not adapter and invalid_path_policy == "redraw_whole_path":
        raise ValueError(
            "Stan alone cannot certify mathematical propriety; supply an adapter for redraw_whole_path"
        )
    return target, field, interest, baseline

"""Method families compose inference, paths, target losses and selection."""

from __future__ import annotations

from priorlens.core import (
    DefinitionError,
    InadmissiblePosterior,
    NumericalFailure,
    UncertifiedMoment,
    UndefinedMoment,
    seed_scope,
)
from priorlens.inference.provider import PosteriorProvider
from priorlens.matching.bidirectional import matching
from priorlens.matching.risk_components import reference_rule_for, risk_moments_for, validate_risk_settings
from priorlens.methods import wasserstein
from priorlens.methods.clarke import clarke, validate_clarke_settings
from priorlens.methods.curvature import run_manifest as morita
from priorlens.methods.moment import risk_matching

PRESETS = {
    "lin_kl_predictive": {"name": "lin_kl", "lin_aggregation": "select_then_average"},
    "jones_source_faithful": {
        "name": "jones",
        "scheme": "source_factorized",
        "tie": "positive",
        "classic_only": True,
    },
    "jones_source_adaptation_v2": {"name": "jones", "scheme": "source_factorized", "tie": "positive"},
    "reimherr_project_bootstrap_v2": {
        "name": "reimherr",
        "risk": "posterior_mse",
        "sampling": "bootstrap",
        "reference_rule": "baseline_posterior_mean",
        "risk_moments": "marginal",
        "risk_coupling": "nested",
    },
    "wiesenfarth_project_plugin_v2": {
        "name": "wiesenfarth",
        "risk": "squared_mean",
        "sampling": "likelihood",
        "reference_rule": "baseline_posterior_mean",
        "risk_moments": "marginal",
        "risk_coupling": "nested",
    },
    "clarke_kl_v2": {"name": "clarke", "truncated": False},
    "clarke_empirical_exact": {"name": "clarke", "clarke_variant": "full"},
    "clarke_tkl_v2": {"name": "clarke", "truncated": True},
    "clarke_central_tkl_v2": {"name": "clarke", "truncated": True, "region": "central"},
    "morita_curvature_v2": {"name": "morita"},
    "morita_2008_conjugate_1d_v2": {"name": "morita"},
    "morita_nig_joint_trace_project_v2": {"name": "morita"},
    "morita_2012_case2_schools_mc_v2": {"name": "morita"},
}
PRESETS["cp_subsample_deletion_v2"] = {"name": "cp", "scheme": "subsample_deletion", "tie": "symmetric"}


def resolve_method(spec):
    """Expand and validate an advanced preset without fitting a model.

    The public compact method keys are resolved separately.
    """
    spec = {"preset": spec} if isinstance(spec, str) else dict(spec)
    preset = spec.get("preset")
    if preset not in PRESETS:
        raise DefinitionError(f"Unknown method preset {preset}; available: {sorted(PRESETS)}")
    allowed = {
        "preset",
        "id",
        "name",
        "scheme",
        "tie",
        "paths",
        "path_group",
        "posterior_draws",
        "quantile_grid_size",
        "projections",
        "projection_rule",
        "projection_seed",
        "squared",
        "region",
        "alphas",
        "gap_weight",
        "alpha_weights",
        "delta",
        "delta_artifact",
        "secondary",
        "candidates",
        "risk",
        "risk_aggregation",
        "risk_reps",
        "theta_star",
        "target_reference",
        "truncated",
        "alpha",
        "density_engine",
        "max_candidates",
        "epsilon_prior",
        "hessian_step",
        "prior_predictive_reps",
        "integration_rule",
        "quantile_rule",
        "loss_family",
        "cap_nominal",
        "invalid_path_policy",
        "max_path_redraws",
        "epsilon_c",
        "morita_design",
        "moment_tolerance",
        "focal_protocol",
        "targets",
        "cache_regions",
        "central_tkl_orders",
        "central_tkl_tolerance",
        "sampling",
        "reference_rule",
        "risk_moments",
        "risk_coupling",
        "risk_data_seed",
        "risk_invalid_policy",
        "risk_max_redraws",
        "clarke_variant",
        "lin_aggregation",
    }
    if set(spec) - allowed:
        raise DefinitionError(f"Unknown method settings: {set(spec)-allowed}")
    resolved = {**PRESETS[preset], **spec, "id": spec.get("id", preset)}
    if preset == "clarke_empirical_exact":
        from priorlens.methods.clarke import VARIANTS

        if (
            set(spec)
            - {"preset", "id", "name", "clarke_variant", "alpha", "max_candidates", "targets", "candidates"}
            or resolved["clarke_variant"] not in VARIANTS
        ):
            raise DefinitionError(
                "clarke_empirical_exact accepts full, baseline_only or each_own without a region override"
            )
    elif "clarke_variant" in spec:
        raise DefinitionError("clarke_variant requires the clarke_empirical_exact preset")
    if resolved["name"] != PRESETS[preset]["name"]:
        raise DefinitionError("A preset cannot change its method family")
    if preset == "lin_kl_predictive":
        from priorlens.methods.lin import ORDERS

        if (
            set(spec) - {"name", "id", "preset", "lin_aggregation", "targets", "candidates", "paths"}
            or resolved["lin_aggregation"] not in ORDERS
        ):
            raise DefinitionError("Invalid Lin KL settings or aggregation order")
    elif "lin_aggregation" in spec:
        raise DefinitionError("lin_aggregation requires the lin_kl_predictive preset")
    if resolved["name"] == "cp" and any(
        resolved.get(k, v) != v
        for k, v in (("loss_family", "historical"), ("gap_weight", 1.0), ("cap_nominal", False))
    ):
        raise DefinitionError("CP uses the uncapped H1 reciprocal-coverage loss")
    if "focal_protocol" in resolved and resolved["focal_protocol"] != "fixed_observed_anchor_v1":
        raise DefinitionError("Unknown focal protocol")
    if "cache_regions" in resolved and (
        resolved["name"] != "cp" or not isinstance(resolved["cache_regions"], bool)
    ):
        raise DefinitionError("cache_regions is a boolean CP optimization")
    from priorlens.methods.morita_presets import VERSIONS

    if {"epsilon_c", "morita_design", "moment_tolerance"} & spec.keys() and preset not in VERSIONS:
        raise DefinitionError("Versioned Morita controls require a versioned Morita preset")
    if preset in VERSIONS and {"hessian_step", "epsilon_prior"} & spec.keys():
        raise DefinitionError("Versioned Morita does not use hessian_step or a user epsilon_prior")
    if (
        preset in VERSIONS
        and preset != "morita_2012_case2_schools_mc_v2"
        and {"morita_design", "moment_tolerance"} & spec.keys()
    ):
        raise DefinitionError("morita_design/moment_tolerance belong to the Schools covariance entry")
    if resolved["name"] in {"cp", "jones"} and any(
        resolved[k] != PRESETS[preset][k] for k in ("scheme", "tie")
    ):
        raise DefinitionError("The path scheme and tie rule are fixed by the method")
    for field in [
        "paths",
        "posterior_draws",
        "quantile_grid_size",
        "projections",
        "risk_reps",
        "max_candidates",
        "prior_predictive_reps",
        "max_path_redraws",
    ]:
        if field in resolved and (
            not isinstance(resolved[field], int) or isinstance(resolved[field], bool) or resolved[field] <= 0
        ):
            raise DefinitionError(f"{field} must be a positive integer")
    if resolved.get("invalid_path_policy", "error") not in {"error", "redraw_whole_path"}:
        raise DefinitionError("Unknown invalid_path_policy")
    if (
        resolved.get("invalid_path_policy") == "redraw_whole_path"
        and resolved.get("scheme") != "bootstrap_deletion"
    ):
        raise DefinitionError("Whole-path redraw is only supported for bootstrap_deletion")
    if resolved["name"] == "clarke":
        validate_clarke_settings(resolved)
    if "risk_aggregation" in spec and (
        resolved["name"] not in {"reimherr", "wiesenfarth"}
        or spec["risk_aggregation"] not in {"mean", "median"}
    ):
        raise DefinitionError("risk_aggregation selects mean or median for moment matching only")
    if resolved["name"] in {"reimherr", "wiesenfarth"}:
        resolved["reference_rule"] = reference_rule_for(resolved)
        resolved["risk_moments"] = risk_moments_for(resolved)
        validate_risk_settings(resolved)
    elif {
        "sampling",
        "reference_rule",
        "risk_moments",
        "risk_coupling",
        "risk_data_seed",
        "risk_invalid_policy",
        "risk_max_redraws",
    } & spec.keys():
        raise DefinitionError("sampling/reference_rule are risk components; Jones/CP use scheme")
    return resolved


def run_method(
    model,
    data,
    info,
    base,
    target,
    method,
    grid,
    settings,
    seed,
    *,
    seed_scheme="sha256_32_v1",
    provider=None,
    replication_id=0,
    shared_targets=None,
):
    """Execute a resolved manifest cell and return summary, candidate rows, selections and fit diagnostics.

    Preserve defined failure statuses rather than interpreting failures as poor
    matches.
    """
    if provider is None:
        provider = PosteriorProvider(model, settings)
    elif (
        provider.model.name != model.name
        or provider.settings != settings
        or getattr(provider.model, "options", None) != getattr(model, "options", None)
    ):
        raise DefinitionError("Shared provider does not match model/settings")
    provider.accuracy = []  # Keep cached fits, but audit each task separately.
    if method["name"] == "lin_kl":
        from priorlens.methods.lin import cell

        result, curves, paths = cell(
            model, data, info, base, target, grid, method.get("paths", 100), seed, method["lin_aggregation"]
        )
        return result, curves, paths, []
    function = {
        "jones": wasserstein.run_manifest,
        "cp": matching,
        "clarke": clarke,
        "reimherr": risk_matching,
        "wiesenfarth": risk_matching,
        "morita": morita,
    }[method["name"]]
    try:
        with seed_scope(seed_scheme):
            result, curves, selected = function(model, data, info, base, target, method, grid, provider, seed)
    except (UndefinedMoment, UncertifiedMoment) as e:
        return (
            {
                "status": "undefined_moment" if isinstance(e, UndefinedMoment) else "uncertified_moment",
                "epss": None,
                "error": str(e),
                "failure_context": getattr(e, "context", {}),
            },
            [],
            [],
            provider.accuracy,
        )
    except InadmissiblePosterior as e:
        return (
            {
                "status": "inadmissible",
                "epss": None,
                "error": str(e),
                "failure_context": getattr(e, "context", {}),
            },
            [],
            [],
            provider.accuracy,
        )
    except NumericalFailure as e:
        return (
            {
                "status": "numerical_failure",
                "epss": None,
                "error": str(e),
                "failure_context": getattr(e, "context", {}),
                "numerical_failure_rate": 1.0,
            },
            [],
            [],
            provider.accuracy,
        )
    except Exception as error:
        error.posterior_accuracy = provider.accuracy
        raise
    return result, curves, selected, provider.accuracy

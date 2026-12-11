"""Jones EPSS: two-arm target-predictive augmentation and pathwise W2 matching."""
from priorlens.matching.bidirectional import matching
from priorlens.presets import SCALAR
from priorlens.matching.losses import Wasserstein


def _rule(impl):
    return "jones_source_faithful" if impl.name in SCALAR else "jones_source_adaptation_v2"


def _settings(provider,rule,reps):
    from priorlens.methods.registry import resolve_method
    s=provider.settings
    spec=resolve_method(dict(preset=rule,paths=reps,posterior_draws=s["posterior_draws"],
        projections=s.get("projections",Wasserstein.projections),projection_rule=Wasserstein.projection_rule,quantile_grid_size=s.get("jones_quantiles",2000)))
    return spec


def _output(output,detail):
    result,curve,paths = output
    if detail:
        for row in paths:
            m = row["signed_m"]
            detail.path(row["path"],m,abs(m),row["selected_direction"],row["selected_loss"])
        if detail.candidates:
            for row in curve:
                m = row["m"] if row["direction"]=="positive" else -row["m"]
                detail.candidate(row["path"],m,row["direction"],row["loss"])
    return {"epss":result["epss"]}


def estimate_targets(impl,data,info,baseline,targets,grid,reps,seed,provider,writers):
    """Evaluate multiple posterior targets on the same predictive paths."""
    rule = _rule(impl)
    spec=_settings(provider,rule,reps)
    outputs = matching(impl,data,info,baseline,targets[0],spec,
                       grid,provider,seed,bank=provider.predictive_bank(data,info,grid,reps) if hasattr(provider,"predictive_bank") else None,
                       other_targets=targets[1:])
    return rule, [_output(out,w) for out,w in zip(outputs,writers)]


def estimate(impl,data,info,baseline,target,grid,reps,seed,provider,detail=None):
    """Evaluate one compact-API cell, using the selected predictive law."""
    rule = _rule(impl)
    bank=provider.predictive_bank(data,info,grid,reps) if hasattr(provider,"predictive_bank") else None
    spec=_settings(provider,rule,reps)
    result = _output(matching(impl,data,info,baseline,target,spec,grid,provider,seed,
        bank=bank),detail)
    return rule,result


def run_manifest(model, data, info, base, target, method, grid, provider, seed):
    """Run the resolved Jones preset with the manifest's numerical settings."""
    return matching(model, data, info, base, target, method, grid, provider, seed)

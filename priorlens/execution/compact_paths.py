"""Admissibility and data paths shared across compact prior-grid cells."""
from priorlens.models.builtin import BuiltinModel
from priorlens.matching.path_policy import PathPolicy
from priorlens.matching.moments import check_target_moments


def prepare_paths(key, model, impl, data, baseline, interests, group, moment, grid, n,
        reps, seed, invalid_path_policy, max_path_redraws, bootstrap_orders, audit):
    """Prepare paths once per method, before visiting the individual prior locations.

    Return (deletion permutations, admissibility gate). CP uses the same
    retained subset in both arms; nested moment sampling uses the gate's
    risk bank. Unused components are None. A configured whole-path redraw
    replaces the sequence for every affected candidate and prior together.
    """
    orders = gate = None
    if key in {"coverage","moment"}:
        legacy = key=="moment" and moment.get("risk_invalid_policy")=="redraw_baseline_proper"
        policy = invalid_path_policy or ("redraw_whole_path" if legacy or (
            key=="moment" and model=="gaussian_scale" and moment["sampling"]=="bootstrap") else "error")
        if key=="coverage":
            priors = [baseline,*interests]
            req = {n-int(k):priors for k in grid}
            empirical = True
            if callable(getattr(impl,"check_posterior_admissibility",None)):
                for p in priors:
                    impl.check_posterior_admissibility(data,p)
        else:
            rh = moment["preset"]=="reimherr_project_bootstrap_v2"
            req = {(n+int(m) if rh else n-int(m)):([baseline] if rh else interests) for m in grid}
            req[n] = [*req[n],*(interests if rh else [baseline])]
            empirical = moment["sampling"]=="bootstrap"
            # Keep the historical NIG RNG stream for its conditional
            # bootstrap. An explicit unconditional policy overrides it.
            if policy=="error":
                moment.pop("risk_invalid_policy",None)
        audit_row = audit["path_admissibility"][key] = {}
        gate = PathPolicy(impl,data,req,policy,max_path_redraws,audit_row,empirical)
        if key=="moment":
            audit_row["bootstrap_stream"]="nested" if bootstrap_orders is None else "supplied_orders"
            if bootstrap_orders is not None:
                gate.set_bootstrap_orders(bootstrap_orders,reps,n,max(req))
            for count,priors in req.items():
                for p in priors:
                    order = 2 if moment["risk"]=="posterior_mse" else 1
                    for t in group:
                        if isinstance(impl,BuiltinModel):
                            check_target_moments(impl,data,p,t,order,sample_size=count)
                        elif count==0:
                            check_target_moments(impl,impl.subset(data,[]),p,t,order)
        if key=="coverage":
            orders = gate.permutations(n,reps,seed)
    return orders, gate

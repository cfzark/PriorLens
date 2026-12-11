"""Section 5 aliases, candidate ranges and random streams for the compact runner."""
from priorlens.presets import candidate_grid


def resolve_replay(model, methods, interest, paper_rep, ig_paper_rep, lupus_paper_rep,
        method_seeds, bootstrap_orders, seed, bootstrap_stream,
        invalid_path_policy, school_batch):
    """Resolve Section 5 replication IDs, seeds and path-policy overrides.

    The caller must still supply the matching observed or simulated dataset; this
    function does not generate observations.
    """
    geometry_rep=None
    if paper_rep is not None:
        if (type(paper_rep) is not int or not -1<=paper_rep<50 or method_seeds or bootstrap_orders is not None
                or seed!=20260312 or lupus_paper_rep is not None or ig_paper_rep is not None
                or set(methods)-{"coverage","moment","wasserstein"}):
            raise ValueError("Use paper_rep with the corresponding Section 5 data and without seed/path overrides")
        if model=="lupus_logistic":lupus_paper_rep=paper_rep
        elif model=="gaussian_scale" or (model=="eight_schools" and (interest or {}).get("family")=="ig_epsilon"):
            ig_paper_rep=paper_rep
        elif model in ("nig","eight_schools"):
            geometry_rep=paper_rep
            from priorlens.replay.paper_numerics import jones_seed,cohort_seed
            from priorlens.replay.seeds import seed as path_seed
            case="midge" if model=="nig" else "school"
            ss=dict(coverage=path_seed("subsample",case,paper_rep),
                    wasserstein=jones_seed(model,paper_rep,1.3 if model=="nig" else .25),
                    moment=cohort_seed(paper_rep+1 if model=="nig" else max(0,paper_rep),"risk_data","shared"))
            method_seeds={k:ss[k] for k in methods}
            if model=="nig":
                if "moment" in methods:bootstrap_stream="midge_prefix"
                if {"coverage","moment"}.intersection(methods): invalid_path_policy="redraw_whole_path"
            else:school_batch=True
        else:raise ValueError("No Section 5 replay for this model")
    return geometry_rep, ig_paper_rep, lupus_paper_rep, method_seeds, bootstrap_stream, invalid_path_policy, school_batch


def candidate_sizes(key, candidates, model, n, scale_only, paper_rep, ig_paper_rep,
        lupus_paper_rep):
    """Resolve ordinary or replay candidate sizes, preserving explicit restrictions."""
    supplied = candidates.get(key) if isinstance(candidates,dict) else candidates
    if paper_rep is not None:
        rmin=(-n if scale_only else -3 if model=="nig" else -7 if model=="eight_schools" else -20)
        cmax=n if scale_only or model=="eight_schools" else 7 if model=="nig" else 20
        domain=range(rmin,21) if key=="moment" else range(1+(cmax if key=="coverage" else 20))
        if supplied is None: supplied=domain
        elif not set(supplied).issubset(domain):raise ValueError("Candidates outside the Section 5 production grid")
    grid = candidate_grid(key,supplied,n,model)
    if (ig_paper_rep is not None or lupus_paper_rep is not None) and max(abs(grid))>20:
        raise ValueError("Paper replay uses augmentation/offset magnitudes through 20")
    return supplied, grid

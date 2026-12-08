"""One public job: compare priors for one observed dataset and posterior target."""
from contextlib import ExitStack
from pathlib import Path
import json
from time import perf_counter, process_time
import numpy as np
import pandas as pd
import yaml
from priorlens.core import Coordinate, TargetSpec, UndefinedMoment, digest, seed_for, seed_scope, write_json
from priorlens.matching.moments import check_target_moments
from priorlens.inference.provider import PosteriorProvider, load_adapter
from priorlens.methods.registry import resolve_method, risk_matching
from priorlens.matching.risk_selection import signed_minimum
from priorlens.models.builtin import BuiltinModel
from priorlens.methods.clarke_exact import EmpiricalSearch, VARIANTS, paper_cell
from priorlens.methods import lin_kl, wasserstein
from priorlens.methods.coverage import deletion, regional_deletion
from priorlens.execution.details import DetailArchive
from priorlens.methods.moment import moment_options
from priorlens.matching.path_policy import PathPolicy
from priorlens.methods.curvature import builtin_curve, predictive_curve
from priorlens.presets import METHODS, MODELS, SCALAR, locations, prior_at
from priorlens.inference.stan_rows import StanRows


def epss(data=None, *, config=None, **options):
    """Return a DataFrame. YAML paths are relative to the YAML, not the shell."""
    settings = {}
    if config:
        path = Path(config).resolve()
        settings = yaml.safe_load(path.read_text())
        if not isinstance(settings, dict):
            raise ValueError("Expected a YAML mapping")
        for key in ("data","stan","adapter","output"):
            if key in settings:
                settings[key] = path.parent/settings[key]
    if data is not None:
        options["data"] = data
    if "targets" in options and "target" not in options:
        settings.pop("target", None)
    if "target" in options and "targets" not in options:
        settings.pop("targets", None)
    if "location_grid" in options and "location" not in options:
        settings.pop("location", None)
        settings.pop("step", None)
    if "location" in options and "location_grid" not in options:
        settings.pop("location_grid", None)
    settings.update(options)
    if settings.get("paper_rep") is not None:
        if settings.get("seed_scheme","sha256_64_v2")!="sha256_64_v2":
            raise ValueError("paper_rep uses the production 64-bit seed scheme")
        settings["seed_scheme"]="sha256_64_v2"
    if any(str(k).startswith("_") for k in settings):
        raise ValueError("Private execution options cannot be supplied")
    return _run(**settings, _request=settings)


def _grid(method, values, n, model):
    low = 4 if model == "nig" and method == "moment" else 2 if model in {"nig","eight_schools"} else 1
    if values is None:
        values = {"coverage":range(n-low+1), "wasserstein":range(n),
                  "moment":range(low-n,n), "curvature":range(401),
                  "clarke":range(2 if model=="normal_known" else 1,9),"lin":range(1-n,n)}[method]
    values = list(values)
    if not values or any(type(m) is not int for m in values) or values != sorted(set(values)):
        raise ValueError("candidates must be increasing distinct integers")
    if method not in {"moment","lin"} and values[0]<0 or method == "coverage" and values[-1]>n or method=="lin" and max(map(abs,values))>=n:
        raise ValueError("Invalid candidates for this method and sample size")
    if method=="clarke" and values[0]<1:
        raise ValueError("Clarke searches positive pseudo-sample sizes")
    if method!="clarke" and 0 not in values:
        raise ValueError("Include 0 (the no-change candidate)")
    return np.asarray(values)


def _run(*, seed_scheme="sha256_64_v2", **kwargs):
    with seed_scope(seed_scheme):
        return _run_cells(seed_scheme=seed_scheme, **kwargs)


def _run_cells(data, model=None, method="coverage", location=None, step=None, target=None, targets=None,
         interest=None, baseline=None, field=None, model_options=None, moment_style="reimherr",
         candidates=None, reps=100, seed=20260312, output=None, stan=None, adapter=None,
         row_fields=("y",), reference=None, sampling=None, loss=None, varying_side=None, theta_star=None,
         epsilon_prior=None, epsilon_field=None, curvature_step=None, epsilon_c=None,
         clarke_variant=None, clarke_alpha=None, lin_aggregation=None, details="summary",
         invalid_path_policy=None, max_path_redraws=1000, workers=1, location_grid=None,
         method_seeds=None, seed_scheme=None, lupus_count_cache=False, bootstrap_orders=None,
         bootstrap_stream="nested", school_batch=False, lupus_paper_rep=None, ig_paper_rep=None,
         posterior_draws=4096, paper_rep=None, _request=None, _chunk=None):
    from priorlens.execution.parallel import worker_count, parallel_grid
    started = perf_counter()
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    methods = [method] if isinstance(method,str) else list(method)
    if type(posterior_draws) is not int or posterior_draws<2:
        raise ValueError("posterior_draws must be an integer >= 2")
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
    if targets is not None:
        if target is not None or not isinstance(targets,(tuple,list)) or not targets:
            raise ValueError("Use target or a nonempty targets list, not both")
        if not set(methods) <= {"coverage","wasserstein","moment"}:
            raise ValueError("Grouped targets support coverage, wasserstein and moment")
        if len(targets)>1 and "moment" in methods and reference is not None and not isinstance(reference,str):
            raise ValueError("Use baseline_mean or separate target calls for explicit risk references")
        target = targets[0]
    if not methods or len(set(methods)) != len(methods) or not set(methods)<=METHODS.keys():
        raise ValueError(f"Choose distinct methods from {list(METHODS)}")
    if invalid_path_policy not in (None,"error","redraw_whole_path"):
        raise ValueError("invalid_path_policy must be error or redraw_whole_path")
    if type(max_path_redraws) is not int or max_path_redraws<0:
        raise ValueError("max_path_redraws must be a nonnegative integer")
    if (invalid_path_policy is not None or max_path_redraws!=1000) and not {"coverage","moment"}.intersection(methods):
        raise ValueError("Path admissibility options apply to coverage or moment only")
    if details not in ("summary", "paths", "candidates"):
        raise ValueError("details must be summary, paths or candidates")
    if details != "summary" and output is None:
        raise ValueError("Path/candidate archives require a fresh output directory")
    if details == "paths" and not set(methods) & {"coverage","wasserstein","lin"}:
        raise ValueError("No method selected has pathwise optima; use details='candidates'")
    if moment_style not in {"reimherr","wiesenfarth"} or moment_style!="reimherr" and "moment" not in methods:
        raise ValueError("moment_style applies only to moment: reimherr or wiesenfarth")
    if "moment" not in methods and any(x is not None for x in (reference, sampling, loss, varying_side, theta_star)):
        raise ValueError("reference, sampling, loss, varying_side and theta_star apply only to moment")
    budgets = list(reps) if isinstance(reps,(tuple,list)) else [reps]*len(methods)
    if len(budgets)!=len(methods) or any(type(v) is not int or v<1 for v in budgets):
        raise ValueError("reps must be a positive integer or one positive integer per method, in method order")
    by_method = dict(zip(methods,budgets))
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("Use an unsigned 32-bit default seed")
    if method_seeds is not None and (not isinstance(method_seeds,dict) or set(method_seeds)-set(methods)
            or any(type(s) is not int or not 0<=s<2**64 for s in method_seeds.values())):
        raise ValueError("method_seeds must map selected methods to unsigned 64-bit seeds")
    seeds = {key:(method_seeds or {}).get(key,seed) for key in methods}
    if type(lupus_count_cache) is not bool or lupus_count_cache and model!="lupus_logistic":
        raise ValueError("lupus_count_cache applies only to lupus_logistic")
    if lupus_paper_rep is not None:
        if (type(lupus_paper_rep) is not int or not -1<=lupus_paper_rep<=24 or model!="lupus_logistic"
                or set(methods)-{"coverage","wasserstein","moment"} or bootstrap_orders is not None or method_seeds or seed!=20260312):
            raise ValueError("lupus_paper_rep uses fixed Section 5.4 streams; do not override seeds or paths")
        lupus_count_cache=True
        if "coverage" in methods:
            from priorlens.replay.seeds import seed as path_seed
            seeds["coverage"]=path_seed("subsample","lupus",lupus_paper_rep)
    if type(school_batch) is not bool or school_batch and model!="eight_schools":
        raise ValueError("school_batch applies only to eight_schools")
    if bootstrap_orders is not None and "moment" not in methods:
        raise ValueError("bootstrap_orders requires moment matching")
    if bootstrap_stream not in ("nested","midge_prefix") or (bootstrap_stream=="midge_prefix" and
            (model!="nig" or "moment" not in methods or bootstrap_orders is not None)):
        raise ValueError("midge_prefix applies only to NIG nested bootstrap generation, without supplied orders")
    if isinstance(candidates,dict) and set(candidates)-set(methods):
        raise ValueError("Unknown candidate mapping key")
    if not isinstance(data,dict):
        data = json.loads(Path(data).read_text())
    options = dict(model_options or {})
    if model is None and stan:
        model = "stan"
    if "lin" in methods:
        if model not in lin_kl.MODELS:
            raise ValueError("KL-based Lin supports the three built-in scalar conjugate models")
        lin_aggregation=lin_kl.ORDERS[0] if lin_aggregation is None else lin_aggregation
        if lin_aggregation not in lin_kl.ORDERS: raise ValueError(f"Choose lin_aggregation from {lin_kl.ORDERS}")
    elif lin_aggregation is not None:
        raise ValueError("lin_aggregation requires method lin")
    if "clarke" in methods:
        if model not in {"normal_known","poisson_gamma"}:
            raise ValueError("Public paper Clarke supports normal_known and poisson_gamma; see legacy presets for other models")
        clarke_variant = "full" if clarke_variant is None else clarke_variant
        clarke_alpha = .05 if clarke_alpha is None else clarke_alpha
        if clarke_variant not in VARIANTS or (model=="poisson_gamma" and clarke_variant!="full"):
            raise ValueError("Choose full, baseline_only or each_own for Gaussian; full for Poisson")
    elif clarke_variant is not None or clarke_alpha is not None:
        raise ValueError("clarke_variant and clarke_alpha apply only to Clarke")
    builtin_curvature = "curvature" in methods and model in SCALAR | {"nig","lupus_logistic"}
    if epsilon_c is not None and not builtin_curvature:
        raise ValueError("epsilon_c applies only to built-in curvature presets; custom curvature uses epsilon_prior")
    if builtin_curvature:
        if epsilon_c is None:
            epsilon_c = 10000
        # PyYAML can read scientific notation such as 5e6 as a string.
        if not isinstance(epsilon_c,(int,float,np.integer,np.floating,str)) or isinstance(epsilon_c,bool):
            raise ValueError("epsilon_c must be a finite number greater than 1")
        try:
            epsilon_c = float(epsilon_c)
        except (ValueError, OverflowError) as exc:
            raise ValueError("epsilon_c must be a finite number greater than 1") from exc
        if not np.isfinite(epsilon_c) or epsilon_c <= 1:
            raise ValueError("epsilon_c must be a finite number greater than 1")
    if any(x is not None for x in (epsilon_prior,epsilon_field,curvature_step)) and (
            "curvature" not in methods or model in MODELS or not adapter):
        raise ValueError("Explicit epsilon_prior/epsilon_field/curvature_step require custom adapter curvature")
    if model not in MODELS and "curvature" in methods and adapter and not isinstance(epsilon_prior,dict):
        raise ValueError("Custom curvature requires an explicit epsilon_prior, distinct from the posterior-matching baseline")
    if model in MODELS:
        if stan or adapter:
            raise ValueError("Use either a built-in model or custom Stan, not both")
        default_target, default_field, ip, bp = MODELS[model]
        if model == "beta_binomial":
            options.setdefault("trials",1)
        if set(options)-({"sigma"} if model=="normal_known" else {"trials"} if model=="beta_binomial" else set()):
            raise ValueError("Unexpected model_options for built-in model")
        if "trials" in options and (type(options["trials"]) is not int or options["trials"]<1) or "sigma" in options and not (np.isfinite(options["sigma"]) and options["sigma"]>0):
            raise ValueError("trials must be a positive integer and sigma a positive standard deviation")
        interest, baseline = (ip if interest is None else interest), (bp if baseline is None else baseline)
        if interest.get("family")=="ig_epsilon":
            default_field="epsilon"
            if "epsilon" not in interest and (location_grid is not None or location is not None):
                interest={"epsilon":1.,**interest}
        target, field = target or default_target, field or default_field
    elif not (stan and Path(stan).is_file() and target and field and interest and (baseline or methods==["curvature"])):
        raise ValueError(f"Choose one of {list(MODELS)}, or supply stan, target, field, interest and (except for curvature alone) baseline")
    elif not adapter and methods!=["coverage"]:
        raise ValueError("Stan alone supports observed-row coverage; predictive and risk methods need a model adapter. Custom curvature is not inferred.")
    elif model not in MODELS and not adapter and invalid_path_policy=="redraw_whole_path":
        raise ValueError("Stan alone cannot certify mathematical propriety; supply an adapter for redraw_whole_path")
    def parse_target(raw):
        if isinstance(raw,dict):
            return TargetSpec.parse(raw)
        names = [raw] if isinstance(raw,str) else list(raw)
        coords = [Coordinate(v[4:],"log",reference=10) if (model,v) in {("eight_schools","log_tau"),("gaussian_scale","log_sigma")} else Coordinate(v) for v in names]
        return TargetSpec("+".join(names),tuple(coords))
    group = [parse_target(t) for t in (targets or [target])]
    target = group[0]
    if len({t.id for t in group}) != len(group):
        raise ValueError("Grouped targets must have distinct IDs")
    if any(t.focal_unit_id for t in group):
        raise ValueError("Use the legacy focal-school workflow for focal targets")
    # A flat target has no location. It can still be compared as one pair.
    fixed = model in MODELS and interest.get("family") in {"flat","jeffreys"}
    if isinstance(location,(tuple,list)) and len(location)>2 and location_grid is None:
        location_grid,location=location,None
    if fixed and (location is not None or step is not None or location_grid is not None):
        raise ValueError("A flat/Jeffreys target has no prior location to vary")
    if location_grid is not None:
        if location is not None or step is not None or not isinstance(location_grid,(list,tuple)) or not location_grid:
            raise ValueError("Use a nonempty location_grid instead of location and step")
        if any(isinstance(v,(tuple,list)) for v in location_grid):
            raise ValueError("location_grid must be a flat list")
        locs = [locations(v)[0] for v in location_grid]
        if len(set(locs))!=len(locs):
            raise ValueError("location_grid must contain distinct finite numbers")
    else:
        locs = [None] if fixed else locations(prior_at(interest,field) if location is None else location,step)
    interests = [interest if fixed else prior_at(interest,field,loc) for loc in locs]
    scale_only = model=="gaussian_scale" or (model=="eight_schools" and
        any(p.get("family")=="ig_epsilon" for p in [baseline,*interests]))
    if scale_only:
        from priorlens.models.scale_prior import ScaleModel, ScaleProvider, resolve_prior
        if set(methods)-{"coverage","wasserstein","moment"}:
            raise ValueError("The independent-scale preset supports coverage, wasserstein and moment")
        interests = [resolve_prior(p,model) for p in interests]
        baseline = resolve_prior(baseline,model)
        if school_batch:
            raise ValueError("school_batch is for the Section 5.3 model; IG empty endpoints use the exact prior")
    if ig_paper_rep is not None:
        if (not scale_only or type(ig_paper_rep) is not int or not 0<=ig_paper_rep<50 or method_seeds or seed!=20260312
                or bootstrap_orders is not None or interests[0]["tau_kind"]!="ig_variance" or baseline["tau_kind"]!="half_t"
                or any(by_method[k]>(1000 if k=="moment" else 500) for k in methods)
                or len(group)!=1 or group[0].dimension!=1):
            raise ValueError("ig_paper_rep requires the marginal IG target vs half-t baseline, original seeds and at most the paper's path budgets")
        coord=group[0].coordinates[0]
        if (coord.transform!="log" or coord.reference!=10 or coord.scale!=1
                or baseline["tau_df"]!=4 or any(p["mu_mean"]!=0 or p["mu_sd"]!=25 for p in [baseline,*interests])):
            raise ValueError("Section 5.1 replay uses log(scale/10), half-t4, and independent N(0,25^2) mean priors")
        from priorlens.replay import ig_replay
        if "coverage" in seeds: seeds["coverage"]=ig_replay.cp_seed(model,ig_paper_rep)
    if geometry_rep is not None or lupus_paper_rep is not None:
        from priorlens.replay.paper_numerics import float_prior
        baseline=float_prior(baseline)
        interests=[float_prior(p) for p in interests]
    records = []
    dest = Path(output) if output is not None else None
    if dest: dest.mkdir(parents=True,exist_ok=False)
    audit = dict(model=model,methods=methods,field=field,locations=locs,interest=interest,baseline=baseline,
                 target=vars(target)|{"coordinates":[vars(c) for c in target.coordinates]},seed=seed,
                 reps=reps,reps_by_method=by_method,method_seeds=seeds,seed_scheme=seed_scheme,
                 paper_rep=paper_rep,posterior_draws=posterior_draws,
                 resolved_interests=interests,details=details,moment_style=moment_style,model_options=options,data_checksum=digest(data),
                 stan_sha256=None,row_fields=list(row_fields),candidates={},rules={},path_admissibility={})
    try:
        if targets is not None:
            audit["targets"] = [vars(t)|{"coordinates":[vars(c) for c in t.coordinates]} for t in group]
            del audit["target"]
        count = worker_count(workers, len(methods)*len(locs))
        if count > 1 and stan and not adapter:
            raise ValueError("Stan-only EPSS compiles one model per call: use workers=1 or a Python adapter")
        if _chunk is None:
            audit["execution"] = dict(workers_requested=workers, workers=count)
        if count > 1:
            # All children see the original (full) grid, even for a restricted chunk.
            frame = parallel_grid(dict(_request, data=data), methods, locs, count, dest, audit)
            audit["execution"]["wall_seconds"] = perf_counter()-started
            if dest:
                write_json(dest/"settings.json",audit)
                frame.to_csv(dest/"epss.csv",index=False)
            return frame
        with ExitStack() as stack:
            archive = DetailArchive(stack,dest,details) if details != "summary" else None
            if stan:
                import hashlib
                audit["stan_sha256"] = hashlib.sha256(Path(stan).read_bytes()).hexdigest()
            if model in MODELS:
                impl = ScaleModel(model) if scale_only else BuiltinModel(model,**options)
            elif adapter:
                impl = load_adapter(dict(adapter=adapter,stan=stan,options=options),curvature_only=methods==["curvature"])
                audit["adapter_sha256"] = hashlib.sha256(Path(adapter).read_bytes()).hexdigest()
            else:
                impl = StanRows(stan,data,row_fields,stack)
            if not isinstance(impl,StanRows):
                data = impl.validate_data(data)
                if methods != ["curvature"]: impl.validate_prior(baseline)
                for p in interests: impl.validate_prior(p)
                if not {c.variable for t in group for c in t.coordinates}<=set(impl.variables):
                    raise ValueError(f"Choose target coordinates from {impl.variables}")
            n = len(data["y"])
            if geometry_rep is not None and n!=(9 if model=="nig" else 8):
                raise ValueError("Section 5.2/5.3 replay requires nine midges or eight schools")
            if lupus_paper_rep is not None and (n!=55 or len(np.unique(data["x"]))!=5 or
                    any(t.dimension!=1 or t.coordinates[0]!=Coordinate("beta1") for t in group)):
                raise ValueError("Section 5.4 replay requires 55 patients, five predictor levels and the natural slope")
            if n < 2 and methods != ["curvature"]: raise ValueError("EPSS requires at least two observed units")
            moment = (moment_options(moment_style, impl, target, reference, sampling, loss, varying_side, theta_star)
                      if "moment" in methods else None)
            settings = dict(backend="importance",sobol_power=15,sobol_max_power=15) if adapter else dict(backend="optimized")
            if model=="lupus_logistic":
                settings = dict(backend="importance",sobol_power=18,sobol_max_power=18,lupus_paper_is18=True)
                if lupus_count_cache: settings["lupus_count_cache"]=True
                if lupus_paper_rep is not None: settings["lupus_paper_rep"]=lupus_paper_rep
            if scale_only:
                for t in group: impl.validate_scale_target(t)
                if model=="eight_schools": settings.update(school_grid_size=3201)
                settings["jones_quantiles"]=8000
                settings["bounded_scale_measures"]=True
                if ig_paper_rep is not None:
                    if n!=(8 if model=="eight_schools" else 20):
                        raise ValueError("IG paper replay expects eight schools or 20 Gaussian observations")
                    settings["ig_paper_rep"]=ig_paper_rep
            settings["posterior_draws"]=posterior_draws
            if geometry_rep is not None:settings["geometry_rep"]=geometry_rep
            if school_batch or (ig_paper_rep is not None and model=="eight_schools"):
                settings.update(school_engine="batched",school_batch_size=16,school_cache_by_data=True,
                    school_cache_size=256,school_grid_size=3201 if scale_only else 801,school_cache_quantiles=True,
                    school_quantile_engine="vectorized_newton")
            audit["inference"] = dict(backend="bridgestan_importance",sobol_power=12) if isinstance(impl,StanRows) else settings
            if methods == ["curvature"]: audit["inference"] = dict(backend="no_posterior_fit")
            if builtin_curvature: audit["curvature"] = dict(epsilon_c=epsilon_c)
            if epsilon_prior is not None:
                audit["curvature"] = dict(epsilon_field=epsilon_field, curvature_step=curvature_step,
                    derivatives="checked_central_differences", sampling="target_prior_predictive_nested", cells=[])
            for key in methods:
                if _chunk is not None and key != _chunk[0]:
                    continue
                reps,seed=by_method[key],seeds[key]
                shared_provider=None
                provider_type=ScaleProvider if scale_only else PosteriorProvider
                if lupus_count_cache and key in {"moment","wasserstein","coverage"}:
                    from priorlens.inference.count_provider import CountProvider
                    shared_provider=CountProvider(impl,settings,seed,data,baseline,method=key)
                supplied = candidates.get(key) if isinstance(candidates,dict) else candidates
                if paper_rep is not None:
                    rmin=(-n if scale_only else -3 if model=="nig" else -7 if model=="eight_schools" else -20)
                    cmax=n if scale_only or model=="eight_schools" else 7 if model=="nig" else 20
                    domain=range(rmin,21) if key=="moment" else range(1+(cmax if key=="coverage" else 20))
                    if supplied is None: supplied=domain
                    elif not set(supplied).issubset(domain):raise ValueError("Candidates outside the Section 5 production grid")
                grid = _grid(key,supplied,n,model)
                if (ig_paper_rep is not None or lupus_paper_rep is not None) and max(abs(grid))>20:
                    raise ValueError("Paper replay uses augmentation/offset magnitudes through 20")
                if key=="lin":
                    lin_kl.validate_target(impl,target)
                    bank=lin_kl.predictive_totals(impl,data,baseline,reps,seed)
                    audit["lin"]=dict(aggregation=lin_aggregation,tie="min_abs_split_zero",
                        sampling="baseline_joint_ppd_nested",paired_across_prior_locations=True)
                if key=="clarke":
                    search = EmpiricalSearch(data["y"],grid,model)
                    audit["clarke"] = dict(variant=clarke_variant,alpha=clarke_alpha,
                        tie="smallest_m",enumeration="empirical_multisets_with_replacement",
                        rendering_cap_applied=False)
                # Restrict only auto-generated ranges by known mathematical
                # moment conditions. User-supplied impossible grids must fail.
                if supplied is None and key=="moment" and model=="nig":
                    reimherr = moment["preset"]=="reimherr_project_bootstrap_v2"
                    varying = [baseline] if reimherr else [interest if fixed else prior_at(interest,field,v) for v in locs]
                    def valid_offsets(t):
                        valid = []
                        for m in grid:
                            try:
                                for p in varying:
                                    check_target_moments(impl,data,p,t,2 if moment["risk"]=="posterior_mse" else 1,
                                        sample_size=int(n+m if reimherr else n-m))
                            except UndefinedMoment:
                                continue
                            valid.append(m)
                        return valid
                    valid = valid_offsets(target)
                    if any(valid_offsets(t)!=valid for t in group[1:]):
                        raise ValueError("Targets have different automatic moment grids; use an explicit admissible grid or separate calls")
                    if 0 not in valid:
                        raise ValueError("The full-data NIG target lacks the moment required by this method")
                    grid = np.asarray(valid)
                audit["candidates"][key] = grid.tolist()
                orders = gate = None
                if key in {"coverage","moment"}:
                    legacy = key=="moment" and moment.get("risk_invalid_policy")=="redraw_baseline_proper"
                    policy = invalid_path_policy or ("redraw_whole_path" if legacy or (
                        key=="moment" and model=="gaussian_scale" and moment["sampling"]=="bootstrap") else "error")
                    if key=="coverage":
                        priors = [baseline,*interests]
                        req = {n-int(k):priors for k in grid}
                        if geometry_rep is not None and model=="nig":req[2]=priors
                        empirical = True
                        if callable(getattr(impl,"check_posterior_admissibility",None)):
                            for p in priors:
                                impl.check_posterior_admissibility(data,p)
                    else:
                        rh = moment["preset"]=="reimherr_project_bootstrap_v2"
                        req = {(n+int(m) if rh else n-int(m)):([baseline] if rh else interests) for m in grid}
                        req[n] = [*req[n],*(interests if rh else [baseline])]
                        if geometry_rep is not None and rh and model=="nig":req[6]=[baseline]
                        empirical = moment["sampling"]=="bootstrap"
                        # Keep the historical NIG RNG stream for its conditional
                        # bootstrap. An explicit unconditional policy overrides it.
                        if policy=="error":
                            moment.pop("risk_invalid_policy",None)
                    audit_row = audit["path_admissibility"][key] = {}
                    gate = PathPolicy(impl,data,req,policy,max_path_redraws,audit_row,empirical)
                    if geometry_rep is not None and key=="moment":
                        gate.paper_sizes=[6 if model=="nig" else 1,n+20]
                    if key=="moment":
                        if ig_paper_rep is not None:
                            if not empirical or not rh or (model=="gaussian_scale" and policy!="redraw_whole_path"):
                                raise ValueError("IG risk replay requires nested baseline-varying bootstrap with the paper admissibility policy")
                            from priorlens.replay.ig_replay import risk_orders
                            bootstrap_orders,events=risk_orders(data,model,ig_paper_rep,reps,max_path_redraws)
                            audit_row.update(rejections=events,rejected=len(events))
                        if lupus_paper_rep is not None:
                            if not rh or not empirical or max(req)>n+20:
                                raise ValueError("Section 5.4 moment replay uses nested baseline-varying bootstrap through N+20")
                            bootstrap_orders=shared_provider.rng("bootstrap").integers(n,size=(reps,n+20))
                        if bootstrap_stream=="midge_prefix":
                            if not legacy or baseline.get("family")!="jeffreys" or policy!="redraw_whole_path":
                                raise ValueError("midge_prefix requires a varying Jeffreys baseline and conditional bootstrap")
                            gate.prefix_paths=reps
                        audit_row["bootstrap_stream"]=bootstrap_stream if bootstrap_orders is None else "supplied_orders"
                        if ig_paper_rep is not None: audit_row["bootstrap_stream"]="section51_generated"
                        if lupus_paper_rep is not None: audit_row["bootstrap_stream"]="section54_generated"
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
                indices = range(len(locs)) if _chunk is None else range(_chunk[1], _chunk[2])
                for index in indices:
                    loc,info = locs[index],interests[index]
                    if shared_provider is not None:
                        shared_provider.accuracy.clear()
                        shared_provider.hits=0
                    start = process_time()
                    if len(group)>1:
                        provider = None if isinstance(impl,StanRows) else shared_provider or provider_type(impl,settings)
                        writers = [archive.cell(key,t.id,loc) if archive else None for t in group]
                        if key=="moment":
                            results = []
                            for t,w in zip(group,writers):
                                rule,result = _estimate(key,impl,data,info,baseline,t,grid,reps,seed,
                                    moment,provider,epsilon_c,w,orders,gate)
                                audit.setdefault("moment_targets",{})[t.id] = _moment_audit(result,moment)
                                results.append({"epss":result["epss"]})
                        else:
                            rule,results = _group_cell(key,impl,data,info,baseline,group,grid,reps,seed,
                                                       provider,writers,orders)
                        _record_is18(audit,key,loc,provider)
                        elapsed = process_time()-start
                        for t,res in zip(group,results):
                            records.append(dict(method=METHODS[key],target=t.id,location=loc,**res,
                                                rule=rule,cell_cpu_seconds=elapsed))
                        audit["rules"][key] = rule
                        continue
                    detail = archive.cell(key,target.id,loc) if archive else None
                    if key=="lin":
                        result,_,_=lin_kl.cell(impl,data,info,baseline,target,grid,reps,seed,lin_aggregation,bank,
                                               on_paths=detail.lin if detail else None)
                        rule="lin_kl_"+lin_aggregation
                    elif key=="clarke":
                        result,curve,_ = paper_cell(impl,data,info,baseline,target,grid,clarke_variant,clarke_alpha,prepared=search)
                        if detail and detail.candidates:
                            for row in curve:
                                detail.candidate(None,row["m"],"",row["loss"])
                        rule = "empirical_clarke_"+clarke_variant
                    elif key=="curvature" and epsilon_prior is not None:
                        weak = prior_at(epsilon_prior,epsilon_field,loc) if epsilon_field else epsilon_prior
                        result = predictive_curve(impl,data,info,weak,target,grid,reps,seed,curvature_step)
                        if detail and detail.candidates:
                            for row in result["diagnostics"]["curve"]:
                                detail.candidate(None,row["m"],"",row["loss"])
                        rule = "morita_2008_prior_predictive_" + result["diagnostics"]["scope"]
                        audit["curvature"]["cells"].append(dict(location=loc,**result["diagnostics"]))
                    else:
                        provider = None if isinstance(impl,StanRows) else shared_provider or provider_type(impl,settings)
                        rule, result = _estimate(key, impl, data, info, baseline, target, grid,
                                                 reps, seed, moment, provider, epsilon_c, detail, orders, gate)
                        _record_is18(audit,key,loc,provider)
                    if key == "moment":
                        audit["moment"] = _moment_audit(result,moment)
                    audit["rules"][key] = rule
                    records.append(dict(method=METHODS[key],target=target.id,location=loc,epss=result["epss"],
                                        rule=rule,cpu_seconds=process_time()-start,
                                        **{k:result[k] for k in ("mean_min_loss","match_bracketed") if k in result},
                                        **({k:result[k] for k in lin_kl.ORDERS} if key=="lin" else {}),
                                        **({k:result[k] for k in ("min_kl","best_sum","status")} if key=="clarke" else {})))
        frame = pd.DataFrame(records)
        if _chunk is None:
            audit["execution"]["wall_seconds"] = perf_counter()-started
        frame.attrs["settings"] = audit
        if dest and _chunk is None:
            write_json(dest/"settings.json",audit)
            frame.to_csv(dest/"epss.csv",index=False)
        return frame
    except Exception as e:
        if _chunk is not None:
            e.priorlens_settings = audit
        if dest: write_json(dest/"failure.json",dict(settings=audit,error=str(e),context=getattr(e,"context",{})))
        raise


def _record_is18(audit,key,location,provider):
    if provider is None or not provider.settings.get("lupus_paper_is18") or key=="curvature":
        return
    fits = provider.accuracy
    audit.setdefault("lupus_is18_cells",[]).append(dict(method=key,location=location,n_fits=len(fits),
        **({"cache_hits":provider.hits} if hasattr(provider,"hits") else {}),
        k_only_warnings=sum(bool(a["k_warning"]) for a in fits),
        warning_fits=[dict(fit_key=a["posterior_key"],seed=a["seed"],pareto_k=a["pareto_k"])
                      for a in fits if a["k_warning"]]))


def _moment_audit(result,moment):
    components = result["risk_components"]
    return {k:components[k] for k in ("sampling","loss","target_reference","target_reference_source","theta_star",
             "theta_star_source","matching","coupling","aggregation","selection")} | {
             "varying_side":"baseline" if moment["preset"].startswith("reimherr") else "target"}


def _group_cell(key,impl,data,info,baseline,targets,grid,reps,seed,provider,writers,orders):
    if key=="wasserstein":
        return wasserstein.estimate_targets(impl,data,info,baseline,targets,grid,reps,seed,provider,writers)
    rule = "two_arm_subsample_central95_H1_symmetric"
    # Preserve the analytic one-dimensional coverage route when available.
    results = [None]*len(targets)
    regional = []
    for j,t in enumerate(targets):
        if impl.name in SCALAR and t.dimension==1 and t.coordinates[0].transform=="identity":
            results[j] = deletion(impl,data,info,baseline,t,grid,reps,seed,None,writers[j],orders=orders)
        else:
            regional.append(j)
    if regional:
        def measures(d,p):
            s = seed_for(seed,"fit",digest(d),digest(p)) % (2**32-1)
            ts = [targets[j] for j in regional]
            if provider is None:
                return impl.measures(d,p,ts,s)
            post = provider.fit(d,p,s)
            if len(provider.cache)>256: provider.cache.popitem(last=False)
            return [post.target(t,provider.settings["posterior_draws"],s) for t in ts]
        cross=None
        if provider is not None and ("geometry_rep" in provider.settings or "lupus_paper_rep" in provider.settings
                or impl.name=="eight_schools" and "ig_paper_rep" in provider.settings):
            from priorlens.replay.paper_numerics import cp_tools
            s=provider.settings
            case=("midge" if impl.name=="nig" else "lupus" if impl.name=="lupus_logistic" else
                  "igschool" if "ig_paper_rep" in s else "school")
            measures,cross=cp_tools(provider,data,[targets[j] for j in regional],
                s.get("geometry_rep",s.get("lupus_paper_rep",s.get("ig_paper_rep"))),case)
        output = regional_deletion(impl,data,info,baseline,grid,orders,measures,[writers[j] for j in regional],cross=cross)
        for j,value in zip(regional,output):
            results[j] = value
    return rule,results


def _estimate(key, impl, data, info, baseline, target, grid, reps, seed, moment, provider, epsilon_c, detail=None,
              orders=None, gate=None):
    """Dispatch one cell without changing the inputs or the path law."""
    def measure(d,p):
        s = seed_for(seed,"fit",digest(d),digest(p)) % (2**32-1)
        if provider is None: return impl.measure(d,p,target,s)
        post = provider.fit(d,p,s)
        if len(provider.cache)>256: provider.cache.popitem(last=False)
        return post.target(target,provider.settings["posterior_draws"],s)
    if key=="coverage":
        if provider is not None and impl.name=="gaussian_scale" and "ig_paper_rep" in provider.settings:
            from priorlens.replay.ig_replay import gaussian_cp
            return "two_arm_subsample_central95_H1_symmetric",gaussian_cp(provider,data,info,baseline,grid,orders,detail)
        if provider is not None and ("geometry_rep" in provider.settings or "lupus_paper_rep" in provider.settings
                or impl.name=="eight_schools" and "ig_paper_rep" in provider.settings):
            rule,results=_group_cell(key,impl,data,info,baseline,[target],grid,reps,seed,provider,[detail],orders)
            return rule,results[0]
        result = deletion(impl,data,info,baseline,target,grid,reps,seed,measure,detail,orders=orders)
        rule = "two_arm_subsample_central95_H1_symmetric"
    elif key=="wasserstein":
        return wasserstein.estimate(impl,data,info,baseline,target,grid,reps,seed,provider,detail)
    elif key=="moment":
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
    else:
        result,curve = builtin_curve(impl,data,info,target,grid,provider,seed,epsilon_c)
        if detail and detail.candidates:
            for row in curve:
                detail.candidate(None,row["m"],"",row["loss"])
        rule = f"pre_data_curvature_c{int(epsilon_c) if epsilon_c.is_integer() else epsilon_c}"
    return rule, result

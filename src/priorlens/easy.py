"""One public job: compare priors for one observed dataset and posterior target."""
from contextlib import ExitStack
from pathlib import Path
import json
from time import process_time
import numpy as np
import pandas as pd
import yaml
from scipy.special import expit
from prioreffect_v2.core import Coordinate, TargetSpec, UndefinedMoment, digest, seed_for, write_json
from prioreffect_v2.moments import check_target_moments
from prioreffect_v2.inference import PosteriorProvider, load_adapter
from prioreffect_v2.methods import matching, resolve_method, risk_matching
from prioreffect_v2.models import BuiltinModel
from prioreffect_v2.morita_versions import run_version, select_curve
from .deletion import deletion
from .presets import METHODS, MODELS, SCALAR, locations, prior_at
from .stan_rows import StanRows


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
    settings.update(options)
    return _run(**settings)


def _grid(method, values, n, model):
    low = 4 if model == "nig" and method == "moment" else 2 if model in {"nig","eight_schools"} else 1
    if values is None:
        values = {"coverage":range(n-low+1), "wasserstein":range(n),
                  "moment":range(low-n,n), "curvature":range(401)}[method]
    values = list(values)
    if not values or any(type(m) is not int for m in values) or values != sorted(set(values)):
        raise ValueError("candidates must be increasing distinct integers")
    if method != "moment" and values[0]<0 or method == "coverage" and values[-1]>=n or method == "moment" and max(map(abs,values))>=n:
        raise ValueError("Invalid candidates for this method and sample size")
    if 0 not in values:
        raise ValueError("Include 0 (the no-change candidate)")
    return np.asarray(values)


def _curvature(model,data,prior,target,grid,provider,seed):
    if model.name in SCALAR or model.name == "nig":
        preset = "morita_nig_joint_trace_project_v2" if model.name == "nig" else "morita_2008_conjugate_1d_v2"
        return run_version(model,data,prior,target,dict(preset=preset,epsilon_c=10000),grid,provider,seed)[0]
    if model.name != "lupus_logistic" or any(c.transform != "identity" for c in target.coordinates):
        raise ValueError("No pre-data curvature rule registered for this model/target")
    loc, scale, df = np.asarray(prior["loc"]), np.asarray(prior["scale"]), prior["df"]
    design = np.column_stack([np.ones(len(data["y"])),data["x"]])
    eta = design@loc
    cols = [model.variables.index(c.variable) for c in target.coordinates]
    units = np.array([c.scale for c in target.coordinates])**2
    desired = np.sum(units*(df+1)/(df*scale[cols]**2))
    slope = np.mean((expit(eta)*expit(-eta))*((design[:,cols]**2)@units))
    if slope <= 0:
        raise ValueError("Predictor design supplies no information for this target")
    return select_curve([dict(m=m,information=desired/10000+m*slope) for m in grid],desired,"information")


def _run(data, model=None, method="coverage", location=None, step=None, target=None,
         interest=None, baseline=None, field=None, model_options=None, moment_style="reimherr",
         candidates=None, reps=100, seed=20260312, output=None, stan=None, adapter=None,
         row_fields=("y",)):
    methods = [method] if isinstance(method,str) else list(method)
    if not methods or len(set(methods)) != len(methods) or not set(methods)<=METHODS.keys():
        raise ValueError(f"Choose distinct methods from {list(METHODS)}")
    if moment_style not in {"reimherr","wiesenfarth"} or moment_style!="reimherr" and "moment" not in methods:
        raise ValueError("moment_style applies only to moment: reimherr or wiesenfarth")
    if type(reps) is not int or reps<1 or type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("Use a positive integer reps and an unsigned 32-bit seed")
    if isinstance(candidates,dict) and set(candidates)-set(methods):
        raise ValueError("Unknown candidate mapping key")
    if not isinstance(data,dict):
        data = json.loads(Path(data).read_text())
    options = dict(model_options or {})
    if model is None and stan:
        model = "stan"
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
        target, field = target or default_target, field or default_field
    elif not (stan and Path(stan).is_file() and target and field and interest and baseline):
        raise ValueError(f"Choose one of {list(MODELS)}, or supply stan, target, field, interest and baseline")
    elif not adapter and methods!=["coverage"]:
        raise ValueError("Stan alone supports observed-row coverage; predictive and risk methods need a model adapter. Custom curvature is not inferred.")
    if isinstance(target,dict):
        target = TargetSpec.parse(target)
    else:
        names = [target] if isinstance(target,str) else list(target)
        coords = [Coordinate("tau","log",reference=10) if model=="eight_schools" and v=="log_tau" else Coordinate(v) for v in names]
        target = TargetSpec("+".join(names),tuple(coords))
    if target.focal_unit_id:
        raise ValueError("Use the legacy focal-school workflow for focal targets")
    # A flat target has no location. It can still be compared as one pair.
    fixed = model in MODELS and interest.get("family") in {"flat","jeffreys"}
    if fixed and (location is not None or step is not None):
        raise ValueError("A flat/Jeffreys target has no prior location to vary")
    locs = [None] if fixed else locations(prior_at(interest,field) if location is None else location,step)
    records = []
    dest = Path(output) if output is not None else None
    if dest: dest.mkdir(parents=True,exist_ok=False)
    audit = dict(model=model,methods=methods,field=field,locations=locs,interest=interest,baseline=baseline,
                 target=vars(target)|{"coordinates":[vars(c) for c in target.coordinates]},seed=seed,
                 reps=reps,moment_style=moment_style,model_options=options,data_checksum=digest(data),
                 stan_sha256=None,row_fields=list(row_fields),candidates={},rules={})
    try:
        with ExitStack() as stack:
            if stan:
                import hashlib
                audit["stan_sha256"] = hashlib.sha256(Path(stan).read_bytes()).hexdigest()
            if model in MODELS:
                impl = BuiltinModel(model,**options)
            elif adapter:
                impl = load_adapter(dict(adapter=adapter,stan=stan,options=options))
                audit["adapter_sha256"] = hashlib.sha256(Path(adapter).read_bytes()).hexdigest()
            else:
                impl = StanRows(stan,data,row_fields,stack)
            if not isinstance(impl,StanRows):
                data = impl.validate_data(data)
                impl.validate_prior(baseline)
                if not set(c.variable for c in target.coordinates)<=set(impl.variables):
                    raise ValueError(f"Choose target coordinates from {impl.variables}")
            n = len(data["y"])
            if n < 2: raise ValueError("EPSS requires at least two observed units")
            settings = dict(backend="importance",sobol_power=15,sobol_max_power=15) if adapter else dict(backend="optimized")
            audit["inference"] = dict(backend="bridgestan_importance",sobol_power=12) if isinstance(impl,StanRows) else settings
            for key in methods:
                supplied = candidates.get(key) if isinstance(candidates,dict) else candidates
                grid = _grid(key,supplied,n,model)
                # Restrict only auto-generated ranges by known mathematical
                # moment conditions. User-supplied impossible grids must fail.
                if supplied is None and key=="moment" and model=="nig":
                    reimherr = moment_style=="reimherr"
                    varying = [baseline] if reimherr else [interest if fixed else prior_at(interest,field,v) for v in locs]
                    valid = []
                    for m in grid:
                        try:
                            for p in varying:
                                check_target_moments(impl,data,p,target,2 if reimherr else 1,
                                    sample_size=int(n+m if reimherr else n-m))
                        except UndefinedMoment:
                            continue
                        valid.append(m)
                    if 0 not in valid:
                        raise ValueError("The full-data NIG target lacks the moment required by this method")
                    grid = np.asarray(valid)
                audit["candidates"][key] = grid.tolist()
                for loc in locs:
                    start = process_time()
                    info = interest if fixed else prior_at(interest,field,loc)
                    provider = None if isinstance(impl,StanRows) else PosteriorProvider(impl,settings)
                    if provider: impl.validate_prior(info)
                    rule, result = _estimate(key, impl, data, info, baseline, target, grid,
                                             reps, seed, moment_style, provider)
                    audit["rules"][key] = rule
                    records.append(dict(method=METHODS[key],target=target.id,location=loc,epss=result["epss"],
                                        rule=rule,cpu_seconds=process_time()-start,
                                        **{k:result[k] for k in ("mean_min_loss","match_bracketed") if k in result}))
        frame = pd.DataFrame(records)
        frame.attrs["settings"] = audit
        if dest:
            write_json(dest/"settings.json",audit)
            frame.to_csv(dest/"epss.csv",index=False)
        return frame
    except Exception as e:
        if dest: write_json(dest/"failure.json",dict(settings=audit,error=str(e),context=getattr(e,"context",{})))
        raise


def _estimate(key, impl, data, info, baseline, target, grid, reps, seed, moment_style, provider):
    """Dispatch one cell without changing the inputs or the path law."""
    def measure(d,p):
        s = seed_for(seed,"fit",digest(d),digest(p)) % (2**32-1)
        if provider is None: return impl.measure(d,p,target,s)
        post = provider.fit(d,p,s)
        if len(provider.cache)>256: provider.cache.popitem(last=False)
        return post.target(target,2048,s)
    if key=="coverage":
        result = deletion(impl,data,info,baseline,target,grid,reps,seed,measure)
        rule = "two_arm_subsample_central95_H1_symmetric"
    elif key=="wasserstein":
        rule = "jones_source_faithful" if impl.name in SCALAR else "jones_source_adaptation_v2"
        result = matching(impl,data,info,baseline,target,resolve_method(dict(preset=rule,paths=reps)),grid,provider,seed)[0]
    elif key=="moment":
        rule = "reimherr_project_bootstrap_v2" if moment_style=="reimherr" else "wiesenfarth_project_plugin_v2"
        spec = dict(preset=rule,risk_reps=reps,risk_data_seed=seed)
        if impl.name=="nig" and moment_style=="reimherr": spec["risk_invalid_policy"]="redraw_baseline_proper"
        banks = [] if impl.name=="lupus_logistic" else None
        result = risk_matching(impl,data,info,baseline,target,resolve_method(spec),grid,provider,seed,raw_risks=banks)[0]
        if banks is not None:
            med = np.median(banks,axis=1)
            result["epss"] = int(grid[np.argmin(abs(med[1:]-med[0]))])
        rule += "_median" if banks is not None else "_mean"
    else:
        rule = "pre_data_curvature_c10000"
        result = _curvature(impl,data,info,target,grid,provider,seed)
    return rule, result

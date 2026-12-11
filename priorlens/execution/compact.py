"""Execute resolved compact EPSS requests; the public facade is priorlens.easy."""
from contextlib import ExitStack
from pathlib import Path
import json
from time import perf_counter, process_time
import numpy as np
import pandas as pd
from priorlens.core import Coordinate, UndefinedMoment, digest, seed_scope, write_json
from priorlens.matching.moments import check_target_moments
from priorlens.inference.provider import PosteriorProvider
from priorlens.methods import coverage, moment as moment_method

from priorlens.methods.clarke_exact import EmpiricalSearch, paper_cell
from priorlens.methods import lin_kl, wasserstein

from priorlens.execution.details import DetailArchive
from priorlens.methods.moment import moment_options
from priorlens.methods.curvature import builtin_curve, predictive_curve
from priorlens.presets import METHODS, MODELS, candidate_grid, prior_at
from priorlens.models.baseline_support import resolve_baseline
from priorlens.inference.stan_rows import StanRows
from priorlens.inference.stan_experiment import StanExperiment

from priorlens.execution.compact_setup import (
    sampling_controls, discrepancy_controls, kl_controls, curvature_controls,
    model_defaults, target_grid, prepare_model, fit_settings,
)
from priorlens.replay.compact_settings import resolve_replay, candidate_sizes
from priorlens.execution.compact_paths import prepare_paths


def _run(*, seed_scheme="sha256_64_v2", **kwargs):
    with seed_scope(seed_scheme):
        return _run_cells(seed_scheme=seed_scheme, **kwargs)


def _run_cells(data, model=None, method="coverage", location=None, step=None, target=None, targets=None,
         interest=None, baseline=None, field=None, model_options=None, moment_style="reimherr",
         candidates=None, reps=100, seed=20260312, output=None, stan=None, adapter=None,
         row_fields=None, reference=None, sampling=None, loss=None, varying_side=None, theta_star=None,
         stan_response="y_rep", stan_response_placeholder=0, stan_finite_moments=0, stan_prior_mean_field=None,
         epsilon_prior=None, epsilon_field=None, curvature_step=None, epsilon_c=None,
         clarke_variant=None, clarke_alpha=None, lin_aggregation=None, lin_estimator=None,
         cp_region=None, knn_k=None, clarke_estimator=None, clarke_max_fits=5000, details="summary",
         invalid_path_policy=None, max_path_redraws=1000, workers=1, location_grid=None,
         method_seeds=None, seed_scheme=None, lupus_count_cache=False, bootstrap_orders=None,
         bootstrap_stream="nested", school_batch=False, lupus_paper_rep=None, ig_paper_rep=None,
         posterior_draws=4096, projections=None, sobol_power=None, stan_backend=None, nuts_options=None,
         paper_rep=None, truncation=None, baseline_truncation="auto", _request=None, _chunk=None):
    """Resolve and execute one compact request.

    Workers evaluate subsets of locations but retain the full prior grid for
    admissibility checks and shared random streams.
    """
    from priorlens.execution.parallel import worker_count, parallel_grid
    started = perf_counter()
    if truncation is not None and (not stan or adapter or model not in (None, "stan") or paper_rep is not None):
        raise ValueError("truncation currently requires custom Stan alone; presets, adapters and paper replay cannot silently change support")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    methods = [method] if isinstance(method,str) else list(method)
    nuts_options = sampling_controls(
        model, methods, stan, adapter, stan_backend, nuts_options, sobol_power,
        projections, posterior_draws)
    (geometry_rep, ig_paper_rep, lupus_paper_rep, method_seeds,
     bootstrap_stream, invalid_path_policy, school_batch) = resolve_replay(
        model, methods, interest, paper_rep, ig_paper_rep, lupus_paper_rep,
        method_seeds, bootstrap_orders, seed, bootstrap_stream,
        invalid_path_policy, school_batch)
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
    row_fields=(["y","x"] if stan and "x" in data else ["y"]) if row_fields is None else row_fields
    if not isinstance(row_fields,(list,tuple)) or len(set(row_fields))!=len(row_fields) or "y" not in row_fields:
        raise ValueError("row_fields must name distinct aligned fields including y")
    if type(stan_finite_moments) is not int or stan_finite_moments not in (0,1,2):
        raise ValueError("stan_finite_moments must be 0, 1 or 2")
    if (stan_prior_mean_field or stan_finite_moments or stan_response!="y_rep" or stan_response_placeholder!=0) and (not stan or adapter):
        raise ValueError("Stan row options require a Stan-only model")
    neighbors, knn_k, lin_estimator, clarke_estimator = discrepancy_controls(
        model, methods, target, clarke_estimator, clarke_max_fits, lin_estimator,
        cp_region, knn_k, posterior_draws, paper_rep, ig_paper_rep,
        lupus_paper_rep)
    lin_aggregation, clarke_variant, clarke_alpha = kl_controls(
        methods, model, lin_estimator, lin_aggregation, clarke_estimator,
        clarke_variant, clarke_alpha)
    builtin_curvature, epsilon_c = curvature_controls(
        methods, model, epsilon_c, epsilon_prior, epsilon_field, curvature_step)
    target, field, interest, baseline = model_defaults(
        model, methods, options, stan=stan, adapter=adapter, target=target, field=field,
        interest=interest, baseline=baseline, location=location, location_grid=location_grid,
        stan_prior_mean_field=stan_prior_mean_field, stan_finite_moments=stan_finite_moments,
        invalid_path_policy=invalid_path_policy)
    group, target, fixed, locs, interests = target_grid(
        model, target, targets, interest, field, location, step, location_grid)
    if clarke_estimator=="knn" and _chunk is None:
        from priorlens.methods.clarke_exact import knn_workload
        supplied=candidates.get("clarke") if isinstance(candidates,dict) else candidates
        knn_workload(len(data["y"]),candidate_grid("clarke",supplied,len(data["y"]),model),len(locs),clarke_max_fits)
    paper = any(x is not None for x in (paper_rep, ig_paper_rep, lupus_paper_rep))
    baseline, support = resolve_baseline(model if model in MODELS else None,baseline,baseline_truncation,methods,paper=paper,
                                        lin_knn=lin_estimator=="knn",clarke_knn=clarke_estimator=="knn")
    scale_only = model=="gaussian_scale" or (model=="eight_schools" and
        any(p.get("family")=="ig_epsilon" for p in [baseline,*interests]))
    if scale_only:
        if neighbors:
            raise ValueError("kNN is not implemented for the special independent-scale preset")
        from priorlens.models.scale_prior import ScaleProvider, resolve_prior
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
    if support["applied"] and _chunk is None:
        import logging
        limits = {name: v["bounds"] for name,v in support["parameters"].items()}
        logging.getLogger("priorlens").warning("PriorLens restricted the %s/%s baseline only: %s (natural units). "
                      "Check these limits or set baseline_truncation=False.", model,baseline["family"],limits)
    records = []
    dest = Path(output) if output is not None else None
    if dest: dest.mkdir(parents=True,exist_ok=False)
    audit = dict(model=model,methods=methods,field=field,locations=locs,interest=interest,baseline=baseline,
                 baseline_truncation=support,
                 target=vars(target)|{"coordinates":[vars(c) for c in target.coordinates]},seed=seed,
                 reps=reps,reps_by_method=by_method,method_seeds=seeds,seed_scheme=seed_scheme,
                 paper_rep=paper_rep,posterior_draws=posterior_draws,
                 resolved_interests=interests,details=details,moment_style=moment_style,model_options=options,data_checksum=digest(data),
                 stan_sha256=None,row_fields=list(row_fields),candidates={},rules={},path_admissibility={})
    try:
        if max(t.dimension for t in group)>2:
            import warnings
            message = ("High-dimensional joint target: check posterior sampling diagnostics and repeat with larger "
                       "numerical budgets. Compare candidate losses and EPSS across seeds; credible-region "
                       "coverage, kNN estimates and sliced distances can be inaccurate at default budgets.")
            audit["high_dimensional_target"] = dict(dimensions={t.id:t.dimension for t in group}, guidance=message)
            if _chunk is None:
                warnings.warn(message, UserWarning, stacklevel=3)
        if model not in MODELS:
            if stan_backend!="nuts": audit["sobol_power"] = sobol_power or (15 if adapter else 12)
            if "wasserstein" in methods: audit["projections"] = projections or 64
        if neighbors:
            audit["knn"] = dict(k=knn_k,posterior_cloud_cap=posterior_draws,
                lin_estimator=lin_estimator,clarke_estimator=clarke_estimator,cp_region=cp_region,weighted_nodes="thin_once_by_w_over_max",
                metric="euclidean_declared_coordinates")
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
            return _finish_frame(frame, audit, started, dest, _chunk)
        with ExitStack() as stack:
            archive = DetailArchive(stack,dest,details) if details != "summary" else None
            impl, data = prepare_model(
                stack, audit, stan, truncation, model, scale_only, options,
                adapter, methods, data, row_fields, stan_backend, nuts_options,
                sobol_power, interests, stan_response, stan_response_placeholder,
                stan_finite_moments, stan_prior_mean_field, baseline, group)
            n = len(data["y"])
            if geometry_rep is not None and n!=(9 if model=="nig" else 8):
                raise ValueError("Section 5.2/5.3 replay requires nine midges or eight schools")
            if lupus_paper_rep is not None and (n!=55 or len(np.unique(data["x"]))!=5 or
                    any(t.dimension!=1 or t.coordinates[0]!=Coordinate("beta1") for t in group)):
                raise ValueError("Section 5.4 replay requires 55 patients, five predictor levels and the natural slope")
            if n < 2 and methods != ["curvature"]: raise ValueError("EPSS requires at least two observed units")
            moment = (moment_options(moment_style, impl, target, reference, sampling, loss, varying_side, theta_star)
                      if "moment" in methods else None)
            settings = fit_settings(
                model, impl, group, n, adapter, projections, sobol_power,
                posterior_draws, lupus_count_cache, lupus_paper_rep,
                geometry_rep, ig_paper_rep, school_batch, scale_only,
                stan_backend, nuts_options, audit)
            if methods == ["curvature"] and not isinstance(impl,StanExperiment): audit["inference"] = dict(backend="no_posterior_fit")
            if builtin_curvature: audit["curvature"] = dict(epsilon_c=epsilon_c)
            if epsilon_prior is not None:
                audit["curvature"] = dict(epsilon_field=epsilon_field, curvature_step=curvature_step,
                    derivatives="checked_central_differences", sampling="target_prior_predictive_nested", cells=[])
            cp_case = coverage.replay_case(model, settings) if "coverage" in methods else None
            for key in methods:
                if _chunk is not None and key != _chunk[0]:
                    continue
                reps,seed=by_method[key],seeds[key]
                shared_provider=None
                provider_type=ScaleProvider if scale_only else PosteriorProvider
                if lupus_count_cache and key in {"moment","wasserstein","coverage"}:
                    from priorlens.inference.count_provider import CountProvider
                    shared_provider=CountProvider(impl,settings,seed,data,baseline,method=key)
                supplied, grid = candidate_sizes(
                    key, candidates, model, n, scale_only, paper_rep,
                    ig_paper_rep, lupus_paper_rep)
                if key=="lin":
                    if isinstance(impl,StanExperiment): impl.active=baseline
                    if lin_estimator=="knn":
                        shared_provider=provider_type(impl,settings)
                        bank=lin_kl.neighbor_bank(shared_provider,data,baseline,target,reps,seed,posterior_draws,knn_k)
                    else:
                        lin_kl.validate_target(impl,target)
                        bank=lin_kl.predictive_totals(impl,data,baseline,reps,seed)
                    audit["lin"]=dict(aggregation=lin_aggregation,tie="min_abs_split_zero",
                        sampling="baseline_joint_ppd_nested",paired_across_prior_locations=True)
                if key=="clarke":
                    if clarke_estimator!="knn":
                        search = EmpiricalSearch(data["y"],grid,model)
                    audit["clarke"] = dict(variant=clarke_variant,alpha=clarke_alpha,
                        tie="smallest_m",enumeration="empirical_multisets_with_replacement",
                        rendering_cap_applied=False)
                    if clarke_estimator=="knn":
                        from math import comb
                        audit["clarke"].update(estimator="knn",clarke_max_fits=clarke_max_fits,
                            baseline_fits_upper_bound=len(locs)*sum(comb(n+int(m)-1,int(m)) for m in grid))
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
                orders, gate = prepare_paths(
                    key, model, impl, data, baseline, interests, group, moment,
                    grid, n, reps, seed, geometry_rep, ig_paper_rep,
                    lupus_paper_rep, invalid_path_policy, max_path_redraws,
                    bootstrap_orders, bootstrap_stream, shared_provider, audit)
                indices = range(len(locs)) if _chunk is None else range(_chunk[1], _chunk[2])
                for index in indices:
                    loc,info = locs[index],interests[index]
                    if isinstance(impl,StanExperiment): impl.active=baseline if key=="moment" else info
                    if shared_provider is not None:
                        shared_provider.accuracy.clear()
                        shared_provider.hits=0
                    start = process_time()
                    if key == "coverage" or len(group) > 1:
                        provider = None if isinstance(impl,StanRows) else shared_provider or provider_type(impl,settings)
                        writers = [archive.cell(key,t.id,loc) if archive else None for t in group]
                        if key=="moment":
                            results = []
                            for t,w in zip(group,writers):
                                rule,result = moment_method.estimate(impl,data,info,baseline,t,grid,reps,seed,
                                    moment,provider,w,gate)
                                audit.setdefault("moment_targets",{})[t.id] = _moment_audit(result,moment)
                                results.append({"epss":result["epss"]})
                        elif key=="coverage" and cp_region=="knn_hdr":
                            from priorlens.methods.coverage import neighbor_deletion
                            rule="two_arm_subsample_knn_hdr95_H1_symmetric"
                            results=neighbor_deletion(impl,data,info,baseline,grid,orders,provider,group,writers,seed,posterior_draws,knn_k)
                        elif key == "coverage":
                            rule,results = coverage.estimate_targets(impl,data,info,baseline,group,grid,seed,
                                                                    provider,writers,orders,cp_case)
                        else:
                            rule,results = wasserstein.estimate_targets(impl,data,info,baseline,group,grid,reps,seed,provider,writers)
                        _record_is18(audit,key,loc,provider)
                        elapsed = process_time()-start
                        if len(group) == 1:
                            result, = results
                            records.append(dict(method=METHODS[key], target=target.id, location=loc, epss=result["epss"],
                                                rule=rule, cpu_seconds=elapsed, mean_min_loss=result["mean_min_loss"]))
                        else:
                            for t,res in zip(group,results):
                                records.append(dict(method=METHODS[key],target=t.id,location=loc,**res,
                                                    rule=rule,cell_cpu_seconds=elapsed))
                        audit["rules"][key] = rule
                        continue
                    detail = archive.cell(key,target.id,loc) if archive else None
                    if key=="lin":
                        if lin_estimator=="knn":
                            result,_,_=lin_kl.neighbor_cell(shared_provider,bank,info,target,grid,seed,posterior_draws,
                                                           lin_aggregation,detail.lin if detail else None)
                            rule="lin_knn_kl_"+lin_aggregation
                            _record_is18(audit,key,loc,shared_provider)
                        else:
                            result,_,_=lin_kl.cell(impl,data,info,baseline,target,grid,reps,seed,lin_aggregation,bank,
                                                   on_paths=detail.lin if detail else None)
                            rule="lin_kl_"+lin_aggregation
                    elif key=="clarke":
                        if clarke_estimator=="knn":
                            from priorlens.methods.clarke_exact import knn_cell
                            result,curve,_=knn_cell(provider_type(impl,settings),data,info,baseline,target,grid,seed,posterior_draws,knn_k)
                        else:
                            result,curve,_ = paper_cell(impl,data,info,baseline,target,grid,clarke_variant,clarke_alpha,prepared=search)
                        if detail and detail.candidates:
                            for row in curve:
                                detail.candidate(None,row["m"],"",row["loss"])
                        rule = "empirical_clarke_"+("knn_" if clarke_estimator=="knn" else "")+clarke_variant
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
                                                 reps, seed, moment, provider, epsilon_c, detail, gate)
                        _record_is18(audit,key,loc,provider)
                    if key == "moment":
                        audit["moment"] = _moment_audit(result,moment)
                    audit["rules"][key] = rule
                    records.append(dict(method=METHODS[key],target=target.id,location=loc,epss=result["epss"],
                                        rule=rule,cpu_seconds=process_time()-start,
                                        **{k:result[k] for k in ("mean_min_loss","match_bracketed") if k in result},
                                        **({k:result[k] for k in lin_kl.ORDERS} if key=="lin" else {}),
                                        **({k:result[k] for k in ("min_kl","best_sum","best_indices","excluded_improper","status") if k in result} if key=="clarke" else {})))
        return _finish_frame(pd.DataFrame(records), audit, started, dest, _chunk)
    except Exception as e:
        if _chunk is not None:
            e.priorlens_settings = audit
        if dest: write_json(dest/"failure.json",dict(settings=audit,error=str(e),context=getattr(e,"context",{})))
        raise

def _record_is18(audit,key,location,provider):
    """Append Lupus IS18 fit diagnostics for this method and location without changing the fits."""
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


def _estimate(key, impl, data, info, baseline, target, grid, reps, seed, moment, provider, epsilon_c,
              detail, gate):
    """Dispatch one resolved cell; posterior fitting and path laws belong to the method."""
    if key=="wasserstein":
        return wasserstein.estimate(impl,data,info,baseline,target,grid,reps,seed,provider,detail)
    if key=="moment":
        return moment_method.estimate(impl,data,info,baseline,target,grid,reps,seed,moment,provider,detail,gate)
    result,curve = builtin_curve(impl,data,info,target,grid,provider,seed,epsilon_c)
    if detail and detail.candidates:
        for row in curve:
            detail.candidate(None,row["m"],"",row["loss"])
    rule = f"pre_data_curvature_c{int(epsilon_c) if epsilon_c.is_integer() else epsilon_c}"
    return rule, result


def _finish_frame(frame, audit, started, dest, chunk):
    """Publish summary and settings once; worker chunks only return their records."""
    if chunk is None:
        audit["execution"]["wall_seconds"] = perf_counter() - started
    frame.attrs["settings"] = audit
    if dest and chunk is None:
        write_json(dest / "settings.json", audit)
        frame.to_csv(dest / "epss.csv", index=False)
    return frame

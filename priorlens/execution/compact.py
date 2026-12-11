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

from priorlens.methods.clarke_exact import EmpiricalSearch, empirical_kl_cell
from priorlens.methods import lin_kl, wasserstein

from priorlens.execution.details import DetailArchive
from priorlens.methods.moment import moment_options
from priorlens.methods.curvature import builtin_curve, predictive_curve
from priorlens.presets import METHODS, MODELS, candidate_grid, prior_at
from priorlens.models.baseline_support import resolve_baseline
from priorlens.inference.stan_rows import StanRows
from priorlens.inference.stan_experiment import StanExperiment

from priorlens.execution.compact_setup import (
    discrepancy_controls, kl_controls, curvature_controls,
    model_defaults, target_grid, prepare_model, fit_settings,
)
from priorlens.execution.compact_paths import prepare_paths
from priorlens.execution.request import AnalysisRequest
from priorlens.execution.validation import method_plan


def _run(*, _chunk=None, **options):
    request = AnalysisRequest(**options)
    with seed_scope(request.seed_scheme):
        return _run_cells(request, _chunk=_chunk)


def _run_cells(request: AnalysisRequest, *, _chunk=None):
    """Resolve a public analysis; workers retain the full grid and random streams."""
    data = request.data
    model = request.model
    interest = request.interest
    baseline = request.baseline
    field = request.field
    reps = request.reps
    seed = request.seed
    row_fields = request.row_fields
    epsilon_c = request.epsilon_c
    clarke_variant = request.clarke_variant
    clarke_alpha = request.clarke_alpha
    lin_aggregation = request.lin_aggregation
    lin_estimator = request.lin_estimator
    knn_k = request.knn_k
    clarke_estimator = request.clarke_estimator
    from priorlens.execution.parallel import worker_count, parallel_grid
    started = perf_counter()
    methods, by_method, seeds, target, nuts_options = method_plan(request)
    if not isinstance(data,dict):
        data = json.loads(Path(data).read_text())
    options = dict(request.model_options or {})
    if model is None and request.stan:
        model = "stan"
    row_fields=(["y","x"] if request.stan and "x" in data else ["y"]) if row_fields is None else row_fields
    if not isinstance(row_fields,(list,tuple)) or len(set(row_fields))!=len(row_fields) or "y" not in row_fields:
        raise ValueError("row_fields must name distinct aligned fields including y")
    if type(request.stan_finite_moments) is not int or request.stan_finite_moments not in (0,1,2):
        raise ValueError("stan_finite_moments must be 0, 1 or 2")
    if (request.stan_prior_mean_field or request.stan_finite_moments or request.stan_response!="y_rep" or request.stan_response_placeholder!=0) and (not request.stan or request.adapter):
        raise ValueError("Stan row options require a Stan-only model")
    neighbors, knn_k, lin_estimator, clarke_estimator = discrepancy_controls(
        model, methods, target, clarke_estimator, request.clarke_max_fits, lin_estimator,
        request.cp_region, knn_k, request.posterior_draws)
    lin_aggregation, clarke_variant, clarke_alpha = kl_controls(
        methods, model, lin_estimator, lin_aggregation, clarke_estimator,
        clarke_variant, clarke_alpha)
    builtin_curvature, epsilon_c = curvature_controls(
        methods, model, epsilon_c, request.epsilon_prior, request.epsilon_field, request.curvature_step)
    target, field, interest, baseline = model_defaults(
        model, methods, options, stan=request.stan, adapter=request.adapter, target=target, field=field,
        interest=interest, baseline=baseline, location=request.location, location_grid=request.location_grid,
        stan_prior_mean_field=request.stan_prior_mean_field, stan_finite_moments=request.stan_finite_moments,
        invalid_path_policy=request.invalid_path_policy)
    group, target, fixed, locs, interests = target_grid(
        model, target, request.targets, interest, field, request.location, request.step, request.location_grid)
    if clarke_estimator=="knn" and _chunk is None:
        from priorlens.methods.clarke_exact import knn_workload
        supplied=request.candidates.get("clarke") if isinstance(request.candidates,dict) else request.candidates
        knn_workload(len(data["y"]),candidate_grid("clarke",supplied,len(data["y"]),model),len(locs),request.clarke_max_fits)
    baseline, support = resolve_baseline(model if model in MODELS else None,baseline,request.baseline_truncation,methods,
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
        if request.school_batch:
            raise ValueError("school_batch does not support the independent-scale prior pair")
    if support["applied"] and _chunk is None:
        import logging
        limits = {name: v["bounds"] for name,v in support["parameters"].items()}
        logging.getLogger("priorlens").warning("PriorLens restricted the %s/%s baseline only: %s (natural units). "
                      "Check these limits or set baseline_truncation=False.", model,baseline["family"],limits)
    records = []
    dest = Path(request.output) if request.output is not None else None
    if dest: dest.mkdir(parents=True,exist_ok=False)
    audit = dict(model=model,methods=methods,field=field,locations=locs,interest=interest,baseline=baseline,
                 baseline_truncation=support,
                 target=vars(target)|{"coordinates":[vars(c) for c in target.coordinates]},seed=seed,
                 reps=reps,reps_by_method=by_method,method_seeds=seeds,seed_scheme=request.seed_scheme,
                 posterior_draws=request.posterior_draws,
                 resolved_interests=interests,details=request.details,moment_style=request.moment_style,model_options=options,data_checksum=digest(data),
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
            if request.stan_backend!="nuts": audit["sobol_power"] = request.sobol_power or (15 if request.adapter else 12)
            if "wasserstein" in methods: audit["projections"] = request.projections or 64
        if neighbors:
            audit["knn"] = dict(k=knn_k,posterior_cloud_cap=request.posterior_draws,
                lin_estimator=lin_estimator,clarke_estimator=clarke_estimator,cp_region=request.cp_region,weighted_nodes="thin_once_by_w_over_max",
                metric="euclidean_declared_coordinates")
        if request.targets is not None:
            audit["targets"] = [vars(t)|{"coordinates":[vars(c) for c in t.coordinates]} for t in group]
            del audit["target"]
        count = worker_count(request.workers, len(methods)*len(locs))
        if count > 1 and request.stan and not request.adapter:
            raise ValueError("Stan-only EPSS compiles one model per call: use workers=1 or a Python adapter")
        if _chunk is None:
            audit["execution"] = dict(workers_requested=request.workers, workers=count)
        if count > 1:
            # All children see the original (full) grid, even for a restricted chunk.
            frame = parallel_grid(dict(vars(request), data=data), methods, locs, count, dest, audit)
            return _finish_frame(frame, audit, started, dest, _chunk)
        with ExitStack() as stack:
            archive = DetailArchive(stack,dest,request.details) if request.details != "summary" else None
            impl, data = prepare_model(
                request, stack, audit, model=model, scale_only=scale_only, options=options, methods=methods,
                data=data, row_fields=row_fields, nuts_options=nuts_options, interests=interests, baseline=baseline, group=group)
            n = len(data["y"])
            if n < 2 and methods != ["curvature"]: raise ValueError("EPSS requires at least two observed units")
            moment = (moment_options(request.moment_style, impl, target, request.reference, request.sampling, request.loss, request.varying_side, request.theta_star)
                      if "moment" in methods else None)
            if request.risk_aggregation is not None:
                moment["risk_aggregation"] = request.risk_aggregation
            settings = fit_settings(
                request, impl, group, model=model, scale_only=scale_only, nuts_options=nuts_options, audit=audit)
            if methods == ["curvature"] and not isinstance(impl,StanExperiment): audit["inference"] = dict(backend="no_posterior_fit")
            if builtin_curvature: audit["curvature"] = dict(epsilon_c=epsilon_c)
            if request.epsilon_prior is not None:
                audit["curvature"] = dict(epsilon_field=request.epsilon_field, curvature_step=request.curvature_step,
                    derivatives="checked_central_differences", sampling="target_prior_predictive_nested", cells=[])
            for key in methods:
                if _chunk is not None and key != _chunk[0]:
                    continue
                reps,seed=by_method[key],seeds[key]
                shared_provider=None
                provider_type=ScaleProvider if scale_only else PosteriorProvider
                if request.lupus_count_cache and key in {"moment","wasserstein","coverage"}:
                    from priorlens.inference.count_provider import CountProvider
                    shared_provider=CountProvider(impl,settings,seed)
                supplied = request.candidates.get(key) if isinstance(request.candidates,dict) else request.candidates
                grid = candidate_grid(key,supplied,n,model)
                if key=="lin":
                    if isinstance(impl,StanExperiment): impl.active=baseline
                    if lin_estimator=="knn":
                        shared_provider=provider_type(impl,settings)
                        bank=lin_kl.neighbor_bank(shared_provider,data,baseline,target,reps,seed,request.posterior_draws,knn_k)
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
                        audit["clarke"].update(estimator="knn",clarke_max_fits=request.clarke_max_fits,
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
                    grid, n, reps, seed, request.invalid_path_policy, request.max_path_redraws, request.bootstrap_orders, audit)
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
                        elif key=="coverage" and request.cp_region=="knn_hdr":
                            from priorlens.methods.coverage import neighbor_deletion
                            rule="two_arm_subsample_knn_hdr95_H1_symmetric"
                            results=neighbor_deletion(impl,data,info,baseline,grid,orders,provider,group,writers,seed,request.posterior_draws,knn_k)
                        elif key == "coverage":
                            rule,results = coverage.estimate_targets(impl,data,info,baseline,group,grid,seed,
                                                                    provider,writers,orders)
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
                            result,_,_=lin_kl.neighbor_cell(shared_provider,bank,info,target,grid,seed,request.posterior_draws,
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
                            result,curve,_=knn_cell(provider_type(impl,settings),data,info,baseline,target,grid,seed,request.posterior_draws,knn_k)
                        else:
                            result,curve,_ = empirical_kl_cell(impl,data,info,baseline,target,grid,clarke_variant,clarke_alpha,prepared=search)
                        if detail and detail.candidates:
                            for row in curve:
                                detail.candidate(None,row["m"],"",row["loss"])
                        rule = "empirical_clarke_"+("knn_" if clarke_estimator=="knn" else "")+clarke_variant
                    elif key=="curvature" and request.epsilon_prior is not None:
                        weak = prior_at(request.epsilon_prior,request.epsilon_field,loc) if request.epsilon_field else request.epsilon_prior
                        result = predictive_curve(impl,data,info,weak,target,grid,reps,seed,request.curvature_step)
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
    if provider is None or not provider.settings.get("grouped_logistic_is18") or key=="curvature":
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

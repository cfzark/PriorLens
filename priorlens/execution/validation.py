"""Validate shared EPSS options before opening output files or fitting posteriors."""
from priorlens.presets import METHODS
from priorlens.execution.compact_setup import sampling_controls


def method_plan(request):
    """Return method keys, budgets, paired seeds, primary target and NUTS controls."""
    model, target = request.model, request.target
    nuts_options, reps, seed = request.nuts_options, request.reps, request.seed
    if request.truncation is not None and (not request.stan or request.adapter or model not in (None, "stan")):
        raise ValueError("truncation requires a custom Stan model without an adapter")
    if type(request.workers) is not int or request.workers < 1:
        raise ValueError("workers must be a positive integer")
    methods = [request.method] if isinstance(request.method,str) else list(request.method)
    nuts_options = sampling_controls(
        model, methods, request.stan, request.adapter, request.stan_backend, nuts_options, request.sobol_power,
        request.projections, request.posterior_draws)
    if request.targets is not None:
        if target is not None or not isinstance(request.targets,(tuple,list)) or not request.targets:
            raise ValueError("Use target or a nonempty targets list, not both")
        if not set(methods) <= {"coverage","wasserstein","moment"}:
            raise ValueError("Grouped targets support coverage, wasserstein and moment")
        if len(request.targets)>1 and "moment" in methods and request.reference is not None and not isinstance(request.reference,str):
            raise ValueError("Use baseline_mean or separate target calls for explicit risk references")
        target = request.targets[0]
    if not methods or len(set(methods)) != len(methods) or not set(methods)<=METHODS.keys():
        raise ValueError(f"Choose distinct methods from {list(METHODS)}")
    if request.invalid_path_policy not in (None,"error","redraw_whole_path"):
        raise ValueError("invalid_path_policy must be error or redraw_whole_path")
    if type(request.max_path_redraws) is not int or request.max_path_redraws<0:
        raise ValueError("max_path_redraws must be a nonnegative integer")
    if (request.invalid_path_policy is not None or request.max_path_redraws!=1000) and not {"coverage","moment"}.intersection(methods):
        raise ValueError("Path admissibility options apply to coverage or moment only")
    if request.details not in ("summary", "paths", "candidates"):
        raise ValueError("details must be summary, paths or candidates")
    if request.details != "summary" and request.output is None:
        raise ValueError("Path/candidate archives require a fresh output directory")
    if request.details == "paths" and not set(methods) & {"coverage","wasserstein","lin"}:
        raise ValueError("No method selected has pathwise optima; use details='candidates'")
    if request.moment_style not in {"reimherr","wiesenfarth"} or request.moment_style!="reimherr" and "moment" not in methods:
        raise ValueError("moment_style applies only to moment: reimherr or wiesenfarth")
    if "moment" not in methods and any(x is not None for x in (request.reference, request.sampling, request.loss, request.varying_side, request.theta_star)):
        raise ValueError("reference, sampling, loss, varying_side and theta_star apply only to moment")
    if request.risk_aggregation is not None and ("moment" not in methods or request.risk_aggregation not in {"mean","median"}):
        raise ValueError("risk_aggregation selects mean or median for moment matching only")
    budgets = list(reps) if isinstance(reps,(tuple,list)) else [reps]*len(methods)
    if len(budgets)!=len(methods) or any(type(v) is not int or v<1 for v in budgets):
        raise ValueError("reps must be a positive integer or one positive integer per method, in method order")
    by_method = dict(zip(methods,budgets))
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("Use an unsigned 32-bit default seed")
    if request.method_seeds is not None and (not isinstance(request.method_seeds,dict) or set(request.method_seeds)-set(methods)
            or any(type(s) is not int or not 0<=s<2**64 for s in request.method_seeds.values())):
        raise ValueError("method_seeds must map selected methods to unsigned 64-bit seeds")
    seeds = {key:(request.method_seeds or {}).get(key,seed) for key in methods}
    if type(request.lupus_count_cache) is not bool or request.lupus_count_cache and model!="lupus_logistic":
        raise ValueError("lupus_count_cache applies only to lupus_logistic")
    if type(request.school_batch) is not bool or request.school_batch and model!="eight_schools":
        raise ValueError("school_batch applies only to eight_schools")
    if request.bootstrap_orders is not None and "moment" not in methods:
        raise ValueError("bootstrap_orders requires moment matching")
    if isinstance(request.candidates,dict) and set(request.candidates)-set(methods):
        raise ValueError("Unknown candidate mapping key")
    return methods, by_method, seeds, target, nuts_options

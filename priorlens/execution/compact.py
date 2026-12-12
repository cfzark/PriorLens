"""Execute compact EPSS analyses over a complete grid or one worker block."""

from contextlib import ExitStack
from math import comb
from pathlib import Path
from time import perf_counter, process_time

import pandas as pd

from priorlens.core import seed_scope, write_json
from priorlens.execution.compact_paths import admissible_grid, prepare_paths
from priorlens.execution.compact_setup import AnalysisPlan, fit_settings, prepare_model, resolve_request
from priorlens.execution.details import DetailArchive, analysis_settings, moment_audit, record_is18
from priorlens.execution.parallel import parallel_grid, worker_count
from priorlens.execution.request import AnalysisRequest
from priorlens.inference.provider import PosteriorProvider
from priorlens.inference.stan_experiment import StanExperiment
from priorlens.inference.stan_rows import StanRows
from priorlens.methods import clarke, coverage, curvature, lin, moment, wasserstein
from priorlens.presets import METHODS, candidate_grid, prior_at


def _run(*, _chunk=None, **options):
    request = AnalysisRequest(**options)
    with seed_scope(request.seed_scheme):
        return _run_cells(request, _chunk)


def _run_cells(request: AnalysisRequest, chunk=None):
    """Resolve one grid and publish results once, including failures after setup."""
    started = perf_counter()
    plan = resolve_request(request, worker=chunk is not None)
    dest = Path(request.output) if request.output is not None else None
    if dest:
        dest.mkdir(parents=True, exist_ok=False)
    audit = {}
    try:
        audit.update(analysis_settings(plan, worker=chunk is not None))
        count = worker_count(request.workers, len(plan.methods) * len(plan.locations))
        if count > 1 and request.stan and not request.adapter:
            raise ValueError("Stan-only EPSS compiles one model per call: use workers=1 or a Python adapter")
        if chunk is None:
            audit["execution"] = dict(workers_requested=request.workers, workers=count)
        if count > 1:
            # Preserve caller options. Each worker resolves defaults on the full grid.
            inputs = dict(vars(request), data=plan.config.data)
            frame = parallel_grid(inputs, plan.methods, plan.locations, count, dest, audit)
        else:
            frame = _run_local(plan, audit, dest, chunk)
        return _finish_frame(frame, audit, started, dest, chunk)
    except Exception as exc:
        if chunk is not None:
            exc.priorlens_settings = audit
        if dest:
            write_json(
                dest / "failure.json",
                dict(settings=audit, error=str(exc), context=getattr(exc, "context", {})),
            )
        raise


def _run_local(plan: AnalysisPlan, audit, dest, chunk):
    """Share the model across methods and the prepared paths across locations."""
    records = []
    indices = range(len(plan.locations)) if chunk is None else range(chunk[1], chunk[2])
    with ExitStack() as stack:
        level = plan.config.details
        archive = DetailArchive(stack, dest, level) if level != "summary" else None
        impl, data = prepare_model(plan, stack, audit)
        if len(data["y"]) < 2 and plan.methods != ["curvature"]:
            raise ValueError("EPSS requires at least two observed units")
        risk = _moment_options(plan, impl)
        settings = fit_settings(plan, impl, audit)
        _record_curvature(plan, impl, audit)
        for key in plan.methods:
            if chunk is not None and key != chunk[0]:
                continue
            method = _MethodRun(plan, key, impl, data, settings, risk, audit)
            for index in indices:
                records.extend(method.evaluate_cell(index, archive))
    return pd.DataFrame(records)


def _moment_options(plan, impl):
    if "moment" not in plan.methods:
        return None
    cfg = plan.config
    options = moment.moment_options(
        cfg.moment_style,
        impl,
        plan.targets[0],
        cfg.reference,
        cfg.sampling,
        cfg.loss,
        cfg.varying_side,
        cfg.theta_star,
    )
    if cfg.risk_aggregation is not None:
        options["risk_aggregation"] = cfg.risk_aggregation
    return options


def _record_curvature(plan, impl, audit):
    cfg = plan.config
    if plan.methods == ["curvature"] and not isinstance(impl, StanExperiment):
        audit["inference"] = dict(backend="no_posterior_fit")
    if plan.builtin_curvature:
        audit["curvature"] = dict(epsilon_c=cfg.epsilon_c)
    if cfg.epsilon_prior is not None:
        audit["curvature"] = dict(
            epsilon_field=cfg.epsilon_field,
            curvature_step=cfg.curvature_step,
            derivatives="checked_central_differences",
            sampling="target_prior_predictive_nested",
            cells=[],
        )


class _MethodRun:
    """One method's prepared grid, path bank and fit cache for all prior settings."""

    def __init__(self, plan, key, impl, data, settings, risk, audit):
        self.plan = plan
        self.cfg = plan.config
        self.key = key
        self.impl = impl
        self.data = data
        self.settings = settings
        self.risk = risk
        self.audit = audit
        self.reps = plan.budgets[key]
        self.seed = plan.seeds[key]
        self.shared_provider = None
        if self.cfg.lupus_count_cache and key in {"moment", "wasserstein", "coverage"}:
            from priorlens.inference.count_provider import CountProvider

            self.shared_provider = CountProvider(impl, settings, self.seed)

        self.grid = self._candidate_grid()
        if key == "lin":
            self._prepare_lin()
        elif key == "clarke":
            self._prepare_clarke()
        audit["candidates"][key] = self.grid.tolist()
        self.orders, self.gate = prepare_paths(
            key,
            self.cfg.model,
            impl,
            data,
            self.cfg.baseline,
            plan.interests,
            plan.targets,
            risk,
            self.grid,
            len(data["y"]),
            self.reps,
            self.seed,
            self.cfg.invalid_path_policy,
            self.cfg.max_path_redraws,
            self.cfg.bootstrap_orders,
            audit,
        )

    def _candidate_grid(self):
        candidates = self.cfg.candidates
        supplied = candidates.get(self.key) if isinstance(candidates, dict) else candidates
        vary_target = self.key == "moment" and self.risk["preset"] == "wiesenfarth_project_plugin_v2"
        proposed = candidate_grid(
            self.key,
            supplied,
            len(self.data["y"]),
            self.cfg.model,
            varying_side="target" if vary_target else "baseline",
        )
        return admissible_grid(
            self.key,
            proposed,
            automatic=supplied is None,
            invalid_path_policy=self.cfg.invalid_path_policy,
            model=self.impl,
            data=self.data,
            baseline=self.cfg.baseline,
            interests=self.plan.interests,
            targets=self.plan.targets,
            moment=self.risk,
        )

    def _provider(self):
        if isinstance(self.impl, StanRows):
            return None
        if self.shared_provider is not None:
            return self.shared_provider
        if self.plan.scale_only:
            from priorlens.models.scale_prior import ScaleProvider

            return ScaleProvider(self.impl, self.settings)
        return PosteriorProvider(self.impl, self.settings)

    def _prepare_lin(self):
        cfg = self.cfg
        target = self.plan.targets[0]
        if isinstance(self.impl, StanExperiment):
            self.impl.active = cfg.baseline
        size = len(self.data["y"]) - self.grid[0]
        if cfg.lin_estimator == "knn":
            self.shared_provider = self._provider()
            self.bank = lin.neighbor_bank(
                self.shared_provider,
                self.data,
                cfg.baseline,
                target,
                self.reps,
                self.seed,
                cfg.posterior_draws,
                cfg.knn_k,
                size=size,
            )
        else:
            lin.validate_target(self.impl, target)
            self.bank = lin.predictive_totals(
                self.impl, self.data, cfg.baseline, self.reps, self.seed, size=size
            )
        self.audit["lin"] = dict(
            aggregation=cfg.lin_aggregation,
            tie="min_abs_split_zero",
            sampling="baseline_joint_ppd_nested",
            paired_across_prior_locations=True,
        )

    def _prepare_clarke(self):
        cfg = self.cfg
        report = dict(
            variant=cfg.clarke_variant,
            alpha=cfg.clarke_alpha,
            tie="smallest_m",
            enumeration="empirical_multisets_with_replacement",
            rendering_cap_applied=False,
        )
        if cfg.clarke_estimator == "knn":
            n = len(self.data["y"])
            fits = sum(comb(n + int(m) - 1, int(m)) for m in self.grid)
            report.update(
                estimator="knn",
                clarke_max_fits=cfg.clarke_max_fits,
                baseline_fits_upper_bound=len(self.plan.locations) * fits,
            )
        else:
            self.search = clarke.EmpiricalSearch(self.data["y"], self.grid, cfg.model)
        self.audit["clarke"] = report

    def evaluate_cell(self, index, archive):
        """Score one prior setting and return rows in the declared target order."""
        loc = self.plan.locations[index]
        info = self.plan.interests[index]
        if isinstance(self.impl, StanExperiment):
            self.impl.active = self.cfg.baseline if self.key == "moment" else info
        if self.shared_provider is not None:
            self.shared_provider.accuracy.clear()
            self.shared_provider.hits = 0

        start = process_time()
        writers = [archive.cell(self.key, t.id, loc) if archive else None for t in self.plan.targets]
        if self.key == "lin":
            rule, results = self._lin(info, writers[0])
            record_is18(self.audit, self.key, loc, self.shared_provider)
        elif self.key == "clarke":
            rule, results = self._clarke(info, writers[0])
        elif self.key == "curvature":
            rule, results = self._curvature(info, loc, writers[0])
        else:
            provider = self._provider()
            if self.key == "coverage":
                rule, results = self._coverage(info, provider, writers)
            elif self.key == "wasserstein":
                rule, results = self._wasserstein(info, provider, writers)
            elif self.key == "moment":
                rule, results = self._moment(info, provider, writers)
            else:
                raise ValueError(f"Unknown method {self.key}")
            record_is18(self.audit, self.key, loc, provider)
        self.audit["rules"][self.key] = rule
        return _collect_results(self.key, self.plan.targets, loc, rule, results, process_time() - start)

    def _coverage(self, info, provider, writers):
        cfg = self.cfg
        if cfg.cp_region == "knn_hdr":
            results = coverage.neighbor_deletion(
                self.impl,
                self.data,
                info,
                cfg.baseline,
                self.grid,
                self.orders,
                provider,
                self.plan.targets,
                writers,
                self.seed,
                cfg.posterior_draws,
                cfg.knn_k,
            )
            return "two_arm_subsample_knn_hdr95_H1_symmetric", results
        return coverage.estimate_targets(
            self.impl,
            self.data,
            info,
            cfg.baseline,
            self.plan.targets,
            self.grid,
            self.seed,
            provider,
            writers,
            self.orders,
        )

    def _wasserstein(self, info, provider, writers):
        targets = self.plan.targets
        if len(targets) > 1:
            return wasserstein.estimate_targets(
                self.impl,
                self.data,
                info,
                self.cfg.baseline,
                targets,
                self.grid,
                self.reps,
                self.seed,
                provider,
                writers,
            )
        rule, result = wasserstein.estimate(
            self.impl,
            self.data,
            info,
            self.cfg.baseline,
            targets[0],
            self.grid,
            self.reps,
            self.seed,
            provider,
            writers[0],
        )
        return rule, [result]

    def _moment(self, info, provider, writers):
        results = []
        for target, writer in zip(self.plan.targets, writers, strict=True):
            rule, result = moment.estimate(
                self.impl,
                self.data,
                info,
                self.cfg.baseline,
                target,
                self.grid,
                self.reps,
                self.seed,
                self.risk,
                provider,
                writer,
                self.gate,
            )
            report = moment_audit(result, self.risk)
            if len(self.plan.targets) == 1:
                self.audit["moment"] = report
                results.append(result)
            else:
                self.audit.setdefault("moment_targets", {})[target.id] = report
                results.append({"epss": result["epss"]})
        return rule, results

    def _lin(self, info, writer):
        cfg = self.cfg
        target = self.plan.targets[0]
        callback = writer.lin if writer else None
        if cfg.lin_estimator == "knn":
            result, _, _ = lin.neighbor_cell(
                self.shared_provider,
                self.bank,
                info,
                target,
                self.grid,
                self.seed,
                cfg.posterior_draws,
                cfg.lin_aggregation,
                callback,
            )
            return "lin_knn_kl_" + cfg.lin_aggregation, [result]
        result, _, _ = lin.cell(
            self.impl,
            self.data,
            info,
            cfg.baseline,
            target,
            self.grid,
            self.reps,
            self.seed,
            cfg.lin_aggregation,
            self.bank,
            on_paths=callback,
        )
        return "lin_kl_" + cfg.lin_aggregation, [result]

    def _clarke(self, info, writer):
        cfg = self.cfg
        target = self.plan.targets[0]
        if cfg.clarke_estimator == "knn":
            result, curve, _ = clarke.knn_cell(
                self._provider(),
                self.data,
                info,
                cfg.baseline,
                target,
                self.grid,
                self.seed,
                cfg.posterior_draws,
                cfg.knn_k,
            )
        else:
            result, curve, _ = clarke.empirical_kl_cell(
                self.impl,
                self.data,
                info,
                cfg.baseline,
                target,
                self.grid,
                cfg.clarke_variant,
                cfg.clarke_alpha,
                prepared=self.search,
            )
        _write_curve(writer, curve)
        rule = "empirical_clarke_" + ("knn_" if cfg.clarke_estimator == "knn" else "") + cfg.clarke_variant
        return rule, [result]

    def _curvature(self, info, loc, writer):
        cfg = self.cfg
        target = self.plan.targets[0]
        if cfg.epsilon_prior is not None:
            weak = (
                prior_at(cfg.epsilon_prior, cfg.epsilon_field, loc)
                if cfg.epsilon_field
                else cfg.epsilon_prior
            )
            result = curvature.predictive_curve(
                self.impl, self.data, info, weak, target, self.grid, self.reps, self.seed, cfg.curvature_step
            )
            diagnostics = result["diagnostics"]
            _write_curve(writer, diagnostics["curve"])
            self.audit["curvature"]["cells"].append(dict(location=loc, **diagnostics))
            return "morita_2008_prior_predictive_" + diagnostics["scope"], [result]
        result, curve = curvature.builtin_curve(
            self.impl, self.data, info, target, self.grid, self._provider(), self.seed, cfg.epsilon_c
        )
        _write_curve(writer, curve)
        c = cfg.epsilon_c
        return f"pre_data_curvature_c{int(c) if c.is_integer() else c}", [result]


def _write_curve(writer, curve):
    if writer and writer.candidates:
        for row in curve:
            writer.candidate(None, row["m"], "", row["loss"])


def _collect_results(key, targets, location, rule, results, elapsed):
    """Shared fits have a single cell time. Preserve the single-target output schema."""
    if len(targets) > 1:
        return [
            dict(
                method=METHODS[key],
                target=t.id,
                location=location,
                **res,
                rule=rule,
                cell_cpu_seconds=elapsed,
            )
            for t, res in zip(targets, results, strict=True)
        ]
    (result,) = results
    row = dict(
        method=METHODS[key],
        target=targets[0].id,
        location=location,
        epss=result["epss"],
        rule=rule,
        cpu_seconds=elapsed,
    )
    for name in ("mean_min_loss", "match_bracketed"):
        if name in result:
            row[name] = result[name]
    if key == "lin":
        row.update({name: result[name] for name in lin.ORDERS})
    if key == "clarke":
        for name in ("min_kl", "best_sum", "best_indices", "excluded_improper", "status"):
            if name in result:
                row[name] = result[name]
    return [row]


def _finish_frame(frame, audit, started, dest, chunk):
    """Publish summary and settings once; worker chunks only return their records."""
    if chunk is None:
        audit["execution"]["wall_seconds"] = perf_counter() - started
    frame.attrs["settings"] = audit
    if dest and chunk is None:
        write_json(dest / "settings.json", audit)
        frame.to_csv(dest / "epss.csv", index=False)
    return frame

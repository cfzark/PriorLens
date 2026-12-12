"""Resolved analysis settings and optional path and candidate archives."""

import csv
import gzip
import warnings

import numpy as np

from priorlens.core import digest
from priorlens.presets import MODELS


class DetailArchive:
    """Own optional compressed CSV writers for one compact run.

    Writers open lazily on the caller’s exit stack; posterior draws are not
    archived.
    """

    def __init__(self, stack, dest, level):
        self.stack, self.dest, self.level = stack, dest, level
        self.writers = {}

    def cell(self, method, target, location):
        """Bind subsequent records to one method, target and prior setting."""
        return CellDetails(self, dict(method=method, target=target, location=location))

    def write(self, table, identity, row):
        """Append a record, opening the compressed table on its first use."""
        if table not in self.writers:
            fields = (
                ["path", "best_m", "best_abs_m", "direction", "discrepancy"]
                if table == "paths"
                else ["path", "m", "direction", "discrepancy", "r1", "r2", "fixed_risk", "candidate_risk"]
            )
            handle = self.stack.enter_context(
                gzip.open(self.dest / (table + ".csv.gz"), "wt", newline="", encoding="utf-8")
            )
            writer = csv.DictWriter(handle, fieldnames=[*identity, *fields])
            writer.writeheader()
            self.writers[table] = writer
        self.writers[table].writerow({**identity, **row})


class CellDetails:
    """Attach method, target and prior location to the path and candidate records for one cell."""

    def __init__(self, archive, identity):
        self.archive, self.identity = archive, identity
        self.candidates = archive.level == "candidates"

    def path(self, path, m, magnitude, direction, loss):
        """Record the signed selection, winning magnitude and attained loss.

        A split tie can have best_m zero but positive best_abs_m. In that
        case discrepancy is not necessarily the loss at zero.
        """
        self.archive.write(
            "paths",
            self.identity,
            dict(path=path, best_m=int(m), best_abs_m=int(magnitude), direction=direction, discrepancy=loss),
        )

    def candidate(self, path, m, direction, loss, **extra):
        """Record a signed comparison and any supporting coverages or risks."""
        self.archive.write(
            "candidates",
            self.identity,
            dict(path=path, m=int(m), direction=direction, discrepancy=loss, **extra),
        )

    def lin(self, grid, losses, selections):
        """Save pathwise KL minima even when the summary selects after averaging."""
        for i, (curve, m) in enumerate(zip(losses, selections)):
            best = curve.min()
            magnitude = np.abs(grid[curve == best]).min()
            self.path(i, m, magnitude, "split" if m == 0 and magnitude else "", best)
            if self.candidates:
                for k, loss in zip(grid, curve):
                    self.candidate(i, k, "", loss)


def analysis_settings(plan, *, worker):
    """Describe inputs before the worker or local model starts fitting."""
    cfg = plan.config
    audit = dict(
        model=cfg.model,
        methods=plan.methods,
        field=cfg.field,
        locations=plan.locations,
        interest=cfg.interest,
        baseline=cfg.baseline,
        baseline_truncation=plan.support,
        seed=cfg.seed,
        reps=cfg.reps,
        reps_by_method=plan.budgets,
        method_seeds=plan.seeds,
        seed_scheme=cfg.seed_scheme,
        posterior_draws=cfg.posterior_draws,
        resolved_interests=plan.interests,
        details=cfg.details,
        moment_style=cfg.moment_style,
        model_options=cfg.model_options,
        data_checksum=digest(cfg.data),
        stan_sha256=None,
        row_fields=list(cfg.row_fields),
        candidates={},
        rules={},
        path_admissibility={},
    )
    targets = [vars(t) | {"coordinates": [vars(c) for c in t.coordinates]} for t in plan.targets]
    if cfg.targets is None:
        audit["target"] = targets[0]
    else:
        audit["targets"] = targets
    if max(t.dimension for t in plan.targets) > 2:
        message = (
            "High-dimensional joint target: check posterior sampling diagnostics and repeat with larger "
            "numerical budgets. Compare candidate losses and EPSS across seeds; credible-region "
            "coverage, kNN estimates and sliced distances can be inaccurate at default budgets."
        )
        audit["high_dimensional_target"] = dict(
            dimensions={t.id: t.dimension for t in plan.targets}, guidance=message
        )
        if not worker:
            warnings.warn(message, UserWarning, stacklevel=4)
    if cfg.model not in MODELS:
        if cfg.stan_backend != "nuts":
            audit["sobol_power"] = cfg.sobol_power or (15 if cfg.adapter else 12)
        if "wasserstein" in plan.methods:
            audit["projections"] = cfg.projections or 64
    if plan.neighbors:
        audit["knn"] = dict(
            k=cfg.knn_k,
            posterior_cloud_cap=cfg.posterior_draws,
            lin_estimator=cfg.lin_estimator,
            clarke_estimator=cfg.clarke_estimator,
            cp_region=cfg.cp_region,
            weighted_nodes="thin_once_by_w_over_max",
            metric="euclidean_declared_coordinates",
        )
    return audit


def record_is18(audit, key, location, provider):
    """Append Lupus IS18 fit diagnostics for this method and location without changing the fits."""
    if provider is None or not provider.settings.get("grouped_logistic_is18") or key == "curvature":
        return
    fits = provider.accuracy
    audit.setdefault("lupus_is18_cells", []).append(
        dict(
            method=key,
            location=location,
            n_fits=len(fits),
            **({"cache_hits": provider.hits} if hasattr(provider, "hits") else {}),
            k_only_warnings=sum(bool(a["k_warning"]) for a in fits),
            warning_fits=[
                dict(fit_key=a["posterior_key"], seed=a["seed"], pareto_k=a["pareto_k"])
                for a in fits
                if a["k_warning"]
            ],
        )
    )


def moment_audit(result, moment):
    components = result["risk_components"]
    return {
        k: components[k]
        for k in (
            "sampling",
            "loss",
            "target_reference",
            "target_reference_source",
            "theta_star",
            "theta_star_source",
            "matching",
            "coupling",
            "aggregation",
            "selection",
        )
    } | {"varying_side": "baseline" if moment["preset"].startswith("reimherr") else "target"}

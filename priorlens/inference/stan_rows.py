"""Stan-only observed-row deletion. No guessed likelihood or predictive RNG."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from priorlens.core import Measure, NumericalFailure
from priorlens.inference.stan_posterior import _nuts_draws, importance_draws, indexed_name


def nuts_controls(options):
    """Resolve per-fit controls separately from EPSS path and cloud budgets."""
    defaults = dict(
        chains=4,
        parallel_chains=1,
        warmup=500,
        sampling=1000,
        adapt_delta=0.95,
        max_treedepth=12,
        stan_min_ess=400,
        thin=1,
    )
    if not isinstance(options, dict) or set(options) - defaults.keys():
        raise ValueError(f"nuts_options must be a mapping with keys from {sorted(defaults)}")
    s = {**defaults, **options}
    if any(type(s[k]) is not int or s[k] < 1 for k in defaults if k != "adapt_delta"):
        raise ValueError("NUTS counts must be positive integers")
    if (
        s["chains"] < 2
        or s["parallel_chains"] > s["chains"]
        or s["thin"] > s["sampling"]
        or type(s["adapt_delta"]) not in (int, float)
        or not 0 < s["adapt_delta"] < 1
    ):
        raise ValueError(
            "NUTS needs at least two chains, parallel_chains <= chains, thin <= sampling and 0 < adapt_delta < 1"
        )
    return s


class StanRows:
    """Fit the same fixed-dimensional Stan parameterization on aligned row subsets. Return target measures from checked IS or NUTS; deletion needs no response generator."""

    name = "stan"

    def __init__(self, source, data, rows, stack, *, sobol_power=12, nuts=None):
        self.rows, self.nuts = rows, nuts
        self.sobol_power = sobol_power
        self.diagnostics = {"fits": 0, "failed_diagnostics": 0, "posterior_propriety": "not verified"}
        if "y" not in rows or any(k not in data or len(data[k]) != len(data["y"]) for k in rows):
            raise ValueError("row_fields must include y and name all aligned observation arrays")
        if data.get("N", len(data["y"])) != len(data["y"]):
            raise ValueError("N does not match y")
        work = Path(stack.enter_context(TemporaryDirectory()))
        self.source = work / "model.stan"
        shutil.copyfile(source, self.source)
        self.library = None
        if nuts is not None:
            try:
                from cmdstanpy import CmdStanModel
            except ImportError as e:
                raise ValueError("NUTS requires priorlens-science[stan] and configured CmdStan") from e
            self.cmdstan = CmdStanModel(stan_file=str(self.source))

    def _load_bridge(self):
        if self.library is None:
            try:
                import bridgestan as bs
            except ImportError as e:
                raise ValueError(
                    "This Stan operation requires priorlens-science[bridge] and a configured BridgeStan toolchain"
                ) from e
            self.bs = bs
            self.library = str(bs.compile_model(str(self.source)))

    def subset(self, data, indices):
        """Select the same indices in every row field and update the Stan data size."""
        return {**data, **{key: [data[key][i] for i in indices] for key in self.rows}, "N": len(indices)}

    def measure(self, data, prior, target, seed):
        """Fit once and project the parameter points to a single target."""
        return self.measures(data, prior, [target], seed)[0]

    def payload(self, data, prior):
        """Combine observations, row count and prior inputs without overwriting data."""
        if set(data) & set(prior) or "N" in prior:
            raise ValueError("Stan prior-data keys must not overwrite observed data")
        return {**data, "N": len(data["y"]), **prior}

    def kernel(self, data, prior, seed):
        """Instantiate the compiled BridgeStan model for one dataset and prior."""
        payload = self.payload(data, prior)
        self._load_bridge()
        return self.bs.StanModel(self.library, payload, seed=int(seed) % (2**32 - 1))

    def fitted_points(self, data, prior, seed):
        """Return parameter names, joint points, weights and fit diagnostics.

        The backend is NUTS when configured and importance sampling otherwise.
        The fit covers all model parameters, including nuisance coordinates.
        Numerical diagnostics do not verify mathematical propriety.
        """
        seed = int(seed) % (2**32 - 1)
        if self.nuts is not None:
            # Raw chains are temporary per candidate, not accumulated per grid.
            with TemporaryDirectory(dir=self.source.parent) as tmp:
                points, w, names, diag, _ = _nuts_draws(
                    self.cmdstan, self.payload(data, prior), self.nuts, seed or 1, Path(tmp) / "chains", ()
                )
            self.diagnostics["fits"] += 1
            for k, aggregate in (("rhat", max), ("ess_bulk", min), ("ess_tail", min)):
                label = ("max_" if k == "rhat" else "min_") + k
                self.diagnostics[label] = aggregate(self.diagnostics.get(label, diag[k]), diag[k])
            for k in ("divergences", "max_treedepth_hits"):
                self.diagnostics[k] = self.diagnostics.get(k, 0) + diag[k]
            if not diag["converged"]:
                self.diagnostics["failed_diagnostics"] += 1
                raise NumericalFailure(f"Stan NUTS failed diagnostics: {diag}")
            return names, points, w, diag
        model = self.kernel(data, prior, seed)
        names = [indexed_name(x) for x in model.param_names(include_tp=False, include_gq=False)]
        points, weights, diag, _ = importance_draws(model, {"sobol_power": self.sobol_power}, seed)
        self.diagnostics["fits"] += 1
        for key, label, reduce in (
            ("importance_ess", "min_importance_ess", min),
            ("max_weight", "max_importance_weight", max),
            ("split_mean_sd_error", "max_split_mean_sd_error", max),
        ):
            self.diagnostics[label] = reduce(self.diagnostics.get(label, diag[key]), diag[key])
        if not diag["converged"]:
            self.diagnostics["failed_diagnostics"] += 1
            raise NumericalFailure(f"Stan importance sampling failed diagnostics: {diag}")
        return names, points, weights, diag

    def measures(self, data, prior, targets, seed):
        """Project one joint fit onto all requested targets with shared point weights."""
        names, points, weights, _ = self.fitted_points(data, prior, seed)
        if any(c.variable not in names for target in targets for c in target.coordinates):
            raise ValueError(f"Unknown Stan target; available parameters: {names}")
        draws = dict(zip(names, points.T))
        return [Measure(target.values(draws), weights) for target in targets]

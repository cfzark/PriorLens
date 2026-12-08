"""Stan-only observed-row deletion. No guessed likelihood or predictive RNG."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import numpy as np
from priorlens.core import Measure, NumericalFailure
from priorlens.inference.stan_posterior import importance_draws, indexed_name


class StanRows:
    name = "stan"

    def __init__(self, source, data, rows, stack):
        try:
            import bridgestan as bs
        except ImportError as e:
            raise ValueError("Stan-only EPSS needs priorlens-science[bridge] and a configured BridgeStan toolchain") from e
        self.bs, self.rows = bs, rows
        if "y" not in rows or any(k not in data or len(data[k]) != len(data["y"]) for k in rows):
            raise ValueError("row_fields must include y and name all aligned observation arrays")
        if data.get("N",len(data["y"])) != len(data["y"]):
            raise ValueError("N does not match y")
        work = Path(stack.enter_context(TemporaryDirectory()))
        path = work/"model.stan"
        shutil.copyfile(source,path)
        self.library = str(bs.compile_model(str(path)))

    def subset(self, data, indices):
        return {**data, **{key:[data[key][i] for i in indices] for key in self.rows}, "N":len(indices)}

    def measure(self, data, prior, target, seed):
        return self.measures(data,prior,[target],seed)[0]

    def measures(self,data,prior,targets,seed):
        if set(data) & set(prior) or "N" in prior:
            raise ValueError("Stan prior-data keys must not overwrite observed data")
        payload = {**data, "N":len(data["y"]), **prior}
        model = self.bs.StanModel(self.library,payload,seed=seed)
        names = [indexed_name(x) for x in model.param_names(include_tp=False,include_gq=False)]
        if any(c.variable not in names for target in targets for c in target.coordinates):
            raise ValueError(f"Unknown Stan target; available parameters: {names}")
        points, weights, diag, _ = importance_draws(model,{"sobol_power":12},seed)
        if not diag["converged"]:
            raise NumericalFailure(f"Stan importance sampling failed diagnostics: {diag}")
        draws = dict(zip(names,points.T))
        return [Measure(target.values(draws),weights) for target in targets]

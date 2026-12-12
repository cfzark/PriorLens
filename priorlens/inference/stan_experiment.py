"""Row-wise Stan experiments: keep design rows intact; get responses from Stan RNG."""

import numpy as np

from priorlens.core import DefinitionError, Measure, UncertifiedMoment, digest
from priorlens.inference.quadrature import WeightedPosterior
from priorlens.inference.stan_posterior import indexed_name


class StanCloud(WeightedPosterior):
    def target(self, target, size=1024, seed=123):
        return Measure(target.values(dict(zip(self.model.variables, self.points.T))), self.weights)


class StanExperiment:
    """Adapt a fixed-dimensional Stan model to row-wise EPSS comparisons.

    Design fields travel with each observed response. Prediction uses
    generated quantities on resampled designs, not bootstrapped outcomes.
    Models whose parameter dimension depends on N need a different adapter.
    """

    name, unit = "stan_rows", "observation"

    def __init__(self, rows, data, prior, *, response, placeholder, moments, mean_field):
        self.rows, self.fields, self.original = rows, list(rows.rows), data
        self.response, self.placeholder, self.moments, self.mean_field = (
            response,
            placeholder,
            moments,
            mean_field,
        )
        self.curvature_design_fields = [v for v in self.fields if v != "y"]
        self.options = dict(design="empirical_rows", fields=self.fields, response=response)
        self.active = prior
        self.variables = self.names(rows.kernel(data, prior, 123))
        self.dimension = len(self.variables)
        self.empty = self.subset(data, [])
        self.prior_cache = None

    @staticmethod
    def names(kernel):
        """List natural parameter names, excluding transforms and generated quantities."""
        return [indexed_name(x) for x in kernel.param_names(include_tp=False, include_gq=False)]

    def validate_data(self, data):
        return data

    def validate_prior(self, p):
        if not isinstance(p, dict) or not p or set(p) != set(self.active):
            raise DefinitionError("All Stan priors must supply the same hyperparameter fields")

    def subset(self, data, indices, auxiliary=False):
        """Retain complete observation rows, including all declared predictors."""
        return self.rows.subset(data, indices)

    def append(self, data, additional):
        """Concatenate generated and observed rows and update the sample size."""
        return {
            **data,
            **{f: list(data[f]) + list(additional[f]) for f in self.fields},
            "N": len(data["y"]) + len(additional["y"]),
        }

    def optimized(self, data, prior, settings=None, seed=123):
        """Fit the configured Stan backend and align columns with the full model order."""
        names, p, w, diag = self.rows.fitted_points(data, prior, seed)
        if len(names) != len(self.variables) or set(names) != set(self.variables):
            raise DefinitionError("Stan parameters must not change dimension or identity with sample size")
        if names != self.variables:
            p = p[:, [names.index(name) for name in self.variables]]
        return StanCloud(self, data, prior, p, w, diag)

    def check_target_moments(self, data, prior, target, order):
        """Check the user's declared moment order, not moments estimated from draws."""
        if self.moments < order:
            raise UncertifiedMoment(
                f"Stan cannot certify target moments; declare stan_finite_moments >= {order} only if justified"
            )
        return dict(certified=True, source="user_declaration", order=order)

    def simulate(self, theta, count, rng, design):
        """Generate new responses conditional on one full natural parameter vector.

        Draw row indices with replacement from the empirical design. Use the
        same indices for all predictors, and fill y with the configured
        placeholder. The generated response must not depend on those dummy
        values. This is a prediction step, not a new posterior fit.
        """
        ix = rng.integers(len(self.original["y"]), size=int(count))
        d = {
            **self.empty,
            **{f: [design[f][i] for i in ix] for f in self.curvature_design_fields},
            "N": int(count),
            "y": [self.placeholder] * int(count),
        }
        if not count:
            return d
        seed = int(rng.integers(1, 2**31))
        kernel = self.rows.kernel(d, self.active, seed)
        if self.names(kernel) != self.variables:
            raise DefinitionError("Empirical prediction requires fixed-dimensional Stan parameters")
        names = kernel.param_names(include_tp=False, include_gq=True)
        required = [f"{self.response}.{i+1}" for i in range(count)]
        params = set(kernel.param_names(include_tp=False, include_gq=False))
        lookup = {v: i for i, v in enumerate(names) if v not in params}
        if any(n not in lookup for n in required) or f"{self.response}.{count+1}" in lookup:
            raise DefinitionError(
                f"Stan generated quantities must provide {self.response}[1:N] for new responses"
            )
        z = kernel.param_unconstrain(np.asarray(theta, dtype=float))
        g = kernel.param_constrain(z, include_tp=False, include_gq=True, rng=kernel.new_rng(seed))
        y = np.asarray(g)[[lookup[n] for n in required]]
        if not np.isfinite(y).all():
            raise DefinitionError("Nonfinite Stan predictive response")
        if all(type(v) is int for v in self.original["y"]) and np.all(y == np.floor(y)):
            y = y.astype(int)
        d["y"] = y.tolist()
        return d

    def prior_mean(self, prior):
        """Read the exact full natural-scale prior mean supplied for curvature matching."""
        if not self.mean_field or self.mean_field not in prior:
            raise DefinitionError(
                "Stan Morita needs stan_prior_mean_field naming the exact full natural-coordinate prior mean"
            )
        return np.atleast_1d(prior[self.mean_field]).astype(float)

    def draw_prior(self, prior, rng):
        """Draw one full vector from the cached zero-observation prior fit."""
        key = digest(prior)
        if self.prior_cache is None or self.prior_cache[0] != key:
            post = self.optimized(self.empty, prior, seed=int(rng.integers(1, 2**31)))
            self.prior_cache = (key, post)
        draws = self.prior_cache[1].sample(1, rng)
        return [draws[v][0] for v in self.variables]

    def _density(self, points, data, prior):
        kernel = self.rows.kernel(data, prior, 123)
        if self.names(kernel) != self.variables or kernel.param_unc_num() != self.dimension:
            raise DefinitionError(
                "Stan block curvature needs independent natural coordinates on an interior point"
            )
        return np.array(
            [
                kernel.log_density(
                    kernel.param_unconstrain(np.asarray(x, dtype=float)), jacobian=False, propto=False
                )
                for x in points
            ]
        )

    def logprior(self, points, prior):
        """Evaluate the natural-scale prior kernel by setting N to zero."""
        return self._density(points, self.empty, prior)

    def loglik(self, points, data):
        """Subtract the zero-row kernel to isolate the likelihood for curvature."""
        return self._density(points, data, self.active) - self.logprior(points, self.active)

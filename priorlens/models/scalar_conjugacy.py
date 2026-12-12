"""Unbounded scalar conjugate updates for one fit or arrays of sufficient statistics."""

import numpy as np
from scipy import stats

from priorlens.core import DefinitionError, InadmissiblePosterior


def posterior_parameters(model, prior, n, total, *, failures_first=False):
    """Return (mean, variance), (shape, rate), or (success shape, failure shape).

    n and total may broadcast across paths and candidates. Lin historically
    accumulates binomial failures before adding the prior; keep its rounding.
    Bounded priors must use the separate bounded-posterior provider.
    """
    family = prior["family"]
    offset = 0.5 if family == "jeffreys" else 1.0
    if model.name == "normal_known":
        if family not in {"normal", "flat", "jeffreys"}:
            raise DefinitionError("Normal conjugacy requires normal/flat/Jeffreys prior")
        var = model.options.get("sigma", 1.0) ** 2
        prec0 = 1 / prior["sd"] ** 2 if family == "normal" else 0.0
        precision = prec0 + n / var
        if np.any(precision <= 0):
            raise InadmissiblePosterior("Improper empty-data posterior")
        v = 1 / precision
        return (prec0 * prior.get("mean", 0) + total / var) * v, v
    if model.name == "poisson_gamma":
        if family not in {"gamma", "flat", "jeffreys"}:
            raise DefinitionError("Poisson conjugacy requires gamma/flat/Jeffreys prior")
        a, b = prior.get("shape", offset) + total, prior.get("rate", 0.0) + n
        if np.any(a <= 0) or np.any(b <= 0):
            raise InadmissiblePosterior("Improper gamma posterior")
        return a, b
    if model.name == "beta_binomial":
        if family not in {"beta", "flat", "jeffreys"}:
            raise DefinitionError("Binomial conjugacy requires beta/flat/Jeffreys prior")
        a, b = prior.get("a", offset), prior.get("b", offset)
        trials = n * model.options.get("trials", 20)
        return a + total, (trials - total + b if failures_first else b + trials - total)
    raise DefinitionError("Expected a supported scalar conjugate model")


def posterior_law(model, prior, n, total, *, observed_mean=None):
    """Construct the law; observed-data Gaussian fits retain the original RNG input bits."""
    a, b = posterior_parameters(model, prior, n, total)
    if model.name == "normal_known":
        if observed_mean is not None:
            sigma = model.options.get("sigma", 1.0)
            if prior["family"] != "normal":
                return stats.norm(observed_mean, sigma / np.sqrt(n))
            if not n:
                return stats.norm(prior["mean"], prior["sd"])
            a = b * (n * observed_mean / sigma**2 + prior["mean"] / prior["sd"] ** 2)
        return stats.norm(a, np.sqrt(b))
    if model.name == "poisson_gamma":
        return stats.gamma(a, scale=1 / b)
    return stats.beta(a, b)

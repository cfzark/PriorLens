"""Posterior laws for the built-in bounded baseline, never used by paper replay."""

import numpy as np
from scipy import special, stats

from priorlens.core import Measure, NumericalFailure, Posterior


class BoxRate:
    """Gamma kernel restricted to [lo, hi]; zero data give a bounded power law."""

    def __init__(self, shape, rate, lo, hi):
        self.a, self.rate, self.lo, self.hi = shape, rate, lo, hi
        self.empty = np.all(np.asarray(rate) == 0)
        if not self.empty:
            self.right = special.gammainc(shape, rate * lo) > 0.5
            self.start = self.prob(shape, rate * lo)
            self.span = self.prob(shape, rate * hi) - self.start
            if not np.all(abs(self.span) > 0):
                raise NumericalFailure("Bounded Gamma interval mass is unresolved; check bounds and units")

    def prob(self, a, x):
        """Choose the gamma CDF or survival probability to avoid tail cancellation."""
        return np.where(self.right, special.gammaincc(a, x), special.gammainc(a, x))

    def cdf(self, x):
        """Return cumulative probability conditional on the specified support."""
        x = np.clip(x, self.lo, self.hi)
        if self.empty:
            return (x**self.a - self.lo**self.a) / (self.hi**self.a - self.lo**self.a)
        return (self.prob(self.a, self.rate * x) - self.start) / self.span

    def ppf(self, u):
        """Invert the bounded distribution, not the unrestricted quantile function."""
        u = np.asarray(u)
        if self.empty:
            return (self.lo**self.a + u * (self.hi**self.a - self.lo**self.a)) ** (1 / self.a)
        # Interpolate both endpoints (avoid 1-u cancellation in right tails).
        prob = (1 - u) * self.start + u * self.prob(self.a, self.rate * self.hi)
        quant = np.where(self.right, special.gammainccinv(self.a, prob), special.gammaincinv(self.a, prob))
        return np.where(u == 0, self.lo, np.where(u == 1, self.hi, quant / self.rate))

    def moment(self, k):
        """Compute the raw moment of order k under the normalized bounded law."""
        a, lo, hi = self.a, self.lo, self.hi
        if self.empty:
            return a / (a + k) * (hi ** (a + k) - lo ** (a + k)) / (hi**a - lo**a)
        span = self.prob(a + k, self.rate * hi) - self.prob(a + k, self.rate * lo)
        return np.prod(a + np.arange(k)) / self.rate**k * (span / self.span)

    def mean(self):
        """Return the mean after conditioning on the support interval."""
        return self.moment(1)

    def var(self):
        """Return the variance about the bounded mean."""
        return self.moment(2) - self.mean() ** 2


def scalar_box_law(model, prior, count, total):
    """Scalar or broadcast nonempty posterior; an all-empty call uses the bounded prior."""
    lo, hi = prior["_support_box"][model.variables[0]]
    if model.name == "normal_known":
        if np.all(np.asarray(count) == 0):
            return stats.uniform(lo, hi - lo)
        loc, sd = total / count, model.options.get("sigma", 1.0) / np.sqrt(count)
        return stats.truncnorm((lo - loc) / sd, (hi - loc) / sd, loc=loc, scale=sd)
    return BoxRate((0.5 if prior["family"] == "jeffreys" else 1.0) + total, count, lo, hi)


class ScalarBoxPosterior(Posterior):
    """Scalar posterior normalized on the baseline's fixed natural-scale interval."""

    def __init__(self, model, data, prior):
        super().__init__(model, data, prior, "bounded_scalar", {"converged": True})
        y = data["y"]
        self.rv = scalar_box_law(model, prior, len(y), np.sum(y))

    def sample(self, size, rng):
        """Draw by inversion of the restricted CDF, without clipping."""
        return {self.model.variables[0]: self.rv.ppf(rng.random(size))}

    def target(self, target, size=1024, seed=123):
        """Map bounded quantiles and the CDF into the requested scalar coordinate."""
        (c,) = target.coordinates
        if c.transform not in ("identity", "log") or (
            c.transform == "log" and self.model.name != "poisson_gamma"
        ):
            raise ValueError(
                "Unsupported baseline truncation combination for scalar coordinate: " + c.transform
            )
        rv = self.rv
        quantile = lambda p: c.forward(rv.ppf(p))
        values = quantile((np.arange(size) + 0.5) / size)
        mean = covariance = None
        if c.transform == "identity":
            mean = np.array([rv.mean() / c.scale])
            covariance = np.array([[rv.var() / c.scale**2]])
            if not np.isfinite(mean).all() or not np.isfinite(covariance).all() or covariance[0, 0] <= 0:
                raise NumericalFailure(
                    "Could not resolve finite bounded posterior moments at the supplied limits"
                )
        return Measure(
            values,
            np.ones(size),
            ppf=quantile,
            cdf=lambda x: rv.cdf(c.inverse(x)),
            mean=mean,
            covariance=covariance,
        )


class NIGBoxPosterior(Posterior):
    """Condition the joint conjugate proposal on the box by rejection, not clipping.

    Existing admissibility/moment gates are retained; this backend requires a
    proper unbounded proposal for nonempty data. An empty dataset uses the
    normalized bounded prior directly. Never drop a path for poor acceptance.
    """

    def __init__(self, model, data, prior):
        from priorlens.models.builtin import ConjugatePosterior

        super().__init__(model, data, prior, "bounded_nig_rejection", {"converged": True})
        self.proposal = (
            ConjugatePosterior(model, data, {k: v for k, v in prior.items() if k != "_support_box"})
            if len(data["y"])
            else None
        )

    def sample(self, size, rng):
        """Draw the prior directly for empty data; otherwise reject outside the box.

        Accept a joint draw only if every bounded coordinate is inside.
        Exhausting the budget raises NumericalFailure rather than silently
        substituting the unrestricted conjugate posterior.
        """
        if self.proposal is None:
            box = self.prior["_support_box"]
            mu = rng.uniform(*box["mu"], size=size)
            if self.prior["family"] == "jeffreys":
                v = np.exp(rng.uniform(*np.log(box["sigma2"]), size=size))
            else:
                v = self.prior["eta"] / rng.gamma(self.prior["kappa"], size=size)
            return {"mu": mu, "sigma2": v}
        batches = {name: [] for name in self.model.variables}
        needed, proposals, budget = size, 0, max(8192, 64 * size)
        while needed and proposals < budget:
            count = min(max(64, needed), budget - proposals)
            draw = self.proposal.sample(count, rng)
            keep = np.ones(count, dtype=bool)
            for key, (lo, hi) in self.prior["_support_box"].items():
                keep &= (lo <= draw[key]) & (draw[key] <= hi)
            for key in batches:
                batches[key].append(draw[key][keep][:needed])
            needed -= min(needed, int(keep.sum()))
            proposals += count
        if needed:
            raise NumericalFailure(
                "Insufficient accepted joint NIG draws inside the baseline bounds; no unbounded fallback"
            )
        return {key: np.concatenate(items) for key, items in batches.items()}

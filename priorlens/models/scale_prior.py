"""Independent mean and scale priors for Gaussian and Eight Schools log-scale targets."""

import numpy as np
from scipy import special, stats
from scipy.integrate import cumulative_trapezoid

from priorlens.core import DefinitionError, InadmissiblePosterior, Measure, NumericalFailure, Posterior
from priorlens.inference.provider import PosteriorProvider
from priorlens.inference.quadrature import SchoolPosterior
from priorlens.models.builtin import BuiltinModel


class ScaleProvider(PosteriorProvider):
    """Compact log-scale matching only: stream risk fits, not B dense grids."""

    def remember(self, key, post):
        """Retain only recent fits to bound memory during repeated risk calculations."""
        super().remember(key, post)
        while len(self.cache) > 8:
            self.cache.popitem(last=False)

    def fit_many(self, datasets, prior, seeds, anchor=None):
        """Stream individual fits unless the nonempty Schools batch path is enabled."""
        if len(datasets) != len(seeds):
            raise DefinitionError("Fit seed count mismatch")
        if self.settings.get("school_engine") == "batched" and all(len(d["y"]) for d in datasets):
            return super().fit_many(datasets, prior, seeds, anchor)
        return (self.fit(d, prior, s, anchor) for d, s in zip(datasets, seeds))


def resolve_prior(p, model):
    """Translate an IG variance or half-t SD specification into scale-model fields."""
    if p.get("family") == "schools" and model == "eight_schools":
        if p.get("tau_kind") not in ("half_t", "half_cauchy"):
            raise DefinitionError("Use a half-t or half-Cauchy comparator for the IG scale experiment")
        return dict(p)
    family = p.get("family")
    keys = {"family", "mu_mean", "mu_sd"} | ({"epsilon"} if family == "ig_epsilon" else {"df", "scale"})
    if family not in ("ig_epsilon", "half_t") or set(p) - keys:
        raise DefinitionError(
            "Use ig_epsilon(epsilon) or half_t(df,scale) with an independent Normal mean prior"
        )
    q = dict(family="schools", mu_mean=float(p.get("mu_mean", 0)), mu_sd=float(p.get("mu_sd", 25)))
    if family == "ig_epsilon":
        e = float(p["epsilon"])
        return dict(q, tau_kind="ig_variance", ig_shape=e, ig_scale=e, tau_scale=1.0)
    return dict(q, tau_kind="half_t", tau_scale=float(p["scale"]), tau_df=float(p["df"]))


class ScaleModel(BuiltinModel):
    """Compare marginal log standard deviations with an independent mean prior.

    The Gaussian scale is the observation SD; the Schools scale is the
    between-school SD. Neither is a variance. Inverse-gamma inputs are
    defined on squared SD, not on the log coordinate used for comparison.
    """

    supports_empty_data = True

    @property
    def supports_moment_preflight(self):
        """Whether sample size alone supports the preset's early moment checks."""
        return self.name == "eight_schools"

    def __init__(self, name):
        super().__init__("eight_schools")
        self.name = name
        if name == "gaussian_scale":
            self.variables = ["mu", "sigma"]
            self.unit = "observation"

    def validate_scale_target(self, t):
        """Require a single log-SD target for this independent-scale implementation."""
        if len(t.coordinates) != 1 or (t.coordinates[0].variable, t.coordinates[0].transform) != (
            self.variables[1],
            "log",
        ):
            raise DefinitionError("The independent-scale experiment matches marginal log scale only")

    def validate_prior(self, p):
        """Check that the normal mean prior and scale hyperparameters are valid."""
        vals = [p["mu_sd"], p["tau_scale"]]
        vals += [p["ig_shape"], p["ig_scale"]] if p["tau_kind"] == "ig_variance" else [p.get("tau_df", 1)]
        if not all(np.isfinite(v) and v > 0 for v in vals) or not np.isfinite(p["mu_mean"]):
            raise DefinitionError("Use positive finite scale parameters and a finite mean")
        return p

    def check_target_moments(self, data, prior, target, order, *, sample_size=None):
        """Certify log-scale moments on admissible data, not raw variance moments."""
        self.validate_scale_target(target)
        return {"certified": True, "rule": "finite_log_scale_moments"}

    def check_posterior_admissibility(self, data, p):
        """Detect a Gaussian half-t scale singularity before fitting a subset.

        For two or more identical observations, the likelihood after integrating
        out the mean can be nonintegrable at zero scale. A proper half-t prior
        does not fix this. Positive reported school errors change this limit.
        """
        y = data["y"]
        if (
            self.name == "gaussian_scale"
            and p["tau_kind"] != "ig_variance"
            and len(y) >= 2
            and np.ptp(y) == 0
        ):
            raise InadmissiblePosterior("Half-t baseline needs distinct observations at sample sizes >=2")

    def logprior(self, theta, p):
        """Evaluate the density in mean and SD, including the variance-to-SD Jacobian."""
        if p["tau_kind"] != "ig_variance":
            if self.name == "eight_schools":
                return super().logprior(theta, p)
            mu, s = np.atleast_2d(theta).T
            df = 1 if p["tau_kind"] == "half_cauchy" else p["tau_df"]
            return np.where(
                s > 0,
                stats.norm.logpdf(mu, p["mu_mean"], p["mu_sd"])
                + np.log(2)
                + stats.t.logpdf(s / p["tau_scale"], df)
                - np.log(p["tau_scale"]),
                -np.inf,
            )
        mu, s = np.atleast_2d(theta).T
        a, b = p["ig_shape"], p["ig_scale"]
        return (
            stats.norm.logpdf(mu, p["mu_mean"], p["mu_sd"])
            + np.log(2)
            + a * np.log(b)
            - special.gammaln(a)
            - (2 * a + 1) * np.log(s)
            - b / s**2
        )

    def simulate(self, theta, count, rng, design):
        """Draw observations or schools at a fixed natural mean and standard deviation."""
        if self.name == "eight_schools":
            return super().simulate(theta, count, rng, design)
        return dict(
            y=rng.normal(theta[0], theta[1], count).tolist(), unit_ids=[f"aux_{i}" for i in range(count)]
        )

    def optimized(self, data, prior, settings=None, seed=123):
        """Use the prior alone for empty data and a collapsed scale grid otherwise."""
        if not data["y"]:
            return EmptyScale(self, data, prior, "analytic_log_scale", dict(converged=True))
        if self.name == "eight_schools":
            return SchoolPosterior(self, data, prior, settings or {})
        return GaussianScale(self, data, prior)


class EmptyScale(Posterior):
    """Prior-only comparison when the candidate retains no observations."""

    def target(self, target, size=1024, seed=123):
        """Return analytic log-scale moments and distribution functions for the prior."""
        self.model.validate_scale_target(target)
        (c,) = target.coordinates
        p = self.prior
        if p["tau_kind"] == "ig_variance":
            a, b = p["ig_shape"], p["ig_scale"]

            def quant(u):
                u = np.asarray(u)
                g = special.gammaincinv(a, 1 - u)
                with np.errstate(divide="ignore"):
                    return 0.5 * (
                        np.log(b) - np.where(g == 0, (np.log1p(-u) + special.gammaln(a + 1)) / a, np.log(g))
                    )

            def cdf(x):
                z = np.log(b) - 2 * x
                return np.where(
                    z < -30,
                    -np.expm1(np.minimum(0, a * z - special.gammaln(a + 1))),
                    special.gammaincc(a, np.exp(np.clip(z, -745, 709))),
                )

            mean = 0.5 * (np.log(b) - special.digamma(a))
            var = 0.25 * special.polygamma(1, a)
        else:
            df = p.get("tau_df", 1) if p["tau_kind"] != "half_cauchy" else 1
            s = p["tau_scale"]

            def quant(u):
                return np.log(s * stats.t.ppf((1 + np.asarray(u)) / 2, df))

            def cdf(x):
                return 2 * stats.t.cdf(np.exp(np.clip(x, -740, 700)) / s, df) - 1

            mean = np.log(s) + 0.5 * (np.log(df) + special.digamma(0.5) - special.digamma(df / 2))
            var = 0.25 * (special.polygamma(1, 0.5) + special.polygamma(1, df / 2))
        off = np.log(c.reference)
        center = (
            mean - off
            if p["tau_kind"] == "ig_variance"
            else np.log(np.sqrt(df) * s / c.reference)
            + 0.5 * (special.digamma(0.5) - special.digamma(df / 2))
        )
        return Measure(
            np.array([center / c.scale]),
            np.ones(1),
            ppf=lambda u: (quant(u) - off) / c.scale,
            cdf=lambda x: cdf(np.asarray(x) * c.scale + off),
            covariance=np.array([[var / c.scale**2]]),
        )


class GaussianScale(Posterior):
    """Integrate out the independent normal mean and normalize on a log-SD grid."""

    def __init__(self, model, data, p):
        super().__init__(model, data, p, "independent_log_scale_grid", dict(converged=True))
        y = np.asarray(data["y"])
        n = y.size
        # Integrate the independent Normal mean analytically, using centered sums.
        t = self.t = np.linspace(-26, 48, round(74 * 32768 / 50) + 1)
        v = np.exp(2 * t)
        den = v + n * p["mu_sd"] ** 2
        self.cm = (v * p["mu_mean"] + n * p["mu_sd"] ** 2 * y.mean()) / den
        self.cv = v * p["mu_sd"] ** 2 / den
        lk = (
            -(n - 1) * t
            - 0.5 * np.sum((y - y.mean()) ** 2) / v
            - 0.5 * np.log(den)
            - 0.5 * n * (y.mean() - p["mu_mean"]) ** 2 / den
        )
        if p["tau_kind"] == "ig_variance":
            lp = -2 * p["ig_shape"] * t - p["ig_scale"] * np.exp(-2 * t)
        else:
            df = p["tau_df"]
            lp = t - (df + 1) / 2 * np.log1p(v / (df * p["tau_scale"] ** 2))
        w = np.exp(lk + lp - (lk + lp).max())
        if w[[0, -1]].max() > 1e-10:
            raise NumericalFailure("Gaussian scale grid does not resolve posterior tails")
        self.F = cumulative_trapezoid(w, t, initial=0)
        self.F /= self.F[-1]
        w[[0, -1]] *= 0.5
        self.w = w / w.sum()

    def sample(self, size, rng):
        """Invert the log-SD CDF and sample the conditional mean given that scale."""
        t = np.interp(rng.random(size), self.F, self.t)
        return dict(
            sigma=np.exp(t),
            mu=rng.normal(np.interp(t, self.t, self.cm), np.sqrt(np.interp(t, self.t, self.cv))),
        )

    def target(self, target, size=1024, seed=123):
        """Transform grid locations to the requested log coordinate, retaining their masses."""
        self.model.validate_scale_target(target)
        (c,) = target.coordinates
        v = (self.t - np.log(c.reference)) / c.scale
        return Measure(
            v, self.w, ppf=lambda u: np.interp(u, self.F, v), cdf=lambda z: np.interp(z, v, self.F)
        )

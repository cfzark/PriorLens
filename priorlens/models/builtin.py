"""Built-in model contracts and conjugate posteriors."""

from __future__ import annotations

import re

import numpy as np
from scipy import stats
from scipy.special import digamma, expit, polygamma

from priorlens.core import DefinitionError, InadmissiblePosterior, Measure, NumericalFailure, Posterior
from priorlens.models.baseline_support import BoxBaseline
from priorlens.models.scalar_conjugacy import posterior_law


class BuiltinModel:
    """Model interface for the conjugate, Eight Schools, and lupus presets.

    The preset determines what constitutes one observed unit. Subsetting or
    generating data must keep the response and its associated design
    information together (for example, a school estimate and its error).
    """

    @property
    def default_risk_aggregation(self):
        """Default reduction of replication risks before matching sample sizes."""
        return "median" if self.name == "lupus_logistic" else "mean"

    supports_moment_preflight = True

    def __init__(self, name, **options):
        if name not in {
            "normal_known",
            "poisson_gamma",
            "beta_binomial",
            "nig",
            "eight_schools",
            "lupus_logistic",
        }:
            raise DefinitionError(f"Unknown built-in model {name}")
        self.name, self.options = name, options
        self.dimension = 1 if name in {"normal_known", "poisson_gamma", "beta_binomial"} else 2
        self.variables = {
            "normal_known": ["mu"],
            "poisson_gamma": ["lambda"],
            "beta_binomial": ["p"],
            "nig": ["mu", "sigma2"],
            "eight_schools": ["mu", "tau"],
            "lupus_logistic": ["beta0", "beta1"],
        }[name]
        self.unit = "school" if name == "eight_schools" else "observation"

    def check_target_moments(self, data, prior, target, order, *, sample_size=None):
        """Check finite moments after transforming the requested coordinates.

        Posterior propriety alone does not guarantee a finite risk. A
        sample-size check can precede fitting; actual subsets may need
        additional checks, for example when all observations coincide.
        """
        from priorlens.models.moment_laws import certify

        return certify(self, data, prior, target, order, sample_size)

    def exact_marginal_moments(self, post, coordinate, focal_id, order):
        """Return an exact marginal summary when the fitted engine provides one."""
        from priorlens.models.moment_laws import conjugate_moments, school_moments

        if post.engine == "analytic" and self.name in {
            "normal_known",
            "poisson_gamma",
            "beta_binomial",
            "nig",
        }:
            return (*conjugate_moments(post, coordinate, order), "analytic_marginals")
        if post.engine == "collapsed_grid" and self.name == "eight_schools":
            return (*school_moments(post, coordinate, focal_id, order), "collapsed_grid_marginals")
        return None

    def validate_prior(self, prior):
        """Check the preset family and hyperparameters, not posterior propriety."""
        if isinstance(prior, BoxBaseline):
            self.validate_prior({k: v for k, v in prior.items() if k != "_support_box"})
            return prior
        if "_support_box" in prior:
            raise DefinitionError("Use baseline_truncation to specify baseline bounds")
        allowed = {
            "normal_known": {"normal", "flat", "jeffreys"},
            "poisson_gamma": {"gamma", "flat", "jeffreys"},
            "beta_binomial": {"beta", "flat", "jeffreys"},
            "nig": {"nig", "flat_mu_ig", "jeffreys"},
            "eight_schools": {"schools"},
            "lupus_logistic": {"student_t"},
        }
        family = prior.get("family")
        if family not in allowed[self.name]:
            raise DefinitionError(f"Prior {family} is not supported for {self.name}")
        fields = {
            "normal": ["mean", "sd"],
            "gamma": ["shape", "rate"],
            "beta": ["a", "b"],
            "nig": ["mu0", "tau0_sq", "kappa", "eta"],
            "flat_mu_ig": ["kappa", "eta"],
            "schools": ["mu_mean", "mu_sd", "tau_kind", "tau_scale"],
            "student_t": ["loc", "scale", "df"],
        }.get(family, [])
        if any(k not in prior for k in fields):
            raise DefinitionError(f"{family} requires {fields}")
        for k, v in prior.items():
            if k in {"family", "tau_kind"}:
                continue
            if not np.all(np.isfinite(np.asarray(v, dtype=float))):
                raise DefinitionError(f"Prior field {k} must be finite")
            if k in {
                "sd",
                "shape",
                "rate",
                "a",
                "b",
                "tau0_sq",
                "kappa",
                "eta",
                "mu_sd",
                "tau_scale",
                "tau_df",
                "tau_log_sd",
                "scale",
                "df",
            } and np.any(np.asarray(v) <= 0):
                raise DefinitionError(f"Prior field {k} must be positive")
        if family == "student_t" and (len(prior["loc"]) != 2 or len(prior["scale"]) != 2):
            raise DefinitionError("Logistic prior vectors must have length two")
        if family == "schools":
            if prior["tau_kind"] not in {"half_t", "half_cauchy", "lognormal", "bounded_uniform"}:
                raise DefinitionError("Unknown tau prior")
            for kind, field in [("half_t", "tau_df"), ("lognormal", "tau_log_sd")]:
                if prior["tau_kind"] == kind and field not in prior:
                    raise DefinitionError(f"{kind} requires {field}")
        return dict(prior)

    def validate_data(self, data):
        """Check observed rows and prepare model-specific fields for later subsets."""
        data = dict(data)
        y = np.asarray(data["y"], dtype=float)
        if y.ndim != 1 or not np.all(np.isfinite(y)):
            raise DefinitionError("y must be a finite vector")
        for name in ["s"] if self.name == "eight_schools" else ["x"] if self.name == "lupus_logistic" else []:
            a = np.asarray(data[name], dtype=float)
            if a.shape != y.shape or not np.all(np.isfinite(a)):
                raise DefinitionError(f"{name} must align with y")
        if self.name == "eight_schools" and np.any(np.asarray(data["s"]) <= 0):
            raise DefinitionError("School standard errors must be positive")
        if self.name in {"poisson_gamma", "beta_binomial", "lupus_logistic"}:
            if np.any(y < 0) or np.any(y != np.floor(y)):
                raise DefinitionError("Discrete outcomes must be nonnegative integers")
            upper = (
                self.options.get("trials", 20)
                if self.name == "beta_binomial"
                else 1 if self.name == "lupus_logistic" else np.inf
            )
            if np.any(y > upper):
                raise DefinitionError("Outcome outside support")
        ids = data.get("unit_ids", [f"{self.unit}_{i+1}" for i in range(len(y))])
        if len(ids) != len(y) or len(set(ids)) != len(ids):
            raise DefinitionError("unit_ids must be unique and align with data")
        data["unit_ids"] = list(ids)
        data["y"] = y.tolist()
        if self.name == "eight_schools":
            # Never re-number theta[k] when a candidate deletes/reorders schools.
            data.setdefault("original_unit_ids", list(ids))
        if self.name == "lupus_logistic" and ({"x_center", "x_divisor"} & data.keys()):
            self.validate_prediction_scale(data)
        return data

    @staticmethod
    def validate_prediction_scale(data):
        if not {"x_center", "x_divisor"} <= data.keys():
            raise DefinitionError(
                "Raw-x predictions require explicit x_center and x_divisor (use 0 and 1 for unscaled x)"
            )
        if (
            not all(np.isscalar(data[k]) and np.isfinite(data[k]) for k in ("x_center", "x_divisor"))
            or data["x_divisor"] <= 0
        ):
            raise DefinitionError("x_center must be finite and x_divisor finite and positive")

    def validate_target(self, target, data):
        """Check coordinate names and, for a school effect, its original unit ID."""
        if self.name == "lupus_logistic":
            predictions = {"p_x_0", "p_x_0.5", "p_x_1", "p_x_1.5", "p_x_2", "risk_difference"}
            if any(c.variable not in set(self.variables) | predictions for c in target.coordinates):
                raise DefinitionError("Unknown logistic target")
            if any(c.variable in predictions for c in target.coordinates):
                self.validate_prediction_scale(data)
        if self.name != "eight_schools":
            return
        original = data.get("original_unit_ids", data["unit_ids"])
        for c in target.coordinates:
            if c.variable in self.variables:
                continue
            match = re.fullmatch(r"theta\[([1-9][0-9]*)\]", c.variable)
            if not match or int(match[1]) > len(original):
                raise DefinitionError(
                    "School target must be theta[k], with a valid 1-based original-school index"
                )
            if target.dimension != 1 or target.focal_unit_id != original[int(match[1]) - 1]:
                raise DefinitionError("theta[k] and focal_unit_id must identify the same original school")
            if data["unit_ids"].count(target.focal_unit_id) != 1:
                raise DefinitionError("Focal original school must occur exactly once")

    def check_posterior_admissibility(self, data, prior):
        """Reject unsupported retained samples before invoking the solver.

        For example, an unbounded NIG Jeffreys baseline needs at least two
        distinct values. The bounded NIG implementation also needs a valid
        unbounded proposal on nonempty subsets. An empty bounded sample
        uses the normalized prior directly. Moment checks are separate.
        """
        n = len(data["y"])
        family = prior["family"]
        if isinstance(prior, BoxBaseline) and n == 0:
            return  # Exact normalized bounded prior, no unbounded proposal required.
        if self.name == "nig" and family != "nig":
            if n == 0:
                raise InadmissiblePosterior("Improper NIG candidate posterior on empty data")
            if family == "jeffreys" and (n < 2 or np.ptp(data["y"]) == 0):
                reason = (
                    "The NIG/Jeffreys backend needs at least two distinct values "
                    f"but found only one among {n} retained observations. "
                    "If the full sample has distinct values, omit candidates for automatic coverage grids."
                )
                if n >= 2:
                    reason += (
                        " If valid subsets of this size exist, you can instead set "
                        "invalid_path_policy='redraw_whole_path' to condition on admissible paths."
                    )
                raise InadmissiblePosterior(reason)
        if self.name in {"normal_known", "poisson_gamma"} and n == 0 and family in {"flat", "jeffreys"}:
            raise InadmissiblePosterior("Improper empty-data baseline posterior")

    def subset(self, data, indices, auxiliary=False):
        """Select aligned rows, including repeated indices for a bootstrap sample."""
        ix = np.asarray(indices, dtype=int)
        result = dict(data)
        for name in ["y", "s", "x", "unit_ids"]:
            if name in data:
                result[name] = np.asarray(data[name])[ix].tolist()
        if auxiliary:
            result["unit_ids"] = [f"aux_{i}" for i in range(len(ix))]
        return result

    def append(self, data, additions):
        """Append predictions and their design fields without replacing observed rows."""
        result = dict(data)
        for name in ["y", "s", "x"]:
            if name in data:
                result[name] = list(data[name]) + list(additions[name])
        result["unit_ids"] = list(data["unit_ids"]) + [f"aux_{i}" for i in range(len(additions["y"]))]
        return result

    def simulate_paired(self, theta, count, rng, design):
        """Use a common design and uniform stream for paired logistic predictions.

        With the same RNG state, different priors can give different binary
        responses because they imply different success probabilities.
        """
        if self.name != "lupus_logistic":
            return self.simulate(theta, count, rng, design)
        # Across priors, same patient and same U; outcomes need not coincide.
        return self.simulate(theta, count, rng, design, paired_binary=True)

    def simulate(self, theta, count, rng, design, *, paired_binary=False):
        """Generate count new observations conditional on one full parameter vector.

        Supply theta in natural model order, even for a marginal comparison.
        For example, predicting a response for slope EPSS still needs the
        intercept. The caller determines which posterior supplies theta.

        For logistic data, sample predictors with replacement from design.
        For schools, resample standard errors, draw a new school effect for
        each unit and then simulate its noisy estimate. The returned rows
        contain only new observations; use append for augmentation.
        """
        count = int(count)
        if count < 0:
            raise DefinitionError("Negative pseudo sample size")
        out = {"unit_ids": [f"aux_{i}" for i in range(count)]}
        if self.name == "normal_known":
            y = rng.normal(theta[0], self.options.get("sigma", 1.0), size=count)
        elif self.name == "poisson_gamma":
            y = rng.poisson(theta[0], size=count)
        elif self.name == "beta_binomial":
            y = rng.binomial(self.options.get("trials", 20), theta[0], size=count)
        elif self.name == "nig":
            y = rng.normal(theta[0], np.sqrt(theta[1]), size=count)
        elif self.name == "eight_schools":
            s = rng.choice(design["s"], size=count, replace=True)
            latent = rng.normal(theta[0], theta[1], size=count)
            y = rng.normal(latent, s)
            out["s"] = s.tolist()
        else:
            x = rng.choice(design["x"], size=count, replace=True)
            p = expit(theta[0] + theta[1] * x)
            y = (rng.random(count) < p).astype(int) if paired_binary else rng.binomial(1, p)
            out["x"] = x.tolist()
            for key in ["x_center", "x_divisor"]:
                if key in design:
                    out[key] = design[key]
        out["y"] = y.tolist()
        return out

    def to_unconstrained(self, theta):
        """Map natural model parameters to the solver's unconstrained coordinates."""
        z = np.array(theta, dtype=float, copy=True)
        if self.name in {"poisson_gamma", "nig", "eight_schools"}:
            z[..., -1] = np.log(z[..., -1])
        elif self.name == "beta_binomial":
            z[..., 0] = np.log(z[..., 0]) - np.log1p(-z[..., 0])
        return z

    def from_unconstrained(self, z):
        """Convert solver points back to natural parameters before prediction."""
        theta = np.array(z, dtype=float, copy=True)
        if self.name in {"poisson_gamma", "nig", "eight_schools"}:
            theta[..., -1] = np.exp(theta[..., -1])
        elif self.name == "beta_binomial":
            theta[..., 0] = expit(theta[..., 0])
        return theta

    def loglik(self, theta, data):
        """Evaluate the data log likelihood for each natural parameter vector."""
        theta = np.atleast_2d(theta)
        y = np.asarray(data["y"])
        if self.name in {"normal_known", "nig"}:
            sd = self.options.get("sigma", 1.0) if self.name == "normal_known" else np.sqrt(theta[:, 1, None])
            return stats.norm.logpdf(y, theta[:, 0, None], sd).sum(axis=1)
        if self.name == "poisson_gamma":
            return stats.poisson.logpmf(y, theta[:, 0, None]).sum(axis=1)
        if self.name == "beta_binomial":
            return stats.binom.logpmf(y, self.options.get("trials", 20), theta[:, 0, None]).sum(axis=1)
        if self.name == "eight_schools":
            sd = np.sqrt(np.asarray(data["s"]) ** 2 + theta[:, 1, None] ** 2)
            return stats.norm.logpdf(y, theta[:, 0, None], sd).sum(axis=1)
        eta = theta[:, :1] + theta[:, 1, None] * np.asarray(data["x"])
        return (y * eta - np.logaddexp(0, eta)).sum(axis=1)

    def logprior(self, theta, prior):
        """Evaluate the prior log density or kernel on the natural scale."""
        theta = np.atleast_2d(theta)
        if isinstance(prior, BoxBaseline):
            raw = {k: v for k, v in prior.items() if k != "_support_box"}
            inside = np.ones(len(theta), dtype=bool)
            log_z = 0.0
            for name, (lo, hi) in prior["_support_box"].items():
                x = theta[:, self.variables.index(name)]
                inside &= (lo <= x) & (x <= hi)
                if name == "sigma2":
                    log_z += np.log(np.log(hi) - np.log(lo))
                elif name == "lambda" and raw["family"] == "jeffreys":
                    log_z += np.log(2 * (hi - lo) / (np.sqrt(hi) + np.sqrt(lo)))
                else:
                    log_z += np.log(hi - lo)
            lp = np.full(len(theta), -np.inf)
            if inside.any():
                lp[inside] = self.logprior(theta[inside], raw) - log_z
            return lp
        family = prior["family"]
        if self.dimension == 1:
            x = theta[:, 0]
            if family == "flat":
                return np.zeros(len(x))
            if family == "jeffreys":
                return (
                    -0.5 * np.log(x)
                    if self.name == "poisson_gamma"
                    else (
                        -0.5 * (np.log(x) + np.log1p(-x))
                        if self.name == "beta_binomial"
                        else np.zeros(len(x))
                    )
                )
            return scalar_prior(prior).logpdf(x)
        if self.name == "nig":
            mu, v = theta.T
            if family == "jeffreys":
                return -np.log(v)
            lp = stats.invgamma.logpdf(v, prior["kappa"], scale=prior["eta"])
            return (
                lp
                if family == "flat_mu_ig"
                else lp + stats.norm.logpdf(mu, prior["mu0"], np.sqrt(prior["tau0_sq"] * v))
            )
        if self.name == "eight_schools":
            mu, tau = theta.T
            lp = stats.norm.logpdf(mu, prior["mu_mean"], prior["mu_sd"])
            kind, scale = prior["tau_kind"], prior["tau_scale"]
            if kind == "lognormal":
                lt = stats.lognorm.logpdf(tau, prior["tau_log_sd"], scale=scale)
            elif kind == "bounded_uniform":
                lt = np.where((tau > 0) & (tau <= scale), -np.log(scale), -np.inf)
            else:
                lt = (
                    np.log(2)
                    + stats.t.logpdf(tau / scale, 1 if kind == "half_cauchy" else prior["tau_df"])
                    - np.log(scale)
                )
            return lp + lt
        return stats.t.logpdf(theta, df=prior.get("df", 7), loc=prior["loc"], scale=prior["scale"]).sum(
            axis=1
        )

    def logkernel(self, z, data, prior):
        """Return the posterior log kernel in unconstrained solver coordinates.

        Add log |d theta/d z| to the natural log likelihood and prior.
        This change of variables is for integration, not an EPSS target
        transformation.
        """
        z = np.atleast_2d(z)
        theta = self.from_unconstrained(z)
        jac = np.zeros(len(z))
        if self.name in {"poisson_gamma", "nig", "eight_schools"}:
            jac = z[:, -1]
        elif self.name == "beta_binomial":
            jac = -np.logaddexp(0, -z[:, 0]) - np.logaddexp(0, z[:, 0])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            value = self.loglik(theta, data) + self.logprior(theta, prior) + jac
        return np.where(np.isfinite(value), value, -np.inf)

    def optimized(self, data, prior, settings=None, seed=123):
        """Fit via the preset's bounded, conjugate, grid or logistic backend."""
        if isinstance(prior, BoxBaseline):
            from priorlens.inference.bounded import NIGBoxPosterior, ScalarBoxPosterior

            self.check_posterior_admissibility(data, prior)
            return (NIGBoxPosterior if self.name == "nig" else ScalarBoxPosterior)(self, data, prior)
        from priorlens.inference.quadrature import SchoolPosterior, logistic_posterior

        if self.dimension == 1 or self.name == "nig":
            return ConjugatePosterior(self, data, prior)
        if self.name == "eight_schools":
            return SchoolPosterior(self, data, prior, settings or {})
        return logistic_posterior(self, data, prior, settings or {}, seed)

    def default_targets(self):
        """Return one marginal target per model parameter, not one joint target."""
        from priorlens.core import Coordinate, TargetSpec

        return [TargetSpec(v, (Coordinate(v),)) for v in self.variables]


def scalar_prior(p):
    family = p["family"]
    if family == "normal":
        return stats.norm(p["mean"], p["sd"])
    if family == "gamma":
        return stats.gamma(p["shape"], scale=1 / p["rate"])
    if family == "beta":
        return stats.beta(p["a"], p["b"])
    raise DefinitionError(f"No proper scalar prior distribution for {family}")


class ConjugatePosterior(Posterior):
    """Conjugate posterior retaining the full parameter law for prediction."""

    def __init__(self, model, data, prior):
        model.check_posterior_admissibility(data, prior)
        super().__init__(model, data, prior, "analytic", {"converged": True, "engine": "analytic"})
        y = np.asarray(data["y"], dtype=float)
        n, total = len(y), float(y.sum())
        name, family = model.name, prior["family"]
        if name in {"normal_known", "poisson_gamma", "beta_binomial"}:
            self.rv = posterior_law(
                model,
                prior,
                n,
                total,
                observed_mean=float(np.mean(y)) if n and name == "normal_known" else 0.0,
            )
        else:
            if family not in {"nig", "flat_mu_ig", "jeffreys"}:
                raise DefinitionError("NIG conjugacy requires nig/flat_mu_ig/Jeffreys prior")
            if n == 0 and family != "nig":
                raise InadmissiblePosterior("Improper empty-data NIG baseline")
            ybar = total / n if n else 0.0
            sse = max(float(np.sum(y**2)) - total**2 / n, 0.0) if n else 0.0
            # Recompute the centered sum of squares only after catastrophic cancellation
            # rather than misclassifying a proper, nonconstant sample as improper.
            if n and sse == 0 and np.ptp(y) > 0:
                sse = float(np.sum((y - ybar) ** 2))
            if family == "nig":
                l0 = 1 / prior["tau0_sq"]
                lam = l0 + n
                mu = (l0 * prior["mu0"] + total) / lam
                a = prior["kappa"] + n / 2
                b = prior["eta"] + 0.5 * (sse + l0 * n / lam * (ybar - prior["mu0"]) ** 2)
            else:
                lam, mu = n, ybar
                a = (n - 1) / 2 + (prior["kappa"] if family == "flat_mu_ig" else 0)
                b = sse / 2 + (prior["eta"] if family == "flat_mu_ig" else 0)
            if min(a, b, lam) <= 0:
                raise NumericalFailure(
                    "NIG posterior parameters could not be represented as positive numbers"
                )
            self.params = {"mu": mu, "lambda": lam, "kappa": a, "eta": b}

    def sample(self, size, rng):
        """Draw natural parameters jointly. For NIG, draw variance before the mean."""
        if self.model.dimension == 1:
            return {self.model.variables[0]: self.rv.rvs(size=size, random_state=rng)}
        p = self.params
        v = 1 / rng.gamma(p["kappa"], scale=1 / p["eta"], size=size)
        mu = rng.normal(p["mu"], np.sqrt(v / p["lambda"]), size=size)
        return {"mu": mu, "sigma2": v}

    def target(self, target, size=1024, seed=123):
        """Represent a marginal or joint target from the same conjugate fit.

        The NIG marginals are Student t for the mean and inverse gamma
        for the variance. For a joint comparison preserve their dependence.
        """
        if target.dimension == 1:
            c = target.coordinates[0]
            if self.model.dimension == 1:
                rv = self.rv
            else:
                p = self.params
                rv = (
                    stats.invgamma(p["kappa"], scale=p["eta"])
                    if c.variable == "sigma2"
                    else stats.t(
                        2 * p["kappa"], loc=p["mu"], scale=np.sqrt(p["eta"] / (p["kappa"] * p["lambda"]))
                    )
                )
            raw = rv.ppf((np.arange(size) + 0.5) / size)
            mean = cov = None
            if c.transform == "identity":
                mean, cov = np.array([rv.mean() / c.scale]), np.array([[rv.var() / c.scale**2]])
            elif self.model.name == "nig" and c.variable == "sigma2" and c.transform == "log":
                mean = np.array([(np.log(p["eta"]) - digamma(p["kappa"]) - np.log(c.reference)) / c.scale])
                cov = np.array([[polygamma(1, p["kappa"]) / c.scale**2]])

            def lp(z):
                x = c.inverse(np.asarray(z).reshape(-1))
                return rv.logpdf(x) - c.log_jacobian(x)

            return Measure(
                c.forward(raw),
                np.ones(size),
                lp,
                lambda u: c.forward(rv.ppf(u)),
                lambda z: rv.cdf(c.inverse(z)),
                mean,
                cov,
                rv.dist.name if c.transform == "identity" else None,
                {"rv": rv, "coordinate": c},
            )
        if self.model.name != "nig" or {c.variable for c in target.coordinates} != {"mu", "sigma2"}:
            raise DefinitionError("Unsupported conjugate joint target")
        p = self.params

        def lp(z):
            z = np.atleast_2d(z)
            raw = {c.variable: c.inverse(z[:, i]) for i, c in enumerate(target.coordinates)}
            value = stats.invgamma.logpdf(raw["sigma2"], p["kappa"], scale=p["eta"]) + stats.norm.logpdf(
                raw["mu"], p["mu"], np.sqrt(raw["sigma2"] / p["lambda"])
            )
            return value - sum(c.log_jacobian(raw[c.variable]) for c in target.coordinates)

        draws = self.sample(size, np.random.default_rng(seed))
        return Measure(target.values(draws), np.ones(size), logpdf=lp, family="nig", parameters=p)

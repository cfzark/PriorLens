"""Numerical building blocks for the lupus logistic EPSS experiment.

The implementation is deliberately independent of the conjugate-model code.
It represents the observed data as grouped Bernoulli cells, but empirical
resampling always operates on expanded patient-level ``(x, y)`` pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, ndtr
from scipy.stats import chi2, norm, qmc, t
from priorlens.inference import lupus_batch


BASE_SEED = 20260312
RAW_X_LEVELS = np.asarray([0.0, 0.5, 1.0, 1.5, 2.0])
CONTROL_COUNTS = np.asarray([31, 2, 2, 0, 2], dtype=int)
CASE_COUNTS = np.asarray([5, 0, 2, 6, 5], dtype=int)
LUPUS_SUMMARY_ENGINE = "batched_q6_v1"


def lupus_standardized_levels():
    """Return the five standardized predictor levels in canonical order."""
    data = lupus_patient_data()
    return (RAW_X_LEVELS - data["x_mean"]) / (2.0 * data["x_sd"])


def grouped_binomial_counts(x_std, y, levels=None):
    """Compress patient rows to binomial totals/cases at the five levels.

    All lupus pseudo-data generators preserve the empirical predictor support,
    so these counts are sufficient for the logistic likelihood.  Rejecting an
    off-grid predictor is intentional: silently rounding it would change the
    likelihood.
    """
    x_std, y = _validate_xy(x_std, y)
    levels = (
        lupus_standardized_levels()
        if levels is None
        else np.asarray(levels, dtype=float).reshape(-1)
    )
    totals = np.zeros(len(levels), dtype=np.int64)
    cases = np.zeros(len(levels), dtype=np.int64)
    for value, outcome in zip(x_std, y):
        distances = np.abs(levels - value)
        index = int(np.argmin(distances))
        if distances[index] > 1e-12:
            raise ValueError(
                f"Predictor value {value!r} is not on the lupus five-level support."
            )
        totals[index] += 1
        cases[index] += int(outcome)
    return levels, totals, cases


def _validate_grouped_counts(levels, totals, cases):
    levels = np.asarray(levels, dtype=float).reshape(-1)
    totals = np.asarray(totals, dtype=np.int64).reshape(-1)
    cases = np.asarray(cases, dtype=np.int64).reshape(-1)
    if not (len(levels) == len(totals) == len(cases)):
        raise ValueError("levels, totals, and cases must have the same length.")
    if np.any(totals < 0) or np.any(cases < 0) or np.any(cases > totals):
        raise ValueError("Grouped binomial counts must satisfy 0 <= cases <= totals.")
    return levels, totals, cases


def lupus_patient_data():
    """Return the reconstructed 55-patient lupus data."""
    x = np.repeat(RAW_X_LEVELS, CONTROL_COUNTS + CASE_COUNTS)
    y_parts = []
    for n0, n1 in zip(CONTROL_COUNTS, CASE_COUNTS):
        y_parts.append(np.r_[np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
    y = np.concatenate(y_parts)
    x_mean = float(np.mean(x))
    x_sd = float(np.std(x, ddof=1))
    x_std = (x - x_mean) / (2.0 * x_sd)
    return {
        "x": x,
        "y": y,
        "x_std": x_std,
        "x_mean": x_mean,
        "x_sd": x_sd,
    }


LUPUS_MLE_BETA0 = -0.8839755753332119
LUPUS_MLE_BETA1 = 2.8569763872486007
LUPUS_MLE_SE_BETA0 = 0.36324046
LUPUS_MLE_SE_BETA1 = 0.74494720


@dataclass(frozen=True)
class IndependentTPrior:
    """Independent Student-t prior on standardized logistic coefficients."""

    loc: np.ndarray
    scale: np.ndarray
    df: float = 7.0
    label: str = "informative"

    def __post_init__(self):
        object.__setattr__(self, "loc", np.asarray(self.loc, dtype=float))
        object.__setattr__(self, "scale", np.asarray(self.scale, dtype=float))
        if self.loc.shape != (2,) or self.scale.shape != (2,):
            raise ValueError("loc and scale must be length-two vectors.")
        if np.any(self.scale <= 0) or self.df <= 0:
            raise ValueError("Student-t scales and degrees of freedom must be positive.")

    @property
    def has_finite_mean(self):
        return self.df > 1.0

    @property
    def has_finite_variance(self):
        return self.df > 2.0

    def logpdf(self, beta):
        beta = np.asarray(beta, dtype=float)
        return np.sum(
            t.logpdf(beta, df=self.df, loc=self.loc, scale=self.scale),
            axis=-1,
        )

    def gradient(self, beta):
        beta = np.asarray(beta, dtype=float)
        z = beta - self.loc
        return -(self.df + 1.0) * z / (
            self.df * np.square(self.scale) + np.square(z)
        )

    def negative_hessian_diag(self, beta):
        beta = np.asarray(beta, dtype=float)
        z2 = np.square(beta - self.loc)
        a = self.df * np.square(self.scale)
        return (self.df + 1.0) * (a - z2) / np.square(a + z2)

    def covariance(self):
        if not self.has_finite_variance:
            raise ValueError("This Student-t prior has no finite covariance.")
        return np.diag(np.square(self.scale) * self.df / (self.df - 2.0))

    def sample(self, size, rng):
        return self.loc + self.scale * rng.standard_t(self.df, size=(int(size), 2))


def make_prior(mu_beta0, mu_beta1, slope_scale, family="t7", label="informative"):
    family = str(family).lower()
    if family == "t7":
        df = 7.0
    elif family == "cauchy":
        df = 1.0
    else:
        raise ValueError("prior_family must be t7 or cauchy.")
    return IndependentTPrior(
        loc=np.asarray([mu_beta0, mu_beta1]),
        scale=np.asarray([10.0, slope_scale]),
        df=df,
        label=label,
    )


def make_baseline(scale=1000.0, family="t7"):
    return make_prior(0.0, 0.0, float(scale), family=family, label="baseline")


def _validate_xy(x_std, y):
    x_std = np.asarray(x_std, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if len(x_std) != len(y):
        raise ValueError("x_std and y must have the same length.")
    if np.any((y != 0.0) & (y != 1.0)):
        raise ValueError("y must be binary.")
    return x_std, y


def logistic_loglik(beta, x_std, y):
    x_std, y = _validate_xy(x_std, y)
    beta = np.asarray(beta, dtype=float)
    eta = beta[..., 0, None] + beta[..., 1, None] * x_std
    return np.sum(y * eta - np.logaddexp(0.0, eta), axis=-1)


def logistic_loglik_counts(beta, levels, totals, cases):
    """Logistic log likelihood evaluated from five grouped binomial cells."""
    levels, totals, cases = _validate_grouped_counts(levels, totals, cases)
    beta = np.asarray(beta, dtype=float)
    eta = beta[..., 0, None] + beta[..., 1, None] * levels
    return np.sum(cases * eta - totals * np.logaddexp(0.0, eta), axis=-1)


def logistic_gradient_hessian_counts(beta, levels, totals, cases):
    """Gradient/Hessian of the grouped logistic log likelihood."""
    levels, totals, cases = _validate_grouped_counts(levels, totals, cases)
    beta = np.asarray(beta, dtype=float).reshape(2)
    eta = beta[0] + beta[1] * levels
    probability = expit(eta)
    residual = cases - totals * probability
    weight = totals * probability * (1.0 - probability)
    gradient = np.asarray(
        [np.sum(residual), np.sum(residual * levels)], dtype=float
    )
    hessian = -np.asarray(
        [
            [np.sum(weight), np.sum(weight * levels)],
            [np.sum(weight * levels), np.sum(weight * np.square(levels))],
        ],
        dtype=float,
    )
    return gradient, hessian


def log_posterior_counts(beta, levels, totals, cases, prior):
    return logistic_loglik_counts(beta, levels, totals, cases) + prior.logpdf(beta)


def posterior_mode_covariance_counts(
    levels,
    totals,
    cases,
    prior,
    start=None,
    mode_engine="scipy",
):
    """Posterior mode/covariance using grouped sufficient statistics.

    The NumPy Newton solver falls back to the SciPy reference optimizer
    when it cannot resolve the mode.
    """
    levels, totals, cases = _validate_grouped_counts(levels, totals, cases)
    start = prior.loc.copy() if start is None else np.asarray(start, dtype=float)
    engine = str(mode_engine).lower()
    if engine not in {"scipy", "numpy", "auto"}:
        raise ValueError("mode_engine must be scipy, numpy, or auto.")
    if engine == "numpy":
        output = lupus_batch.batch_newton_modes(
            levels,
            totals.reshape(1, -1),
            cases.reshape(1, -1),
            prior.loc.reshape(1, 2),
            prior.scale.reshape(1, 2),
            np.asarray([prior.df], dtype=float),
            start.reshape(1, 2),
            60,
            1e-10,
        )
        mode = np.asarray(output["modes"][0], dtype=float)
        if bool(output["converged"][0]) and np.all(np.isfinite(mode)):
            _, ll_hess = logistic_gradient_hessian_counts(
                mode, levels, totals, cases
            )
            neg_hess = -ll_hess + np.diag(prior.negative_hessian_diag(mode))
            eigval, eigvec = np.linalg.eigh(0.5 * (neg_hess + neg_hess.T))
            eigval = np.maximum(eigval, 1e-7)
            covariance = (eigvec / eigval) @ eigvec.T
            return (
                mode,
                covariance,
                True,
                f"numpy_newton:{int(output['iterations'][0])}",
            )

    def objective(beta):
        return -float(log_posterior_counts(beta, levels, totals, cases, prior))

    def jac(beta):
        grad, _ = logistic_gradient_hessian_counts(
            beta, levels, totals, cases
        )
        return -(grad + prior.gradient(beta))

    fit = minimize(objective, start, jac=jac, method="BFGS")
    if not fit.success:
        fit = minimize(objective, start, method="Nelder-Mead")
    mode = np.asarray(fit.x, dtype=float)
    _, ll_hess = logistic_gradient_hessian_counts(mode, levels, totals, cases)
    neg_hess = -ll_hess + np.diag(prior.negative_hessian_diag(mode))
    eigval, eigvec = np.linalg.eigh(0.5 * (neg_hess + neg_hess.T))
    eigval = np.maximum(eigval, 1e-7)
    covariance = (eigvec / eigval) @ eigvec.T
    message = str(fit.message)
    if engine == "numpy":
        message = "numpy_newton_fallback:" + message
    return mode, covariance, bool(fit.success), message


def _normal_logpdf(points, mean, covariance):
    points = np.atleast_2d(points)
    delta = points - mean
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ValueError("Proposal covariance must be positive definite.")
    solved = np.linalg.solve(covariance, delta.T).T
    return -0.5 * (
        2.0 * np.log(2.0 * np.pi)
        + logdet
        + np.sum(delta * solved, axis=1)
    )


def _student_logpdf_2d(points, mean, covariance, df=5.0):
    points = np.atleast_2d(points)
    delta = points - mean
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ValueError("Proposal covariance must be positive definite.")
    q = np.sum(delta * np.linalg.solve(covariance, delta.T).T, axis=1)
    return (
        lgamma((df + 2.0) / 2.0)
        - lgamma(df / 2.0)
        - np.log(df * np.pi)
        - 0.5 * logdet
        - 0.5 * (df + 2.0) * np.log1p(q / df)
    )


def weighted_quantile(values, quantiles, weights):
    values = np.asarray(values, dtype=float).reshape(-1)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    quantiles = np.asarray(quantiles, dtype=float)
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    cumulative /= cumulative[-1]
    return np.interp(quantiles, cumulative, values)


def _smoothed_weighted_quantile(values, quantiles, weights):
    """Quantiles of a lightly Gaussian-smoothed weighted empirical CDF.

    Gauss-Hermite nodes are excellent for smooth moments but raw empirical
    quantiles jump when the node order changes.  Smoothing only the numerical
    convergence diagnostic avoids treating that quadrature artifact as a
    posterior-accuracy failure.
    """
    values = np.asarray(values, dtype=float).reshape(-1)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    mean = float(np.sum(values * weights))
    variance = float(np.sum(weights * np.square(values - mean)))
    # A moment-preserving Gaussian smooth makes the CDF diagnostic stable
    # across Hermite orders: shrink the node spread by sqrt(1-h^2), then add
    # N(0, h^2 Var) noise.  The resulting mixture retains the original mean
    # and variance instead of artificially widening the posterior.
    smooth_fraction = 0.4
    sd = np.sqrt(max(variance, 1e-14))
    smoothed_values = mean + np.sqrt(1.0 - smooth_fraction**2) * (values - mean)
    bandwidth = max(smooth_fraction * sd, 1e-8)
    lower = float(np.min(smoothed_values) - 8.0 * bandwidth)
    upper = float(np.max(smoothed_values) + 8.0 * bandwidth)
    answer = []
    for probability in np.asarray(quantiles, dtype=float):
        lo, hi = lower, upper
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            cdf = float(
                np.sum(weights * norm.cdf((mid - smoothed_values) / bandwidth))
            )
            if cdf < probability:
                lo = mid
            else:
                hi = mid
        answer.append(0.5 * (lo + hi))
    return np.asarray(answer)


def _summary_vector(points, weights):
    mean = np.sum(points * weights[:, None], axis=0)
    delta = points - mean
    covariance = (delta.T * weights) @ delta
    q = np.column_stack(
        [
            _smoothed_weighted_quantile(
                points[:, j], [0.025, 0.5, 0.975], weights
            )
            for j in range(2)
        ]
    ).reshape(-1)
    return np.r_[mean, covariance.reshape(-1), q]


def _smoothed_quantile_components(values, weights):
    """Exactly the reference diagnostic's moment-preserving Gaussian smooth."""
    values = np.asarray(values, dtype=float).reshape(-1)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    mean = float(np.sum(values * weights))
    variance = float(np.sum(weights * np.square(values - mean)))
    sd = np.sqrt(max(variance, 1e-14))
    smooth = mean + np.sqrt(1.0 - 0.4**2) * (values - mean)
    bandwidth = max(0.4 * sd, 1e-8)
    return (smooth, bandwidth, float(np.min(smooth) - 8.0 * bandwidth),
            float(np.max(smooth) + 8.0 * bandwidth))


def _summary_vector_q6(points, weights):
    """Six simultaneous bisections; unchanged float64 reductions and ordering."""
    mean = np.sum(points * weights[:, None], axis=0)
    delta = points - mean
    covariance = (delta.T * weights) @ delta
    prepared = [_smoothed_quantile_components(points[:, j], weights) for j in range(2)]
    smooth = np.repeat(np.stack([p[0] for p in prepared]), 3, axis=0)
    bandwidth = np.repeat([p[1] for p in prepared], 3)
    lower = np.repeat([p[2] for p in prepared], 3)
    upper = np.repeat([p[3] for p in prepared], 3)
    probabilities = np.tile([0.025, 0.5, 0.975], 2)
    work = np.empty_like(smooth, order="C")
    for _ in range(45):
        mid = 0.5 * (lower + upper)
        np.subtract(mid[:, None], smooth, out=work)
        np.divide(work, bandwidth[:, None], out=work)
        ndtr(work, out=work)
        np.multiply(work, weights[None, :], out=work)
        low = np.sum(work, axis=1) < probabilities
        lower = np.where(low, mid, lower)
        upper = np.where(low, upper, mid)
    q = (0.5 * (lower + upper)).reshape(2, 3).T.reshape(-1)
    return np.r_[mean, covariance.reshape(-1), q]


def _summary_vectors_batch(points, weights, block_size=32):
    """Bound quantile scratch space; keep each posterior's reductions intact.

    This is only the integration convergence diagnostic, not posterior draws
    or CP credible regions. Singleton batches retain the cheaper q6 path.
    """
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if points.ndim != 3 or points.shape[2] != 2 or weights.shape != points.shape[:2]:
        raise ValueError("Expected (B,N,2) points and (B,N) weights")
    if len(points) == 1:
        return _summary_vector_q6(points[0], weights[0])[None, :]
    output = np.empty((len(points), 12))
    probabilities = np.array([0.025, 0.5, 0.975])
    for start in range(0, len(points), block_size):
        stop = min(start + block_size, len(points))
        size, nodes = stop - start, points.shape[1]
        smooth = np.empty((size, 2, 1, nodes))
        bandwidth = np.empty((size, 2, 1))
        lower, upper = np.empty((size, 2, 3)), np.empty((size, 2, 3))
        for b, (p, w) in enumerate(zip(points[start:stop], weights[start:stop])):
            mean = np.sum(p * w[:, None], axis=0)
            delta = p - mean
            covariance = (delta.T * w) @ delta
            output[start + b, :6] = np.r_[mean, covariance.reshape(-1)]
            for j in range(2):
                s, h, lo, hi = _smoothed_quantile_components(p[:, j], w)
                smooth[b, j, 0] = s
                bandwidth[b, j, 0] = h
                lower[b, j], upper[b, j] = lo, hi
        work = np.empty((size, 2, 3, nodes))
        for _ in range(45):
            mid = 0.5 * (lower + upper)
            np.subtract(mid[..., None], smooth, out=work)
            np.divide(work, bandwidth[..., None], out=work)
            ndtr(work, out=work)
            np.multiply(work, weights[start:stop, None, None, :], out=work)
            low = np.sum(work, axis=-1) < probabilities
            lower = np.where(low, mid, lower)
            upper = np.where(low, upper, mid)
        output[start:stop, 6:] = (0.5 * (lower + upper)).transpose(0, 2, 1).reshape(size, 6)
    return output


@dataclass
class WeightedPosterior:
    points: np.ndarray
    weights: np.ndarray
    log_normalizer: float
    prior: IndependentTPrior
    x_std: np.ndarray
    y: np.ndarray
    accuracy: dict
    grouped_counts: tuple | None = None

    @property
    def mean(self):
        return np.sum(self.points * self.weights[:, None], axis=0)

    @property
    def covariance(self):
        delta = self.points - self.mean
        return (delta.T * self.weights) @ delta

    def beta_logpdf(self, beta):
        if self.grouped_counts is None:
            log_likelihood = logistic_loglik(beta, self.x_std, self.y)
        else:
            log_likelihood = logistic_loglik_counts(
                beta, *self.grouped_counts
            )
        return log_likelihood + self.prior.logpdf(beta) - self.log_normalizer

    def resample(self, size, rng):
        index = rng.choice(len(self.points), size=int(size), p=self.weights)
        return self.points[index]


def _gauss_hermite_posterior_counts(
    levels, totals, cases, prior, nodes, mode, covariance
):
    roots, raw_weights = hermgauss(int(nodes))
    z1, z2 = np.meshgrid(roots, roots, indexing="ij")
    w1, w2 = np.meshgrid(raw_weights, raw_weights, indexing="ij")
    z = np.column_stack([z1.ravel(), z2.ravel()]) * np.sqrt(2.0)
    chol = np.linalg.cholesky(covariance)
    points = mode + z @ chol.T
    log_quadrature = np.log((w1 * w2).ravel()) - np.log(np.pi)
    log_proposal = _normal_logpdf(points, mode, covariance)
    log_unnormalized = log_posterior_counts(
        points, levels, totals, cases, prior
    )
    log_terms = log_quadrature + log_unnormalized - log_proposal
    log_norm = float(logsumexp(log_terms))
    weights = np.exp(log_terms - log_norm)
    ess = float(1.0 / np.sum(np.square(weights)))
    return points, weights, log_norm, ess


def _sobol_mixture_posterior_counts(
    levels, totals, cases, prior, mode, covariance, seed, power=15
):
    n = 2 ** int(power)
    engine = qmc.Sobol(d=4, scramble=True, seed=int(seed))
    u = np.clip(engine.random_base2(int(power)), 1e-12, 1.0 - 1e-12)
    component = (u[:, 0] >= 0.75).astype(int)
    centers = np.vstack([mode, prior.loc])
    covariances = np.stack(
        [4.0 * covariance, np.diag(np.maximum(np.square(prior.scale), 1e-6))]
    )
    df = 5.0
    normal_draws = norm.ppf(u[:, 1:3])
    scale_draws = np.sqrt(chi2.ppf(u[:, 3], df=df) / df)
    z = normal_draws / scale_draws[:, None]
    points = np.empty((n, 2), dtype=float)
    for k in (0, 1):
        selected = component == k
        if not np.any(selected):
            continue
        points[selected] = (
            centers[k]
            + z[selected] @ np.linalg.cholesky(covariances[k]).T
        )
    log_q0 = _student_logpdf_2d(points, centers[0], covariances[0], df=df)
    log_q1 = _student_logpdf_2d(points, centers[1], covariances[1], df=df)
    log_proposal = logsumexp(
        np.column_stack([np.log(0.75) + log_q0, np.log(0.25) + log_q1]),
        axis=1,
    )
    log_terms = (
        log_posterior_counts(points, levels, totals, cases, prior)
        - log_proposal
    )
    log_norm = float(logsumexp(log_terms) - np.log(n))
    weights = np.exp(log_terms - logsumexp(log_terms))
    ess = float(1.0 / np.sum(np.square(weights)))
    return points, weights, log_norm, ess


def fit_logistic_posterior_counts(
    levels,
    totals,
    cases,
    prior,
    seed=BASE_SEED,
    gh_nodes=(21, 31, 41),
    tolerance=1e-3,
    sobol_power=15,
    start=None,
    mode_engine="scipy",
):
    """Fit the same posterior from five sufficient-statistic cells.

    This is an opt-in fast path.  It retains the adaptive GH sequence and the
    seeded Sobol fallback of :func:`fit_logistic_posterior`; only likelihood
    evaluation and (optionally) mode finding use grouped/compiled kernels.
    """
    levels, totals, cases = _validate_grouped_counts(levels, totals, cases)
    mode, covariance, mode_ok, mode_message = posterior_mode_covariance_counts(
        levels,
        totals,
        cases,
        prior,
        start=start,
        mode_engine=mode_engine,
    )
    previous = None
    previous_log_norm = None
    last = None
    relative_error = np.inf
    normalizer_error = np.inf
    grouped = (levels.copy(), totals.copy(), cases.copy())
    for nodes in gh_nodes:
        points, weights, log_norm, ess = _gauss_hermite_posterior_counts(
            levels, totals, cases, prior, nodes, mode, covariance
        )
        summary = _summary_vector(points, weights)
        if previous is not None:
            scale = np.maximum(1.0, np.abs(previous))
            summary_error = float(np.max(np.abs(summary - previous) / scale))
            normalizer_error = float(
                abs(log_norm - previous_log_norm)
                / max(1.0, abs(previous_log_norm))
            )
            relative_error = max(summary_error, normalizer_error)
            tail_adequate = ess >= 25.0 and float(np.max(weights)) <= 0.075
            if relative_error <= tolerance and tail_adequate:
                accuracy = {
                    "engine": "gauss_hermite_counts",
                    "fallback_used": False,
                    "nodes_per_axis": int(nodes),
                    "n_points": int(len(points)),
                    "converged": True,
                    "max_relative_change": relative_error,
                    "normalizer_relative_change": normalizer_error,
                    "importance_ess": ess,
                    "max_weight": float(np.max(weights)),
                    "mode_converged": mode_ok,
                    "mode_message": mode_message,
                }
                return WeightedPosterior(
                    points,
                    weights,
                    log_norm,
                    prior,
                    np.empty(0),
                    np.empty(0, dtype=int),
                    accuracy,
                    grouped_counts=grouped,
                )
        previous = summary
        previous_log_norm = log_norm
        last = points, weights, log_norm, ess, nodes

    points, weights, log_norm, ess = _sobol_mixture_posterior_counts(
        levels,
        totals,
        cases,
        prior,
        mode,
        covariance,
        seed=seed,
        power=sobol_power,
    )
    accuracy = {
        "engine": "sobol_mixture_importance_counts",
        "fallback_used": True,
        "nodes_per_axis": 0,
        "n_points": int(len(points)),
        "converged": bool(ess >= 500),
        "max_relative_change": relative_error,
        "normalizer_relative_change": normalizer_error,
        "importance_ess": ess,
        "max_weight": float(np.max(weights)),
        "mode_converged": mode_ok,
        "mode_message": mode_message,
        "last_gh_nodes": int(last[-1]),
    }
    return WeightedPosterior(
        points,
        weights,
        log_norm,
        prior,
        np.empty(0),
        np.empty(0, dtype=int),
        accuracy,
        grouped_counts=grouped,
    )


def fit_logistic_posteriors_counts_batch(
    levels,
    totals,
    cases,
    priors,
    seeds,
    gh_nodes=(21, 31, 41),
    tolerance=1e-3,
    sobol_power=15,
    sobol_max_power=None,
    starts=None,
    summary_engine=LUPUS_SUMMARY_ENGINE,
):
    """Fit a batch of grouped posteriors with NumPy.

    The adaptive GH decision remains posterior-specific. Batched q6 summaries
    use blocks of 32 (q6 alone for singletons); ``summary_engine="reference"``
    retains the original diagnostic for regression checks. Unresolved
    modes or quadrature rules fall back to the same SciPy/Sobol reference
    paths used by the scalar count engine.
    """
    if summary_engine not in ("reference", LUPUS_SUMMARY_ENGINE):
        raise ValueError("Unknown lupus summary engine: " + str(summary_engine))
    sobol_power = int(sobol_power)
    sobol_max_power = (
        sobol_power if sobol_max_power is None else int(sobol_max_power)
    )
    if sobol_max_power < sobol_power:
        raise ValueError("sobol_max_power must be at least sobol_power.")
    levels = np.asarray(levels, dtype=float).reshape(-1)
    totals = np.asarray(totals, dtype=np.int64)
    cases = np.asarray(cases, dtype=np.int64)
    if totals.ndim != 2 or cases.shape != totals.shape:
        raise ValueError("totals and cases must have matching (batch, levels) shapes.")
    if totals.shape[1] != len(levels):
        raise ValueError("Count columns must match the predictor levels.")
    batch = len(totals)
    if isinstance(priors, IndependentTPrior):
        priors = [priors] * batch
    else:
        priors = list(priors)
    if len(priors) != batch:
        raise ValueError("priors must contain one prior per grouped dataset.")
    seeds = np.asarray(seeds, dtype=np.int64).reshape(-1)
    if len(seeds) != batch:
        raise ValueError("seeds must contain one seed per grouped dataset.")
    locations = np.asarray([prior.loc for prior in priors], dtype=float)
    scales = np.asarray([prior.scale for prior in priors], dtype=float)
    dfs = np.asarray([prior.df for prior in priors], dtype=float)
    if starts is None:
        starts = locations.copy()
    else:
        starts = np.asarray(starts, dtype=float).reshape(batch, 2)
    mode_output = lupus_batch.batch_newton_modes(
        levels,
        totals,
        cases,
        locations,
        scales,
        dfs,
        starts,
        60,
        1e-10,
    )
    modes = np.asarray(mode_output["modes"], dtype=float)
    mode_ok = np.asarray(mode_output["converged"], dtype=bool)
    iterations = np.asarray(mode_output["iterations"], dtype=int)
    covariance = np.empty((batch, 2, 2), dtype=float)
    for index in range(batch):
        _, ll_hessian = logistic_gradient_hessian_counts(
            modes[index], levels, totals[index], cases[index]
        )
        negative_hessian = -ll_hessian + np.diag(
            priors[index].negative_hessian_diag(modes[index])
        )
        eigenvalue, eigenvector = np.linalg.eigh(
            0.5 * (negative_hessian + negative_hessian.T)
        )
        eigenvalue = np.maximum(eigenvalue, 1e-7)
        covariance[index] = (eigenvector / eigenvalue) @ eigenvector.T

    results = [None] * batch
    unresolved = np.flatnonzero(mode_ok & np.all(np.isfinite(modes), axis=1))
    failed_modes = np.flatnonzero(~(mode_ok & np.all(np.isfinite(modes), axis=1)))
    for index in failed_modes:
        results[index] = fit_logistic_posterior_counts(
            levels,
            totals[index],
            cases[index],
            priors[index],
            seed=int(seeds[index]),
            gh_nodes=gh_nodes,
            tolerance=tolerance,
            sobol_power=sobol_power,
            start=starts[index],
            mode_engine="scipy",
        )

    previous_summary = {}
    previous_log_normalizer = {}
    relative_error = {int(index): np.inf for index in unresolved}
    normalizer_error = {int(index): np.inf for index in unresolved}
    for nodes in gh_nodes:
        if not len(unresolved):
            break
        roots, raw_weights = hermgauss(int(nodes))
        z1, z2 = np.meshgrid(roots, roots, indexing="ij")
        w1, w2 = np.meshgrid(raw_weights, raw_weights, indexing="ij")
        z = np.column_stack([z1.ravel(), z2.ravel()]) * np.sqrt(2.0)
        log_quadrature = np.log((w1 * w2).ravel()) - np.log(np.pi)
        active_covariance = covariance[unresolved]
        cholesky = np.linalg.cholesky(active_covariance)
        points = modes[unresolved, None, :] + np.einsum(
            "nj,bkj->bnk", z, cholesky
        )
        log_unnormalized = lupus_batch.batch_count_logposterior(
            points,
            levels,
            totals[unresolved],
            cases[unresolved],
            locations[unresolved],
            scales[unresolved],
            dfs[unresolved],
        )
        _, log_determinant = np.linalg.slogdet(active_covariance)
        log_proposal = (
            -np.log(2.0 * np.pi)
            - 0.5 * log_determinant[:, None]
            - 0.5 * np.sum(np.square(z), axis=1)[None, :]
        )
        log_terms = (
            log_quadrature[None, :] + log_unnormalized - log_proposal
        )
        log_normalizer = logsumexp(log_terms, axis=1)
        weights = np.exp(log_terms - log_normalizer[:, None])
        summaries = (
            _summary_vectors_batch(points, weights)
            if summary_engine == LUPUS_SUMMARY_ENGINE
            else np.asarray([_summary_vector(p, w) for p, w in zip(points, weights)])
        )
        still_unresolved = []
        for local_index, global_index_raw in enumerate(unresolved):
            global_index = int(global_index_raw)
            summary = summaries[local_index]
            converged = False
            if global_index in previous_summary:
                scale = np.maximum(1.0, np.abs(previous_summary[global_index]))
                summary_error = float(
                    np.max(
                        np.abs(summary - previous_summary[global_index]) / scale
                    )
                )
                norm_error = float(
                    abs(
                        log_normalizer[local_index]
                        - previous_log_normalizer[global_index]
                    )
                    / max(1.0, abs(previous_log_normalizer[global_index]))
                )
                relative_error[global_index] = max(summary_error, norm_error)
                normalizer_error[global_index] = norm_error
                effective_size = float(
                    1.0 / np.sum(np.square(weights[local_index]))
                )
                tail_adequate = (
                    effective_size >= 25.0
                    and float(np.max(weights[local_index])) <= 0.075
                )
                converged = (
                    relative_error[global_index] <= tolerance and tail_adequate
                )
                if converged:
                    accuracy = {
                        "engine": "gauss_hermite_counts_numpy_batch",
                        "fallback_used": False,
                        "nodes_per_axis": int(nodes),
                        "n_points": int(points.shape[1]),
                        "converged": True,
                        "max_relative_change": relative_error[global_index],
                        "normalizer_relative_change": norm_error,
                        "importance_ess": effective_size,
                        "max_weight": float(np.max(weights[local_index])),
                        "mode_converged": True,
                        "mode_message": (
                            f"numpy_batch_newton:{int(iterations[global_index])}"
                        ),
                    }
                    grouped = (
                        levels.copy(),
                        totals[global_index].copy(),
                        cases[global_index].copy(),
                    )
                    results[global_index] = WeightedPosterior(
                        points[local_index].copy(),
                        weights[local_index].copy(),
                        float(log_normalizer[local_index]),
                        priors[global_index],
                        np.empty(0),
                        np.empty(0, dtype=int),
                        accuracy,
                        grouped_counts=grouped,
                    )
            if not converged:
                previous_summary[global_index] = summary
                previous_log_normalizer[global_index] = float(
                    log_normalizer[local_index]
                )
                still_unresolved.append(global_index)
        unresolved = np.asarray(still_unresolved, dtype=int)

    for index_raw in unresolved:
        index = int(index_raw)
        power_used = sobol_power
        points, weights, log_normalizer, effective_size = (
            _sobol_mixture_posterior_counts(
                levels,
                totals[index],
                cases[index],
                priors[index],
                modes[index],
                covariance[index],
                seed=int(seeds[index]),
                power=sobol_power,
            )
        )
        # Refine only the exceptional posterior that misses the ESS gate.
        # Applying the largest Sobol rule to every fallback would needlessly
        # multiply an exhaustive Clarke search by 2**(max_power-power).
        if effective_size < 500 and sobol_max_power > sobol_power:
            power_used = sobol_max_power
            points, weights, log_normalizer, effective_size = (
                _sobol_mixture_posterior_counts(
                    levels,
                    totals[index],
                    cases[index],
                    priors[index],
                    modes[index],
                    covariance[index],
                    seed=int(seeds[index]),
                    power=power_used,
                )
            )
        accuracy = {
            "engine": "sobol_mixture_importance_counts_numpy_batch",
            "fallback_used": True,
            "nodes_per_axis": 0,
            "n_points": int(len(points)),
            "converged": bool(effective_size >= 500),
            "max_relative_change": relative_error[index],
            "normalizer_relative_change": normalizer_error[index],
            "importance_ess": effective_size,
            "max_weight": float(np.max(weights)),
            "mode_converged": True,
            "mode_message": f"numpy_batch_newton:{int(iterations[index])}",
            "last_gh_nodes": int(tuple(gh_nodes)[-1]),
            "sobol_power_used": int(power_used),
        }
        grouped = (levels.copy(), totals[index].copy(), cases[index].copy())
        results[index] = WeightedPosterior(
            points,
            weights,
            log_normalizer,
            priors[index],
            np.empty(0),
            np.empty(0, dtype=int),
            accuracy,
            grouped_counts=grouped,
        )
    if any(result is None for result in results):
        raise RuntimeError("Internal error: an adaptive batch posterior is missing.")
    return results


def standardized_x(raw_x):
    data = lupus_patient_data()
    return (np.asarray(raw_x, dtype=float) - data["x_mean"]) / (2.0 * data["x_sd"])


def target_values(beta, target):
    """Transform standardized coefficients to a named EPSS target."""
    beta = np.atleast_2d(np.asarray(beta, dtype=float))
    target = str(target)
    if target == "beta_joint":
        return beta
    if target == "beta0":
        return beta[:, 0]
    if target == "beta1":
        return beta[:, 1]
    p_low = expit(beta[:, 0] + beta[:, 1] * standardized_x(0.0))
    p_high = expit(beta[:, 0] + beta[:, 1] * standardized_x(2.0))
    if target == "prediction_joint":
        return np.column_stack([p_low, p_high])
    if target == "risk_difference":
        return p_high - p_low
    if target.startswith("p_x_"):
        raw = float(target.removeprefix("p_x_").replace("p", ".").replace("m", "-"))
        return expit(beta[:, 0] + beta[:, 1] * standardized_x(raw))
    raise ValueError(f"Unknown target: {target}")


def target_dimension(target):
    return 2 if target in {"beta_joint", "prediction_joint"} else 1


class PosteriorTargetCache:
    """Cache target transforms and quantiles for Jones matching."""

    def __init__(self, posterior):
        self.posterior = posterior
        self._values = {}
        self._quantiles = {}

    def values(self, target):
        if target not in self._values:
            self._values[target] = target_values(self.posterior.points, target)
        return self._values[target]

    def quantiles(self, target, probabilities):
        probabilities = tuple(float(value) for value in probabilities)
        key = (target, probabilities)
        if key not in self._quantiles:
            self._quantiles[key] = weighted_quantile(
                self.values(target),
                probabilities,
                self.posterior.weights,
            )
        return self._quantiles[key]


def wasserstein_distance_cached(
    post_a,
    post_b,
    target,
    order=2,
    projections=32,
    seed=BASE_SEED,
    standardizer=None,
    cache_a=None,
    cache_b=None,
):
    """Wasserstein objective reusing posterior target transforms/quantiles."""
    cache_a = PosteriorTargetCache(post_a) if cache_a is None else cache_a
    cache_b = PosteriorTargetCache(post_b) if cache_b is None else cache_b
    a = cache_a.values(target)
    b = cache_b.values(target)
    if standardizer is not None:
        a = (a - standardizer[0]) / standardizer[1]
        b = (b - standardizer[0]) / standardizer[1]
    quantiles = (np.arange(256) + 0.5) / 256.0
    if np.ndim(a) == 1:
        if standardizer is None:
            aq = cache_a.quantiles(target, quantiles)
            bq = cache_b.quantiles(target, quantiles)
        else:
            aq = weighted_quantile(a, quantiles, post_a.weights)
            bq = weighted_quantile(b, quantiles, post_b.weights)
        return float(np.mean(np.abs(aq - bq) ** order) ** (1.0 / order))
    rng = np.random.default_rng(int(seed))
    directions = rng.normal(size=(int(projections), a.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    distances = []
    for direction in directions:
        aq = weighted_quantile(a @ direction, quantiles, post_a.weights)
        bq = weighted_quantile(b @ direction, quantiles, post_b.weights)
        distances.append(np.mean(np.abs(aq - bq) ** order))
    return float(np.mean(distances) ** (1.0 / order))


def append_data(x, y, x_new, y_new):
    return np.r_[x, x_new], np.r_[y, y_new]

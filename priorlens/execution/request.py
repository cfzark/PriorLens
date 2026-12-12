"""Keyword-only analysis settings shared by Python, YAML, CLI and worker processes."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, kw_only=True)
class SamplingOptions:
    """Posterior fitting and custom model inputs."""

    stan: Any = None
    adapter: Any = None
    row_fields: Any = None
    stan_response: Any = "y_rep"
    stan_response_placeholder: int = 0
    stan_finite_moments: int = 0
    stan_prior_mean_field: Any = None
    stan_backend: Any = None
    nuts_options: Any = None
    sobol_power: Any = None
    posterior_draws: int = 4096
    truncation: Any = None


@dataclass(frozen=True, kw_only=True)
class MatchingOptions:
    """Loss and method-specific settings."""

    risk_aggregation: str | None = None
    moment_style: str = "reimherr"
    reference: Any = None
    sampling: Any = None
    loss: Any = None
    varying_side: Any = None
    theta_star: Any = None
    epsilon_prior: Any = None
    epsilon_field: Any = None
    curvature_step: Any = None
    epsilon_c: Any = None
    clarke_variant: Any = None
    clarke_alpha: Any = None
    lin_aggregation: Any = None
    lin_estimator: Any = None
    cp_region: Any = None
    knn_k: Any = None
    clarke_estimator: Any = None
    clarke_max_fits: int = 5000
    projections: Any = None


@dataclass(frozen=True, kw_only=True)
class PathOptions:
    """Candidate design, random streams and admissibility."""

    reps: int | list[int] | tuple[int, ...] = 100
    seed: int = 20260312
    seed_scheme: Any = "sha256_64_v2"
    candidates: Any = None
    method_seeds: Any = None
    invalid_path_policy: Any = None
    max_path_redraws: int = 1000
    bootstrap_orders: Any = None
    lupus_count_cache: bool = False
    school_batch: bool = False


@dataclass(frozen=True, kw_only=True)
class AnalysisRequest(SamplingOptions, MatchingOptions, PathOptions):
    """One complete public request, independent of its input format."""

    data: Any
    model: Any = None
    method: Any = "coverage"
    location: Any = None
    step: Any = None
    target: Any = None
    targets: Any = None
    interest: Any = None
    baseline: Any = None
    field: Any = None
    model_options: Any = None
    output: Any = None
    details: Any = "summary"
    workers: int = 1
    location_grid: Any = None
    baseline_truncation: Any = "auto"

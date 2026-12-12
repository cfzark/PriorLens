"""Method names and model defaults for the compact EPSS interface."""

from copy import deepcopy
from decimal import Decimal
from math import isfinite

import numpy as np

from priorlens.core import Coordinate, TargetSpec

METHODS = {
    "lin": "KL-based posterior matching",
    "clarke": "KL-based prior matching",
    "curvature": "Pre-data curvature matching",
    "moment": "Moment-based matching",
    "wasserstein": "Wasserstein-based matching",
    "coverage": "Coverage-based matching",
}
SCALAR = {"normal_known", "beta_binomial", "poisson_gamma"}
_schools = dict(family="schools", mu_mean=0, mu_sd=25, tau_kind="half_t", tau_df=4)
_logit = dict(family="student_t", df=7)
# target, varying field, informative prior, baseline prior
MODELS = {
    "normal_known": ("mu", "mean", dict(family="normal", mean=0, sd=0.2**0.5), dict(family="flat")),
    "beta_binomial": ("p", "beta_mean", dict(family="beta", a=3, b=3), dict(family="flat")),
    "poisson_gamma": ("lambda", "gamma_mean", dict(family="gamma", shape=4, rate=2), dict(family="flat")),
    "nig": (
        "mu",
        "mu0",
        dict(family="nig", mu0=1.9, tau0_sq=1, kappa=0.5, eta=0.005),
        dict(family="jeffreys"),
    ),
    "eight_schools": ("log_tau", "tau_scale", dict(_schools, tau_scale=6), dict(_schools, tau_scale=25)),
    "gaussian_scale": (
        "log_sigma",
        "epsilon",
        dict(family="ig_epsilon", epsilon=1.0, mu_mean=0.0, mu_sd=25.0),
        dict(family="half_t", df=4.0, scale=1000.0, mu_mean=0.0, mu_sd=25.0),
    ),
    "lupus_logistic": (
        "beta1",
        "loc.1",
        dict(_logit, loc=[0, 3], scale=[10, 2.5]),
        dict(_logit, loc=[0, 0], scale=[10, 1000]),
    ),
}


def compact_target(raw, model):
    """Resolve a public coordinate name or explicit target, including log(tau/10) and log(sigma/10)."""
    if isinstance(raw, dict):
        return TargetSpec.parse(raw)
    names = [raw] if isinstance(raw, str) else list(raw)
    log_aliases = {("eight_schools", "log_tau"), ("gaussian_scale", "log_sigma")}
    coords = tuple(
        Coordinate(name[4:], "log", reference=10) if (model, name) in log_aliases else Coordinate(name)
        for name in names
    )
    return TargetSpec("+".join(names), coords)


def candidate_grid(method, values, n, model, *, varying_side="baseline"):
    """Resolve the initial sample-size search before posterior checks.

    Two-arm methods take nonnegative magnitudes. Moment and Lin use
    signed offsets, Clarke uses positive sizes and curvature includes
    zero. An explicit grid must be strictly increasing and contain zero
    except for Clarke. Statistical admissibility is checked separately.
    """
    if values is None:
        values = {
            "coverage": range(min(20, n) + 1),
            "wasserstein": range(21),
            "moment": range(-n, 21) if varying_side == "baseline" else range(-20, n + 1),
            "curvature": range(401),
            "clarke": range(2 if model == "normal_known" else 1, 9),
            "lin": range(-20, n + 1),
        }[method]
    values = list(values)
    if not values or any(type(m) is not int for m in values) or values != sorted(set(values)):
        raise ValueError("candidates must be increasing distinct integers")
    if (
        (method not in {"moment", "lin"} and values[0] < 0)
        or (method == "coverage" and values[-1] > n)
        or (method == "lin" and values[-1] > n)
    ):
        raise ValueError("Invalid candidates for this method and sample size")
    if method == "clarke" and values[0] < 1:
        raise ValueError("Clarke searches positive pseudo-sample sizes")
    if method != "clarke" and 0 not in values:
        raise ValueError("Include 0 (the no-change candidate)")
    return np.asarray(values)


def locations(value, step=None):
    """Expand one prior setting or an inclusive range, keeping the upper endpoint."""
    vals = value if isinstance(value, (list, tuple)) else [value]
    if len(vals) not in (1, 2) or any(isinstance(v, bool) or not isfinite(float(v)) for v in vals):
        raise ValueError("location must be a finite number or [lower, upper]")
    lo, hi = Decimal(str(vals[0])), Decimal(str(vals[-1]))
    if step is not None and (not isfinite(float(step)) or float(step) <= 0):
        raise ValueError("step must be finite and positive")
    if hi < lo:
        raise ValueError("location range must be increasing")
    if hi == lo:
        return [float(lo)]
    width = Decimal(str(step)) if step is not None else (hi - lo) / 100
    count = int((hi - lo) // width)
    if count > 100000:
        raise ValueError("Grid too large; increase step")
    grid = [lo + i * width for i in range(count + 1)]
    if grid[-1] != hi:
        grid.append(hi)
    return [float(v) for v in grid]


def prior_at(template, field, value=None):
    """Read a prior field or return a modified copy at a new setting.

    Use zero-based indexing for vector entries such as loc.1. Changing
    beta_mean holds concentration fixed; gamma_mean holds rate fixed.
    """
    p = deepcopy(template)
    if field == "beta_mean":
        total = p["a"] + p["b"]
        if value is None:
            return p["a"] / total
        p.update(a=total * value, b=total * (1 - value))
    elif field == "gamma_mean":
        if value is None:
            return p["shape"] / p["rate"]
        p["shape"] = value * p["rate"]
    else:
        key, *index = field.split(".")
        if (
            key not in p
            or len(index) > 1
            or index
            and (not index[0].isdigit() or int(index[0]) >= len(p[key]))
        ):
            raise ValueError(f"Grid field {field!r} must identify an existing prior parameter")
        obj, k = (p[key], int(index[0])) if index else (p, key)
        if value is None:
            return obj[k]
        obj[k] = value
    return p

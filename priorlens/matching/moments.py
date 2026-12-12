"""Loss-specific moment existence and deterministic marginal risk summaries.

Checks are independent of inference: an IS/MCMC cloud cannot certify its own
tail moments. No checks are imposed on CP merely because Measure has moments.
"""

import numpy as np

from priorlens.core import DefinitionError, NumericalFailure, TargetSpec, UncertifiedMoment


def check_target_moments(model, data, prior, target, order, *, sample_size=None):
    """Certify finite absolute coordinate moments (order 1 or 2).

    sample_size is for built-in static planning only; actual candidate propriety
    is checked separately at fit time. External adapters must provide a hook.
    """
    if order not in (1, 2):
        raise DefinitionError("Moment order must be 1 or 2")
    hook = getattr(model, "check_target_moments", None)
    if hook is None:
        raise UncertifiedMoment(
            "External adapter must implement check_target_moments(data, prior, target, order)"
        )
    audit = (
        hook(data, prior, target, order)
        if sample_size is None
        else hook(data, prior, target, order, sample_size=sample_size)
    )
    if not isinstance(audit, dict) or audit.get("certified") is not True:
        raise UncertifiedMoment("Model did not certify the requested target moments")
    return audit


def marginal_summary(post, target, order, draws=1024, seed=123):
    """Return means and diagonal variances, NEVER a purported full covariance.

    Analytic conjugate marginals and collapsed-grid Schools eliminate posterior
    resampling noise. Weighted IS/MCMC measures retain their inference error.
    For order=1, unused variances are zero and are explicitly labelled as such.
    """
    if hasattr(post.model, "validate_target"):
        post.model.validate_target(target, post.data)
    audit = check_target_moments(post.model, post.data, post.prior, target, order)
    means, variances, engines = [], [], []
    for c in target.coordinates:
        summarize = getattr(post.model, "exact_marginal_moments", None)
        exact = summarize(post, c, target.focal_unit_id, order) if summarize else None
        if exact is not None:
            mean, variance, engine = exact
        else:
            scalar = TargetSpec("risk_moment_" + c.variable, (c,), target.focal_unit_id)
            measure = post.target(scalar, draws, seed)
            mean = float(measure.mean[0])
            variance = float(measure.covariance[0, 0]) if order == 2 else 0.0
            engine = (
                "collapsed_grid_marginals"
                if post.engine == "collapsed_grid"
                else "weighted_marginals" if hasattr(post, "weights") else "sampled_marginals"
            )
        if not np.isfinite(mean) or not np.isfinite(variance) or variance < -1e-10:
            raise NumericalFailure("Certified finite risk moments were not numerically resolved")
        means.append(mean)
        variances.append(max(0.0, variance))
        engines.append(engine)
    return (
        np.asarray(means),
        np.asarray(variances),
        {**audit, "engines": engines, "variance_used": order == 2},
    )

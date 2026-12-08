"""Target measures and central-region coverage used in paper replay."""
import numpy as np
from priorlens.core import Measure, DefinitionError
from priorlens.matching.regions import CentralRegion, central_region


def central_cached_mass(measure, alpha=.05):
    """Exact reference bisection, caching repeated rectangle memberships.

    Bounds/iterations/sums match regions.central_region. Binary searches detect
    when changed floating bounds include exactly the same support points.
    Especially useful for large Sobol fallbacks; no tolerance-based new ties.
    """
    if measure.values.shape[1] == 1:
        return central_region(measure, alpha)
    positive = measure.weights > 0
    v, w = measure.values[positive], measure.weights[positive]
    orders = [np.argsort(v[:, j]) for j in range(2)]
    sv = [v[ix, j] for j, ix in enumerate(orders)]
    cdf = [np.cumsum(w[ix])/w.sum() for ix in orders]
    cache = {}
    def evaluate(t):
        limits = np.asarray([np.interp([t, 1-t], f, x) for f, x in zip(cdf, sv)])
        lo, hi = limits[:, 0], limits[:, 1]
        key = tuple((int(np.searchsorted(sv[j], lo[j], side="left")),
                     int(np.searchsorted(sv[j], hi[j], side="right"))) for j in range(2))
        if key not in cache:
            cache[key] = float(w @ np.all((v >= lo) & (v <= hi), axis=1))
        return CentralRegion(lo, hi, t, 1-alpha, cache[key])
    low, high = 0., .5
    best = evaluate(low)
    for _ in range(52):
        mid = (low+high)/2
        candidate = evaluate(mid)
        if candidate.own_mass >= 1-alpha:
            low, best = mid, candidate
        else:
            high = mid
    return best


def prepare_measures(measures, alpha=.05, accelerated=True):
    region = central_cached_mass if accelerated else central_region
    return [(m, region(m, alpha)) for m in measures]


def reciprocal(p, q):
    if len(p) != len(q):
        raise DefinitionError("Target mismatch")
    return np.asarray([[qr.mass(pm), pr.mass(qm)] for (pm, pr), (qm, qr) in zip(p, q)])


def target_measures(post, targets, draws, draw_seed):
    """Same joint natural draws for all targets; analytic scalar marginals kept."""
    if hasattr(post, "points") and not hasattr(post, "model"):
        raw = dict(beta0=post.points[:, 0], beta1=post.points[:, 1])
        return [Measure(t.values(raw), post.weights) for t in targets]
    joint_draws = post.sample(draws, np.random.default_rng(draw_seed)) if any(t.dimension == 2 for t in targets) else None
    # Conjugate scalar coverage uses exact CDF/PPF; thousands of unused inverse
    # CDF support points would only waste CPU. The one support point is NEVER
    # used for its region or reciprocal mass (both have analytic CDFs).
    scalar_draws = 1 if post.engine == "analytic" else draws
    return [Measure(t.values(joint_draws), np.ones(draws)) if t.dimension == 2
            else post.target(t, scalar_draws, draw_seed) for t in targets]

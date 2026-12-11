"""Convenience wrapper for cached central-region mass."""
from priorlens.matching.regions import central_region


def central_cached_mass(measure, alpha=.05):
    """Exact reference bisection, caching repeated rectangle memberships.

    Bounds/iterations/sums match regions.central_region. Binary searches detect
    when changed floating bounds include exactly the same support points.
    Especially useful for large Sobol fallbacks; no tolerance-based new ties.
    """
    return central_region(measure, alpha, cache_mass=True)

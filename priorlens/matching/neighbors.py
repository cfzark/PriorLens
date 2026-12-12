"""Continuous-target nearest-neighbour scores in the declared Euclidean coordinates."""

import numpy as np
from scipy.spatial import cKDTree

from priorlens.core import DefinitionError, NumericalFailure


def neighbor_radii(tree, points, *orders):
    """Euclidean distances at the requested one-based neighbour ranks, one column per rank."""
    return tree.query(points, k=list(orders))[0]


def cloud(values):
    """Require full-dimensional continuous support; never jitter duplicates."""
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
        raise DefinitionError("kNN needs a finite matrix of continuous target points")
    if len(np.unique(x, axis=0)) != len(x) or np.linalg.matrix_rank(x - x.mean(axis=0)) < x.shape[1]:
        raise NumericalFailure("kNN requires distinct points on full-dimensional continuous support")
    return x


def thin(values, weights, budget, rng):
    """Thin IS nodes once with inclusion probabilities w/max(w); no replacement or jitter."""
    w = np.asarray(weights, float)
    ix = np.flatnonzero(rng.random(len(w)) < w / w.max())
    return cloud(np.asarray(values)[rng.permutation(ix)[:budget]])


def target_cloud(post, target, budget, rng):
    """Use actual continuous draws, or thin an IS cloud before projecting it."""
    from priorlens.inference.quadrature import WeightedPosterior

    if isinstance(post, WeightedPosterior):
        draws = dict(zip(post.model.variables, post.points.T))
        return thin(target.values(draws), post.weights, budget, rng)
    return cloud(target.values(post.sample(budget, rng)))


class KNNReference:
    """Cache within-P leave-one-out radii for Wang–Kulkarni–Verdú KL(P||Q)."""

    def __init__(self, points, k):
        self.x = cloud(points)
        if type(k) is not int or not 1 <= k < len(self.x):
            raise DefinitionError("kNN requires 1 <= k < available baseline cloud size")
        self.k = k
        self.log_rho = np.log(neighbor_radii(cKDTree(self.x), self.x, k + 1)[:, 0])

    def divergence(self, points):
        """Estimate KL(P || Q) using the stored P cloud and new Q points.

        Compare within-P and cross-cloud neighbour distances at P points.
        Use separately generated clouds in the same coordinates. Sampling
        noise can give a negative estimate; clipping it would create ties.
        """
        y = cloud(points)
        if y.shape[1] != self.x.shape[1] or len(y) < self.k:
            raise DefinitionError("kNN requires matching dimensions and at least k target points")
        tree = cKDTree(y)
        nearest, nu = neighbor_radii(tree, self.x, 1, self.k).T
        if np.any(nearest == 0):
            raise NumericalFailure("kNN KL requires separately generated clouds without shared atoms")
        value = self.x.shape[1] * np.mean(np.log(nu) - self.log_rho) + np.log(len(y) / (len(self.x) - 1))
        if not np.isfinite(value):
            raise NumericalFailure("Nonfinite kNN KL estimate")
        return float(value)  # Do not clip: clipping manufactures ties near zero.


class KNNRegion:
    """Fit a density ranking, calibrate its cutoff, and reserve points for cross-coverage."""

    def __init__(self, points, k, mass=0.95):
        x = cloud(points)  # caller supplies randomly ordered points
        train, calibration, self.evaluation = np.array_split(x, 3)
        if (
            type(k) is not int
            or k < 1
            or min(map(len, (train, calibration, self.evaluation))) < max(k + 1, 20)
        ):
            raise DefinitionError("kNN HDR needs at least max(k+1, 20) points in each of three splits")
        self.tree, self.k = cKDTree(train), k
        self.radius = np.sort(self.radii(calibration))[int(np.ceil(mass * len(calibration))) - 1]

    def radii(self, points):
        """Return distance to the kth training neighbour for each query point."""
        return neighbor_radii(self.tree, points, self.k)[:, 0]

    def coverage(self, points):
        """Estimate region mass by the fraction of query radii below or at the cutoff."""
        return float(np.mean(self.radii(points) <= self.radius))


def reciprocal(p, q):
    """Evaluate each fitted region on the other cloud's held-out points.

    Return P(C(Q)), Q(C(P)). Neither evaluation split is used to train
    the neighbour tree or calibrate the corresponding probability cutoff.
    """
    return q.coverage(p.evaluation), p.coverage(q.evaluation)

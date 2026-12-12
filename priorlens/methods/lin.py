"""Lin KL matching on nested prefixes of fresh baseline predictions.

Use models.scalar_conjugacy for analytic updates or matching.neighbors
for sample-based KL. reduce_bank compares both aggregation orders on
the same candidate losses using matching.selection.signed_minimum.
"""

import numpy as np
from scipy.special import betaln, digamma, gammaln

from priorlens.core import DefinitionError, NumericalFailure
from priorlens.matching.selection import signed_minimum
from priorlens.models.scalar_conjugacy import posterior_parameters

ORDERS = ("select_then_average", "average_then_select")
MODELS = ("normal_known", "poisson_gamma", "beta_binomial")


def signed_grid(n, values, *, legacy=False):
    """Validate increasing offsets m for fresh sample sizes N-m.

    The current grid can include m=N (the target prior alone). The
    legacy range requires strict bounds at both -N and N.
    """
    m = np.asarray(values)
    if (
        m.ndim != 1
        or not m.size
        or m.dtype.kind not in "iu"
        or np.any(m[1:] <= m[:-1])
        or m[-1] > n
        or (legacy and (m[0] <= -n or m[-1] >= n))
    ):
        raise DefinitionError("Invalid Lin KL candidate grid for the requested predictive sizes")
    return m


def validate_target(model, target):
    """Require one natural or linearly scaled conjugate coordinate for analytic KL."""
    if (
        model.name not in MODELS
        or target.dimension != 1
        or target.focal_unit_id
        or target.coordinates[0].variable != model.variables[0]
        or target.coordinates[0].transform != "identity"
    ):
        raise DefinitionError("Lin KL supports the natural scalar (or affine-scaled) conjugate parameter")


def posterior(model, prior, n, total):
    """Normal mean/variance, Gamma shape/rate, or the two Beta shapes."""
    return posterior_parameters(model, prior, n, total, failures_first=True)


def predictive_totals(model, data, baseline, reps, seed, *, size=None):
    """Draw nested sufficient statistics from the baseline predictive law.

    Each row shares one baseline posterior draw across future observations.
    Column j contains the sum of the first j+1 observations. Generate at
    least 2*N-1 columns to preserve the random stream for shorter grids.
    Return baseline posterior parameters and the matrix of prefix sums.
    """
    n = len(data["y"])
    width = max(2 * n - 1, size or 0)
    shape = (reps, width)
    p = posterior(model, baseline, n, np.sum(data["y"]))
    rng = np.random.default_rng(seed)
    if model.name == "normal_known":
        latent = rng.normal(p[0], np.sqrt(p[1]), size=(reps, 1))
        totals = np.arange(1, width + 1) * latent + model.options.get("sigma", 1.0) * rng.normal(
            size=shape
        ).cumsum(axis=1)
    elif model.name == "poisson_gamma":
        latent = rng.gamma(p[0], 1 / p[1], size=(reps, 1))
        totals = rng.poisson(latent, size=shape).cumsum(axis=1)
    else:
        latent = rng.beta(*p, size=(reps, 1))
        totals = rng.binomial(model.options.get("trials", 20), latent, size=shape).cumsum(axis=1)
    return p, totals


def loss_bank(model, prior, p, totals, grid, *, n):
    """Compute analytic KL(P || Q_m) for every path and signed candidate.

    P is the observed baseline posterior with parameters p. Q_m uses
    the target prior and the first n-m new observations from that row
    of totals. At m=0 the sizes agree but the data are different; at
    m=n use the target prior alone. Return a matrix of shape
    (number of paths, len(grid)) in grid order.
    """
    k = n - signed_grid(n, grid)
    a, b = p
    if max(k) > totals.shape[1]:
        raise DefinitionError("Predictive bank is too short for this Lin grid")
    sums = totals[:, np.maximum(k - 1, 0)].copy()
    sums[:, k == 0] = 0
    u, v = posterior(model, prior, k, sums)
    if model.name == "normal_known":
        d = 0.5 * (np.log(v / b) + (b + (u - a) ** 2) / v - 1)
    elif model.name == "poisson_gamma":
        d = (a - u) * digamma(a) - gammaln(a) + gammaln(u) + u * np.log(b / v) + a * (v - b) / b
    else:
        d = (
            betaln(u, v)
            - betaln(a, b)
            + (a - u) * digamma(a)
            + (b - v) * digamma(b)
            + (u + v - a - b) * digamma(a + b)
        )
    if not np.isfinite(d).all() or (d < -1e-8).any():
        raise NumericalFailure("Invalid Lin KL value; no paths or candidates were discarded")
    return np.maximum(d, 0)


def reduce_bank(grid, loss):
    """Reduce a (path, signed candidate) KL matrix in both orders.

    Return the selected offset on each path, the mean loss curve and
    its selected offset. A tie favors the smallest absolute offset;
    opposite winners at that magnitude contribute zero.

    Examples
    --------
    The first two paths prefer -1 but the third has a large loss there.
    The mean selection is -1/3, while the mean loss is smallest at +1.

    >>> import numpy as np
    >>> chosen, curve, pooled = reduce_bank(
    ...     [-1, 1], np.array([[0., 1.], [0., 1.], [9., 0.]]))
    >>> chosen.tolist(), pooled
    ([-1, -1, 1], 1)
    """
    m = np.asarray(grid)

    means = loss.mean(axis=0)
    selected = signed_minimum(m, loss)
    return selected, means, int(signed_minimum(m, means))


def cell(model, data, info, base, target, grid, reps, seed, order=ORDERS[0], bank=None, *, on_paths=None):
    """Evaluate analytic baseline-to-target KL on nested fresh data.

    A supplied prediction bank can be reused across target priors; selection uses
    the requested aggregation order.
    """
    validate_target(model, target)
    if order not in ORDERS:
        raise DefinitionError(f"Choose lin_aggregation from {ORDERS}")
    grid = signed_grid(len(data["y"]), grid)
    n = len(data["y"])
    p, totals = predictive_totals(model, data, base, reps, seed, size=n - grid[0]) if bank is None else bank
    loss = loss_bank(model, info, p, totals, grid, n=n)
    return summarize(grid, loss, order, on_paths)


def summarize(grid, loss, order, on_paths):
    """Report both aggregation orders from a single KL matrix.

    select_then_average uses the mean signed selection, which can be
    fractional. average_then_select minimizes the mean KL by candidate.
    Only the requested order supplies the primary epss field.
    """
    sel, means, pooled = reduce_bank(grid, loss)
    if on_paths is not None:
        on_paths(grid, loss, sel)
    avg = float(sel.mean())
    return (
        dict(
            status="matched",
            epss=avg if order == ORDERS[0] else pooled,
            select_then_average=avg,
            average_then_select=pooled,
            lin_aggregation=order,
        ),
        [dict(m=int(m), loss=float(v), selected_paths=int((sel == m).sum())) for m, v in zip(grid, means)],
        [dict(path=i, signed_m=int(m)) for i, m in enumerate(sel)],
    )


def neighbor_bank(provider, data, base, target, reps, seed, budget, k, *, size=None):
    """One fixed baseline comparison cloud and one nested predictive dataset per path."""
    from priorlens.core import seed_for
    from priorlens.matching.neighbors import KNNReference, target_cloud

    model = provider.model

    def rng(label):
        return np.random.default_rng(seed_for(seed, "lin_knn", label))

    post = provider.fit(data, base, seed_for(seed, "lin_knn", "baseline_fit") % (2**32 - 1))
    reference = KNNReference(target_cloud(post, target, budget, rng("baseline_cloud")), k)
    latent = post.sample(reps, rng("baseline_latent"))
    generator = rng("predictive")
    n = len(data["y"])
    size = max(2 * n - 1, size or 0)
    paths = [
        model.simulate([latent[v][s] for v in model.variables], size, generator, data) for s in range(reps)
    ]
    return reference, paths, n


def neighbor_cell(provider, bank, info, target, grid, seed, budget, order, on_paths=None):
    """Fit fresh-prefix posteriors; numerical streams are paired across prior settings."""
    from priorlens.core import seed_for
    from priorlens.matching.neighbors import target_cloud

    reference, paths, n = bank
    loss = np.empty((len(paths), len(grid)))
    for s, path in enumerate(paths):
        for j, m in enumerate(grid):
            if m == n and s:
                # The target prior and baseline cloud do not depend on this path.
                loss[s, j] = loss[0, j]
                continue
            prefix = provider.model.subset(path, np.arange(n - int(m)))
            stamp = seed_for(seed, "lin_knn", "candidate_fit", s, int(m)) % (2**32 - 1)
            post = provider.fit(prefix, info, stamp)
            rng = np.random.default_rng(seed_for(seed, "lin_knn", "candidate_cloud", s, int(m)))
            loss[s, j] = reference.divergence(target_cloud(post, target, budget, rng))
            provider.cache.clear()  # one-use fits, potentially large IS clouds
    return summarize(grid, loss, order, on_paths)

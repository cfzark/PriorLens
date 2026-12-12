"""Coverage EPSS on paired, nested deletion paths.

Use the same retained observations for both prior roles. Scalar updates
use models.scalar_conjugacy, while joint targets use posterior regions.
matching.losses supplies the reciprocal coverage loss. Select a signed
deletion on each path before averaging.
"""

from functools import lru_cache

import numpy as np

from priorlens.core import NumericalFailure, digest, seed_for
from priorlens.matching.losses import Coverage, coverage_terms
from priorlens.models.baseline_support import BoxBaseline
from priorlens.models.scalar_conjugacy import posterior_law
from priorlens.presets import SCALAR


def select(positive, negative, k):
    """Select a signed deletion and its minimum coverage loss on each path.

    Parameters
    ----------
    positive, negative : ndarray, shape (n_paths, n_sizes)
        Losses after deleting from the target or baseline side, respectively.
        The opposite side always uses the full observed data.
    k : ndarray, shape (n_sizes,)
        Increasing nonnegative deletion sizes shared by both arms.

    Returns
    -------
    offsets, minima : ndarray
        One signed offset and one minimum loss per path. Among exact ties,
        prefer the smallest deletion. If both arms still tie, report zero
        for that path while keeping the attained loss.

    Examples
    --------
    Both arms prefer deleting two units. Their signs cancel, but the
    minimum loss is 0.1, not the loss of 0.4 at zero deletion.

    >>> import numpy as np
    >>> loss = np.array([[0.4, 0.1]])
    >>> m, best = select(loss, loss, np.array([0, 2]))
    >>> m.tolist(), best.tolist()
    ([0.0], [0.1])
    """
    if not np.isfinite(positive).all() or not np.isfinite(negative).all():
        raise NumericalFailure("Nonfinite coverage loss; no paths were discarded")
    best = np.minimum(positive, negative)
    j = best.argmin(axis=1)
    i = np.arange(len(j))
    return k[j] * np.sign(negative[i, j] - positive[i, j]), best[i, j]


def scalar_rv(model, prior, n, total):
    """Construct the scalar posterior law from counts and sufficient totals.

    Use the bounded law when the baseline support was restricted before
    fitting. Clipping draws from the unrestricted law is not equivalent.
    """
    if isinstance(prior, BoxBaseline):
        from priorlens.inference.bounded import scalar_box_law

        return scalar_box_law(model, prior, n, total)
    return posterior_law(model, prior, n, total)


def exact_terms(fixed, varied):
    """Return loss and both central 95% cross-coverages using scalar CDFs.

    The first probability is under the fixed full-data law, evaluated
    on the interval of the varying law. Reverse roles for the second.
    """

    def mass(p, q):
        return p.cdf(q.ppf(0.975)) - p.cdf(q.ppf(0.025))

    a, b = mass(fixed, varied), mass(varied, fixed)
    return coverage_terms(a, b)["loss"], a, b


def _scalar_deletion(model, data, info, base, k, orders, detail):
    """Score all paths by their retained sufficient statistics, without sampling posteriors."""
    y = np.asarray(data["y"])
    counts = len(y) - k
    totals = y[orders].cumsum(axis=1)[:, counts - 1]
    totals[:, k == 0] = y.sum()
    totals[:, counts == 0] = 0
    full = [scalar_rv(model, p, len(y), y.sum()) for p in (info, base)]

    def arm(fixed, prior):
        if isinstance(prior, BoxBaseline) and np.any(counts == 0):
            # Empty bounded prior and nonempty truncated posterior are different
            # laws. Evaluate each block, preserving the analytic nonempty curve.
            empty = counts == 0
            terms = [np.empty(totals.shape) for _ in range(3)]
            for mask in (empty, ~empty):
                if mask.any():
                    subset_terms = exact_terms(fixed, scalar_rv(model, prior, counts[mask], totals[:, mask]))
                    for out, value in zip(terms, subset_terms):
                        out[:, mask] = value
            return terms
        return exact_terms(fixed, scalar_rv(model, prior, counts, totals))

    terms = [arm(full[1 - j], p) for j, p in enumerate((info, base))]
    return _finish([arm[0] for arm in terms], terms, k, len(orders), detail)


def regional_deletion(
    model, data, info, base, k, orders, fit_measures, details, *, cross=None, frozen_zero=True
):
    """Fit a retained subset once per prior and project it onto every requested target."""
    paths, n = orders.shape
    compare = Coverage(region="central", cache_prepared=True)
    full = [fit_measures(data, p) for p in (info, base)]

    def terms_for(p, q):
        if cross is not None:
            a, b = cross(p, q)
            return coverage_terms(a, b)["loss"], a, b
        r = compare(p, q)
        return r["loss"], r["cp1"][0], r["cp2"][0]

    f = [terms_for(p, q) for p, q in zip(*full)]
    zero = [[(loss, b, a) for loss, a, b in f], f]
    if cross is not None and frozen_zero:
        # Frozen banks store one signed zero: full baseline vs full target.
        zero[1] = zero[0]

    @lru_cache(maxsize=256)
    def pair(ix):
        subset = model.subset(data, ix)
        return [
            [terms_for(a, b) for a, b in zip(full[1 - arm], fit_measures(subset, p))]
            for arm, p in enumerate((info, base))
        ]

    save_cp = any(d is not None and d.candidates for d in details)
    losses = np.empty((len(details), 2, paths, len(k)))
    coverages = np.empty((len(details), 2, 2, paths, len(k))) if save_cp else None
    for i, order in enumerate(orders):
        for j, size in enumerate(k):
            try:
                values = pair(tuple(sorted(order[: n - size]))) if size else zero
                for arm, group in enumerate(values):
                    for h, (loss, a, b) in enumerate(group):
                        losses[h, arm, i, j] = loss
                        if save_cp:
                            coverages[h, arm, :, i, j] = a, b
            except Exception as e:
                e.context = {"path": i, "size": int(size), "retained_indices": order[: n - size].tolist()}
                raise
    return [
        _finish(
            losses[h],
            [(losses[h, arm], *coverages[h, arm]) for arm in range(2)] if save_cp else None,
            k,
            paths,
            d,
        )
        for h, d in enumerate(details)
    ]


def neighbor_deletion(model, data, info, base, grid, orders, provider, targets, details, seed, budget, k):
    """Keep the paired deletion law; replace only the credible-region estimator."""
    from priorlens.matching.neighbors import KNNRegion, reciprocal, target_cloud, thin

    def numeric_key(x):
        # A grid writes e.g. 1.0 even when the same baseline was supplied as 1.
        if isinstance(x, dict):
            return {name: numeric_key(v) for name, v in x.items()}
        if isinstance(x, (list, tuple, np.ndarray)):
            return [numeric_key(v) for v in x]
        return float(x) if type(x) in (int, float) else x

    def regions(subset, prior):
        stamp = seed_for(seed, "knn_hdr", digest(subset), digest(numeric_key(prior))) % (2**32 - 1)

        def rng(t):
            return np.random.default_rng(seed_for(stamp, "points", t.id))

        if provider is None:
            measures = model.measures(subset, prior, targets, stamp)
            return [
                KNNRegion(thin(p.values, p.weights, budget, rng(t)), k) for t, p in zip(targets, measures)
            ]
        post = provider.fit(subset, prior, stamp)
        result = [KNNRegion(target_cloud(post, t, budget, rng(t)), k) for t in targets]
        provider.cache.clear()
        return result

    return regional_deletion(
        model, data, info, base, grid, orders, regions, details, cross=reciprocal, frozen_zero=False
    )


def _finish(losses, terms, k, paths, detail):
    selected, minima = select(*losses, k)
    if detail is not None:
        best_ix = np.minimum(*losses).argmin(axis=1)
        for i, (m, j) in enumerate(zip(selected, best_ix)):
            direction = "positive" if m > 0 else "negative" if m < 0 else "split" if k[j] else "zero"
            detail.path(i, m, k[j], direction, minima[i])
            if detail.candidates:
                for arm, (loss, a, b) in enumerate(terms):
                    for h, size in enumerate(k):
                        detail.candidate(
                            i,
                            size if arm == 0 else -size,
                            ("positive", "negative")[arm],
                            loss[i, h],
                            r1=a[i, h],
                            r2=b[i, h],
                        )
    return dict(epss=float(selected.mean()), mean_min_loss=float(minima.mean()))


CENTRAL_RULE = "two_arm_subsample_central95_H1_symmetric"


def estimate_targets(impl, data, info, baseline, targets, grid, seed, provider, writers, orders):
    """Estimate coverage EPSS for each target using paired deletion paths.

    A path is a permutation of the N observed rows. At size k, retain
    the first N-k rows on the reduced side in both arms. At zero both
    posteriors use all N rows. Candidates are nested, not fresh samples.

    Minimize within each path, then average signed offsets and attained
    losses separately. Return a rule label and summaries in target order.
    Shared fits do not pool losses across targets.
    """
    # Preserve the analytic one-dimensional coverage route when available.
    allow_scalar_law = not isinstance(baseline, BoxBaseline) or len(targets) == 1
    results = [None] * len(targets)
    regional = []
    for j, t in enumerate(targets):
        if (
            allow_scalar_law
            and impl.name in SCALAR
            and t.dimension == 1
            and t.coordinates[0].transform == "identity"
        ):
            results[j] = _scalar_deletion(impl, data, info, baseline, grid, orders, writers[j])
        else:
            regional.append(j)
    if regional:
        ts = [targets[j] for j in regional]

        def measures(d, p):
            s = seed_for(seed, "fit", digest(d), digest(p)) % (2**32 - 1)
            if provider is None:
                return [impl.measure(d, p, ts[0], s)] if len(targets) == 1 else impl.measures(d, p, ts, s)
            post = provider.fit(d, p, s)
            if len(provider.cache) > 256:
                provider.cache.popitem(last=False)
            return [post.target(t, provider.settings["posterior_draws"], s) for t in ts]

        output = regional_deletion(
            impl, data, info, baseline, grid, orders, measures, [writers[j] for j in regional]
        )
        for j, value in zip(regional, output):
            results[j] = value
    return CENTRAL_RULE, results

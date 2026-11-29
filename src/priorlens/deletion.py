"""Paper CP: paired, nested deletion, not independent resampling per arm."""
from functools import lru_cache
import numpy as np
from scipy import stats
from prioreffect_v2.core import NumericalFailure
from prioreffect_v2.losses import Coverage, coverage_terms


def select(positive, negative, k):
    """Rows are paths; k is sorted. Exact opposite-arm ties split equally."""
    best = np.minimum(positive, negative)
    if not np.isfinite(best).all():
        raise NumericalFailure("Nonfinite coverage loss; no paths were discarded")
    j = best.argmin(axis=1)
    i = np.arange(len(j))
    return k[j]*np.sign(negative[i,j]-positive[i,j]), best[i,j]


def scalar_rv(model, prior, n, total):
    fam = prior["family"]
    if model.name == "normal_known":
        variance = model.options.get("sigma", 1.)**2
        prec = 1/prior["sd"]**2 if fam == "normal" else 0.
        v = 1/(prec+n/variance)
        return stats.norm((prec*prior.get("mean", 0)+total/variance)*v, np.sqrt(v))
    a = .5 if fam == "jeffreys" else 1.
    if model.name == "poisson_gamma":
        return stats.gamma(prior.get("shape", a)+total, scale=1/(prior.get("rate", 0.)+n))
    return stats.beta(prior.get("a", a)+total, prior.get("b", a)+n*model.options["trials"]-total)


def exact_loss(fixed, varied):
    def mass(p, q):
        return p.cdf(q.ppf(.975))-p.cdf(q.ppf(.025))
    return coverage_terms(mass(fixed,varied), mass(varied,fixed))["loss"]


def deletion(model, data, info, base, target, k, paths, seed, fit_measure):
    from .presets import SCALAR
    n = len(data["y"])
    rng = np.random.default_rng(seed)
    orders = np.asarray([rng.permutation(n) for _ in range(paths)])
    if model.name in SCALAR and target.dimension == 1 and target.coordinates[0].transform == "identity":
        y = np.asarray(data["y"])
        counts = n-k
        totals = y[orders].cumsum(axis=1)[:,counts-1]
        totals[:,k==0] = y.sum()
        full = [scalar_rv(model,p,n,y.sum()) for p in (info,base)]
        losses = [exact_loss(full[1-j],scalar_rv(model,p,counts,totals)) for j,p in enumerate((info,base))]
    else:
        compare = Coverage(region="central", cache_prepared=True)
        full = [fit_measure(data, p) for p in (info,base)]
        zero = compare(*full)["loss"]
        @lru_cache(maxsize=256)
        def pair(ix):
            subset = model.subset(data, ix)
            return tuple(compare(full[1-j], fit_measure(subset,p))["loss"] for j,p in enumerate((info,base)))
        losses = np.empty((2,paths,len(k)))
        for i,order in enumerate(orders):
            for j,size in enumerate(k):
                try:
                    losses[:,i,j] = pair(tuple(sorted(order[:n-size]))) if size else zero
                except Exception as e:
                    e.context = {"path":i, "size":int(size), "retained_indices":order[:n-size].tolist()}
                    raise
    selected, minima = select(*losses,k)
    return dict(epss=float(selected.mean()), mean_min_loss=float(minima.mean()))

"""Paper CP: paired, nested deletion, not independent resampling per arm."""
from functools import lru_cache
import numpy as np
from scipy import stats
from priorlens.core import NumericalFailure
from priorlens.matching.losses import Coverage, coverage_terms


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


def exact_terms(fixed, varied):
    def mass(p, q):
        return p.cdf(q.ppf(.975))-p.cdf(q.ppf(.025))
    a, b = mass(fixed,varied), mass(varied,fixed)
    return coverage_terms(a, b)["loss"], a, b


def deletion(model, data, info, base, target, k, paths, seed, fit_measure, detail=None, *, orders=None):
    from priorlens.presets import SCALAR
    n = len(data["y"])
    if orders is None:
        rng = np.random.default_rng(seed)
        orders = np.asarray([rng.permutation(n) for _ in range(paths)])
    if model.name in SCALAR and target.dimension == 1 and target.coordinates[0].transform == "identity":
        y = np.asarray(data["y"])
        counts = n-k
        totals = y[orders].cumsum(axis=1)[:,counts-1]
        totals[:,k==0] = y.sum()
        totals[:,counts==0] = 0
        full = [scalar_rv(model,p,n,y.sum()) for p in (info,base)]
        terms = [exact_terms(full[1-j],scalar_rv(model,p,counts,totals)) for j,p in enumerate((info,base))]
        losses = [arm[0] for arm in terms]
    else:
        return regional_deletion(model,data,info,base,k,orders,
            lambda d,p:[fit_measure(d,p)], [detail])[0]
    return _finish(losses,terms,k,paths,detail)


def regional_deletion(model,data,info,base,k,orders,fit_measures,details, *, cross=None):
    """Fit a retained subset once per prior and project it onto every requested target."""
    paths,n = orders.shape
    compare = Coverage(region="central", cache_prepared=True)
    full = [fit_measures(data,p) for p in (info,base)]
    def terms_for(p,q):
        if cross is not None:
            a,b = cross(p,q)
            return (.95-min(a,b))**2+(a-b)**2,a,b
        r = compare(p,q)
        return r["loss"],r["cp1"][0],r["cp2"][0]
    f = [terms_for(p,q) for p,q in zip(*full)]
    zero = [[(loss,b,a) for loss,a,b in f], f]
    if cross is not None:
        # Frozen banks store one signed zero: full baseline vs full target.
        zero[1] = zero[0]
    @lru_cache(maxsize=256)
    def pair(ix):
        subset = model.subset(data,ix)
        return [[terms_for(a,b) for a,b in zip(full[1-arm],fit_measures(subset,p))]
                for arm,p in enumerate((info,base))]
    save_cp = any(d is not None and d.candidates for d in details)
    losses = np.empty((len(details),2,paths,len(k)))
    coverages = np.empty((len(details),2,2,paths,len(k))) if save_cp else None
    for i,order in enumerate(orders):
        for j,size in enumerate(k):
            try:
                values = pair(tuple(sorted(order[:n-size]))) if size else zero
                for arm,group in enumerate(values):
                    for h,(loss,a,b) in enumerate(group):
                        losses[h,arm,i,j] = loss
                        if save_cp:
                            coverages[h,arm,:,i,j] = a,b
            except Exception as e:
                e.context = {"path":i,"size":int(size),"retained_indices":order[:n-size].tolist()}
                raise
    return [_finish(losses[h], [(losses[h,arm],*coverages[h,arm]) for arm in range(2)]
                    if save_cp else None,k,paths,d) for h,d in enumerate(details)]


def _finish(losses,terms,k,paths,detail):
    selected, minima = select(*losses,k)
    if detail is not None:
        best_ix = np.minimum(*losses).argmin(axis=1)
        for i,(m,j) in enumerate(zip(selected,best_ix)):
            direction = ("positive" if m>0 else "negative" if m<0 else "split" if k[j] else "zero")
            detail.path(i,m,k[j],direction,minima[i])
            if detail.candidates:
                for arm,(loss,a,b) in enumerate(terms):
                    for h,size in enumerate(k):
                        detail.candidate(i, size if arm==0 else -size, ("positive","negative")[arm],
                                         loss[i,h],r1=a[i,h],r2=b[i,h])
    return dict(epss=float(selected.mean()), mean_min_loss=float(minima.mean()))

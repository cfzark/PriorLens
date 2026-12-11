"""Paper CP: paired, nested deletion, not independent resampling per arm."""
from functools import lru_cache
import numpy as np
from priorlens.models.scalar_conjugacy import posterior_law
from priorlens.core import NumericalFailure, digest, seed_for
from priorlens.presets import SCALAR
from priorlens.models.baseline_support import BoxBaseline
from priorlens.matching.losses import Coverage, coverage_terms


def select(positive, negative, k):
    """Return signed offsets and attained losses, one per path (rows).

    Columns are sorted deletion magnitudes. First minimize over both arms,
    then minimize magnitude on ties. Equal winning arms at that magnitude
    contribute zero; the returned loss is the attained minimum, not
    necessarily the loss at zero deletion.
    """
    best = np.minimum(positive, negative)
    if not np.isfinite(best).all():
        raise NumericalFailure("Nonfinite coverage loss; no paths were discarded")
    j = best.argmin(axis=1)
    i = np.arange(len(j))
    return k[j]*np.sign(negative[i,j]-positive[i,j]), best[i,j]


def scalar_rv(model, prior, n, total):
    if isinstance(prior, BoxBaseline):
        from priorlens.inference.bounded import scalar_box_law
        return scalar_box_law(model,prior,n,total)
    return posterior_law(model, prior, n, total)


def exact_terms(fixed, varied):
    def mass(p, q):
        return p.cdf(q.ppf(.975))-p.cdf(q.ppf(.025))
    a, b = mass(fixed,varied), mass(varied,fixed)
    return coverage_terms(a, b)["loss"], a, b


def _scalar_deletion(model, data, info, base, k, orders, detail):
    """Score all paths by their retained sufficient statistics, without sampling posteriors."""
    y = np.asarray(data["y"])
    counts = len(y) - k
    totals = y[orders].cumsum(axis=1)[:, counts-1]
    totals[:, k == 0] = y.sum()
    totals[:, counts == 0] = 0
    full = [scalar_rv(model,p,len(y),y.sum()) for p in (info,base)]
    terms = [exact_terms(full[1-j],scalar_rv(model,p,counts,totals)) for j,p in enumerate((info,base))]
    return _finish([arm[0] for arm in terms], terms, k, len(orders), detail)


def regional_deletion(model,data,info,base,k,orders,fit_measures,details, *, cross=None, frozen_zero=True):
    """Fit a retained subset once per prior and project it onto every requested target."""
    paths,n = orders.shape
    compare = Coverage(region="central", cache_prepared=True)
    full = [fit_measures(data,p) for p in (info,base)]
    def terms_for(p,q):
        if cross is not None:
            a,b = cross(p,q)
            return coverage_terms(a,b)["loss"],a,b
        r = compare(p,q)
        return r["loss"],r["cp1"][0],r["cp2"][0]
    f = [terms_for(p,q) for p,q in zip(*full)]
    zero = [[(loss,b,a) for loss,a,b in f], f]
    if cross is not None and frozen_zero:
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


def neighbor_deletion(model,data,info,base,grid,orders,provider,targets,details,seed,budget,k):
    """Keep the paired deletion law; replace only the credible-region estimator."""
    from priorlens.core import digest, seed_for
    from priorlens.matching.neighbors import KNNRegion, reciprocal, target_cloud, thin
    def numeric_key(x):
        # A grid writes e.g. 1.0 even when the same baseline was supplied as 1.
        if isinstance(x,dict):
            return {name:numeric_key(v) for name,v in x.items()}
        if isinstance(x,(list,tuple,np.ndarray)):
            return [numeric_key(v) for v in x]
        return float(x) if type(x) in (int,float) else x
    def regions(subset,prior):
        stamp = seed_for(seed,"knn_hdr",digest(subset),digest(numeric_key(prior))) % (2**32-1)
        def rng(t):
            return np.random.default_rng(seed_for(stamp,"points",t.id))
        if provider is None:
            measures = model.measures(subset,prior,targets,stamp)
            return [KNNRegion(thin(p.values,p.weights,budget,rng(t)),k) for t,p in zip(targets,measures)]
        post = provider.fit(subset,prior,stamp)
        result = [KNNRegion(target_cloud(post,t,budget,rng(t)),k) for t in targets]
        provider.cache.clear()
        return result
    return regional_deletion(model,data,info,base,grid,orders,regions,details,cross=reciprocal,frozen_zero=False)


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


CENTRAL_RULE = "two_arm_subsample_central95_H1_symmetric"


def replay_case(model, settings):
    """Resolve the paper coverage geometry once for the whole prior grid."""
    if "geometry_rep" in settings:
        return "midge" if model == "nig" else "school"
    if "lupus_paper_rep" in settings:
        return "lupus"
    if "ig_paper_rep" in settings:
        return "igschool" if model == "eight_schools" else "ig-gaussian"
    return None


def estimate_targets(impl,data,info,baseline,targets,grid,seed,provider,writers,orders,replay_case):
    """Score one or more targets on the supplied common deletion orders.

    Select analytic scalar, fitted-region or paper geometry without changing the
    path law; return the rule label and results in target order.
    """
    if replay_case == "ig-gaussian":
        from priorlens.replay.ig_replay import gaussian_cp
        return CENTRAL_RULE, [gaussian_cp(provider,data,info,baseline,grid,orders,writers[0])]
    # Preserve the analytic one-dimensional coverage route when available.
    allow_scalar_law = (not isinstance(baseline, BoxBaseline) or
                        (len(targets) == 1 and len(data["y"]) not in grid))
    results = [None]*len(targets)
    regional = []
    for j,t in enumerate(targets):
        if allow_scalar_law and impl.name in SCALAR and t.dimension == 1 and t.coordinates[0].transform == "identity":
            results[j] = _scalar_deletion(impl,data,info,baseline,grid,orders,writers[j])
        else:
            regional.append(j)
    if regional:
        ts = [targets[j] for j in regional]
        def measures(d,p):
            s = seed_for(seed,"fit",digest(d),digest(p)) % (2**32-1)
            if provider is None:
                return [impl.measure(d,p,ts[0],s)] if len(targets)==1 else impl.measures(d,p,ts,s)
            post = provider.fit(d,p,s)
            if len(provider.cache)>256: provider.cache.popitem(last=False)
            return [post.target(t,provider.settings["posterior_draws"],s) for t in ts]
        cross=None
        if replay_case is not None:
            from priorlens.replay.paper_numerics import cp_tools
            s=provider.settings
            measures,cross=cp_tools(provider,data,ts,
                s.get("geometry_rep",s.get("lupus_paper_rep",s.get("ig_paper_rep"))),replay_case)
        output = regional_deletion(impl,data,info,baseline,grid,orders,measures,[writers[j] for j in regional],cross=cross)
        for j,value in zip(regional,output):
            results[j] = value
    return CENTRAL_RULE,results

"""Fresh baseline-predictive Lin KL matching for scalar conjugate models."""
import numpy as np
from scipy.special import betaln, digamma, gammaln
from priorlens.core import DefinitionError, NumericalFailure
from priorlens.matching.risk_selection import signed_minimum

ORDERS = ("select_then_average", "average_then_select")
MODELS = ("normal_known", "poisson_gamma", "beta_binomial")


def signed_grid(n, values):
    m = np.asarray(values)
    if (m.ndim != 1 or not m.size or m.dtype.kind not in "iu" or
            np.any(m[1:]<=m[:-1]) or m[0]<=-n or m[-1]>=n):
        raise DefinitionError("Lin KL requires increasing distinct signed integers with -N < m < N")
    return m


def validate_target(model,target):
    if (model.name not in MODELS or target.dimension!=1 or target.focal_unit_id or
            target.coordinates[0].variable!=model.variables[0] or target.coordinates[0].transform!="identity"):
        raise DefinitionError("Lin KL supports the natural scalar (or affine-scaled) conjugate parameter")


def posterior(model, prior, n, total):
    """Normal mean/variance, Gamma shape/rate, or the two Beta shapes."""
    family = prior["family"]
    if model.name=="normal_known":
        var = model.options.get("sigma",1.)**2
        precision = 1/prior["sd"]**2 if family=="normal" else 0.
        v = 1/(precision+n/var)
        return (prior.get("mean",0)*precision+total/var)*v, v
    if model.name=="poisson_gamma":
        a,b=(prior["shape"],prior["rate"]) if family=="gamma" else (.5 if family=="jeffreys" else 1.,0.)
        return total+a, n+b
    if model.name=="beta_binomial":
        offset=.5 if family=="jeffreys" else 1.
        a,b=(prior["a"],prior["b"]) if family=="beta" else (offset,offset)
        return total+a, n*model.options.get("trials",20)-total+b
    raise DefinitionError("Unsupported Lin KL model")


def predictive_totals(model, data, baseline, reps, seed):
    """Each row has a shared latent and all 2N-1 nested fresh prefixes; no observed rows appended."""
    n=len(data["y"]); shape=(reps,2*n-1)
    p=posterior(model,baseline,n,np.sum(data["y"]))
    rng=np.random.default_rng(seed)
    if model.name=="normal_known":
        latent=rng.normal(p[0],np.sqrt(p[1]),size=(reps,1))
        totals=np.arange(1,2*n)*latent+model.options.get("sigma",1.)*rng.normal(size=shape).cumsum(axis=1)
    elif model.name=="poisson_gamma":
        latent=rng.gamma(p[0],1/p[1],size=(reps,1))
        totals=rng.poisson(latent,size=shape).cumsum(axis=1)
    else:
        latent=rng.beta(*p,size=(reps,1))
        totals=rng.binomial(model.options.get("trials",20),latent,size=shape).cumsum(axis=1)
    return p,totals


def loss_bank(model,prior,p,totals,grid):
    n=(totals.shape[1]+1)//2
    k=n-signed_grid(n,grid)
    a,b=p
    u,v=posterior(model,prior,k,totals[:,k-1])
    if model.name=="normal_known":
        d=.5*(np.log(v/b)+(b+(u-a)**2)/v-1)
    elif model.name=="poisson_gamma":
        d=(a-u)*digamma(a)-gammaln(a)+gammaln(u)+u*np.log(b/v)+a*(v-b)/b
    else:
        d=betaln(u,v)-betaln(a,b)+(a-u)*digamma(a)+(b-v)*digamma(b)+(u+v-a-b)*digamma(a+b)
    if not np.isfinite(d).all() or (d < -1e-8).any():
        raise NumericalFailure("Invalid Lin KL value; no paths or candidates were discarded")
    return np.maximum(d,0)


def reduce_bank(grid,loss):
    m=np.asarray(grid)

    means=loss.mean(axis=0)
    selected=signed_minimum(m,loss)
    return selected,means,int(signed_minimum(m,means))


def cell(model,data,info,base,target,grid,reps,seed,order=ORDERS[0],bank=None,*,on_paths=None):
    validate_target(model,target)
    if order not in ORDERS: raise DefinitionError(f"Choose lin_aggregation from {ORDERS}")
    grid=signed_grid(len(data["y"]),grid)
    p,totals=predictive_totals(model,data,base,reps,seed) if bank is None else bank
    loss=loss_bank(model,info,p,totals,grid)
    sel,means,pooled=reduce_bank(grid,loss)
    if on_paths is not None:
        on_paths(grid,loss,sel)
    avg=float(sel.mean())
    return (dict(status="matched",epss=avg if order==ORDERS[0] else pooled,
                 select_then_average=avg,average_then_select=pooled,lin_aggregation=order),
            [dict(m=int(m),loss=float(v),selected_paths=int((sel==m).sum())) for m,v in zip(grid,means)],
            [dict(path=i,signed_m=int(m)) for i,m in enumerate(sel)])

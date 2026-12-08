"""Exact empirical Clarke search for the Gaussian and Poisson paper panels."""
from itertools import combinations_with_replacement
from math import comb

import numpy as np
from scipy.special import digamma, gammaln, ndtri

VARIANTS = ("full", "baseline_only", "each_own")


class EmpiricalSearch:
    """Reusable sufficient statistics. Splitting a multiset preserves every possible sum."""
    def __init__(self, y, grid, model, *, budget=100000):
        self.support = np.unique(y)
        self.grid = np.asarray(grid)
        if (not len(self.support) or not np.isfinite(self.support).all() or
                self.grid.ndim != 1 or not len(self.grid) or self.grid.dtype.kind not in "iu" or
                self.grid[0] < 1 or np.any(np.diff(self.grid.astype(float)) <= 0)):
            raise ValueError("Clarke needs finite observed data and increasing positive integer sizes")
        self.model = model
        self.banks = {0: np.zeros(1)}
        if model == "normal_known":
            for k in sorted({int(j) for m in self.grid for j in (m//2, m-m//2)} - {0}):
                count = comb(len(self.support)+k-1, k)
                if count > budget or k > 1024:
                    raise ValueError("Gaussian Clarke half-multiset search exceeds its budget")
                self.banks[k] = np.unique(np.fromiter(
                    (sum(x) for x in combinations_with_replacement(self.support,k)),float,count=count))
        elif model == "poisson_gamma":
            if np.any(self.support < 0) or np.any(self.support != np.floor(self.support)):
                raise ValueError("Poisson data must be nonnegative integer counts")
            sums = np.zeros(1)
            for k in range(1,int(self.grid[-1])+1):
                if sums.size*len(self.support)>budget or k>budget:
                    raise ValueError("Poisson Clarke sum search exceeds its budget")
                sums = np.unique((sums[:,None]+self.support).ravel())
                if k in self.grid: self.banks[k] = sums
        else:
            raise ValueError("Paper Clarke modes require normal_known or poisson_gamma")

    def _nearest(self,m,desired):
        a,b = self.banks[m//2], self.banks[m-m//2]
        # For each left half sum only the two bracketing right sums can win.
        keys, rev = np.unique(desired,return_inverse=True)
        best = []
        for key in keys:
            j = np.searchsorted(b,key-a)
            cand = np.concatenate((a+b[np.maximum(j-1,0)], a+b[np.minimum(j,len(b)-1)]))
            dist = abs(cand-key)
            best.append(np.min(cand[dist==dist.min()]))
        return np.asarray(best)[rev]

    def evaluate(self, priors, baseline, *, variant="full", alpha=.05, sigma=1.):
        """Return matrices (candidate size, prior setting): min KL and best sum."""
        if variant not in VARIANTS or not isinstance(alpha,(float,int)) or not 0<alpha<1:
            raise ValueError("Unknown Clarke variant or invalid excluded HDR probability")
        fam = baseline["family"]
        gaussian = self.model=="normal_known"
        if gaussian:
            if fam not in {"normal","flat","jeffreys"} or any(p["family"]!="normal" for p in priors):
                raise ValueError("Gaussian Clarke requires a normal target and a flat or normal baseline")
            mu = np.array([p["mean"] for p in priors])
            sd = np.array([p["sd"] for p in priors])
            w = (sigma/baseline["sd"])**2 if fam=="normal" else 0.
            offset = w*baseline.get("mean",0.)
            z = -ndtri(alpha/2)
            central_var = 1-2*z*np.exp(-z*z/2)/(np.sqrt(2*np.pi)*(1-alpha))
        else:
            if variant!="full" or fam not in {"gamma","jeffreys","flat"} or any(p["family"]!="gamma" for p in priors):
                raise ValueError("Poisson Clarke supports full KL with a Gamma target; use Gaussian for truncated modes")
            a0,b0 = (baseline["shape"],baseline["rate"]) if fam=="gamma" else (.5 if fam=="jeffreys" else 1.,0.)
            a = np.array([p["shape"] for p in priors])
            b = np.array([p["rate"] for p in priors])
        losses, stats = [], []
        for m in self.grid:
            if gaussian:
                s = self._nearest(m,(m+w)*mu-offset)
                delta = (s+offset)/(m+w)-mu
                sp = sigma/np.sqrt(m+w)
                ratio = (sp/sd)**2
                loss = np.log(sd/sp)+.5*(delta/sd)**2 + .5*(ratio-1)*(1 if variant=="full" else central_var)
                if variant=="baseline_only": loss -= np.log1p(-alpha)
                if variant=="each_own":
                    extent, width = abs(delta)+z*sp, z*sd
                    finite = extent <= width+16*np.finfo(float).eps*np.maximum(extent,width)
            else:
                bank = self.banks[m]
                ap,bp = bank[:,None]+a0,m+b0
                kl = ((ap-a)*digamma(ap)-gammaln(ap)+gammaln(a)+a*np.log(bp/b)+ap*(b-bp)/bp)
                ix = np.argmin(kl,axis=0)
                s,loss = bank[ix],kl[ix,np.arange(len(priors))]
            # The finite both-truncated formula applies ONLY under containment.
            checked = loss[finite] if variant=="each_own" else loss
            if not np.isfinite(loss).all() or (checked < -1e-8).any():
                raise ArithmeticError("Invalid analytic Clarke KL (not an all-infinite support mismatch)")
            loss = np.maximum(loss,0)
            if variant=="each_own":
                loss = np.where(finite,loss,np.inf)
            losses.append(loss)
            stats.append(s)
        return np.asarray(losses),np.asarray(stats)

    def select_curve(self, losses, sums):
        ix = np.argmin(losses,axis=0)  # sorted m: smallest m on an exact tie
        col = np.arange(losses.shape[1])
        best = losses[ix,col]
        ok = np.isfinite(best)
        return dict(epss=np.where(ok,self.grid[ix],np.nan), min_kl=best,
                    best_sum=np.where(ok,sums[ix,col],np.nan),
                    status=np.where(ok,"ok","all_infinite_kl"))

    def select(self, priors, baseline, **options):
        return self.select_curve(*self.evaluate(priors,baseline,**options))


def paper_cell(model,data,prior,baseline,target,grid,variant,alpha=.05,*,prepared=None,budget=100000):
    if (target.dimension!=1 or target.coordinates[0].variable!=model.variables[0] or
            target.coordinates[0].transform!="identity" or target.focal_unit_id):
        raise ValueError("Paper Clarke requires the natural scalar parameter, optionally linearly scaled")
    search = prepared or EmpiricalSearch(data["y"],grid,model.name,budget=budget)
    loss,sums = search.evaluate([prior],baseline,variant=variant,alpha=alpha,sigma=model.options.get("sigma",1.))
    result = {k:v[0] for k,v in search.select_curve(loss,sums).items()}
    rows = [dict(m=int(m),loss=float(d),best_sum=float(s) if np.isfinite(d) else None,
                 status="ok" if np.isfinite(d) else "all_infinite_kl")
            for m,d,s in zip(grid,loss[:,0],sums[:,0])]
    return result,rows,[]

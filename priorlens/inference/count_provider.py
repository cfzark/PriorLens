"""Opt-in grouped Bernoulli IS fits; never deduplicate matching paths."""
import numpy as np
from scipy.special import expit
from priorlens.core import seed_for, digest
from priorlens.matching.paths import PathBank
from priorlens.inference.provider import PosteriorProvider


class CountProvider(PosteriorProvider):
    def __init__(self,model,settings,stream,observed=None,baseline=None,method=None):
        super().__init__(model,settings)
        self.stream=stream
        self.hits=0
        self.observed,self.baseline=observed,baseline
        self.rep=settings.get("lupus_paper_rep")
        self.method=method

    def paper_seed(self,tag,*parts):
        return seed_for(20260312,"lupus_v2_location_20260928",tag,self.rep,*parts,scheme="sha256_64_v2")

    def rng(self,*parts):
        return np.random.default_rng(self.paper_seed("sec54_paired_20261206",*parts))

    def predictive_bank(self,data,prior,grid,paths):
        if self.rep is None: return None
        # Invert the weighted slope CDF but retain the *whole* (intercept,slope)
        # atom. Index/design uniforms and Bernoulli uniforms are separate banks.
        post=self.fit(data,prior)
        order=np.argsort(post.points[:,1]); w=np.cumsum(post.weights[order])
        theta=post.points[order[np.searchsorted(w,self.rng("theta_rank").random(paths)*w[-1])]]
        x=np.asarray(data["x"]); rows=[dict(path=i,m=int(k)) for i in range(paths) for k in grid]
        for j,k in enumerate(grid):
            for arm,direction in enumerate(("positive","negative")):
                ix=self.rng("x",arm,int(k)).integers(len(x),size=(paths,k))
                u=self.rng("y",arm,int(k)).random((paths,k))
                y=u<expit(theta[:,:1]+theta[:,1:]*x[ix])
                for h in range(paths):
                    addition=dict(x=x[ix[h]].tolist(),y=y[h].astype(int).tolist())
                    rows[h*len(grid)+j][direction+"_data"]=self.model.append(data,addition)
        return PathBank(rows,digest(rows),digest(theta),dict(scheme="section54_fixed_design_crn"))

    def fit(self,data,prior,seed=123,anchor=None):
        # Patient identities are not part of the coefficient likelihood. Keep
        # preprocessing metadata, and never reuse this for patient-level targets.
        x=np.asarray(data["x"])
        y=np.asarray(data["y"])
        order=np.lexsort((y,x))
        canonical=dict(data,x=x[order].tolist(),y=y[order].tolist(),
                       unit_ids=[f"row_{i}" for i in range(len(y))])
        paired_seed=seed_for(self.stream,"lupus_count_fit",canonical["x"],canonical["y"],scheme="sha256_64_v2")
        if self.rep is not None:
            if data is self.observed:
                canonical=data
                paired_seed=self.paper_seed("sec54_is18_20261206","base_anchor" if prior==self.baseline else "info_anchor")
            else:
                levels=np.unique(self.observed["x"])
                idx=np.searchsorted(levels,x)
                cats=np.bincount(2*idx+y.astype(int),minlength=2*len(levels))
                if cats.max()>255: raise ValueError("Paper count key exceeds one byte")
                paired_seed=self.paper_seed("sec54_is18_20261206","counts",cats.astype("uint8").tobytes().hex())
            if self.method=="coverage":
                from priorlens.replay.seeds import seed as path_seed
                if data is self.observed:
                    if prior==self.baseline:paired_seed=self.paper_seed("baseline_full")
                    else:
                        q=(prior["loc"][1]+5)*4
                        if q!=int(q) or not 0<=q<=64 or int(q)%2:
                            raise ValueError("Section 5.4 CP requires a slope on the archived half-unit grid")
                        paired_seed=self.paper_seed("info_full",int(q)*13+6)
                else:
                    paired_seed=path_seed("anchored_lupus_real","counts",digest(prior),cats.tolist())
        key=self.key(canonical,prior,paired_seed)
        if key in self.cache:
            self.hits+=1
            self.cache.move_to_end(key)
        # No anchor reweighting: this preset always fits a fresh prior/count
        # combination at fixed IS18 precision; the bounded LRU is per worker.
        return super().fit(canonical,prior,paired_seed)

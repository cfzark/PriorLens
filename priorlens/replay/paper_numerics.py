"""Numerical rules for the Section 5 cohorts; no archived data dependencies."""
import numpy as np
from scipy import stats
from priorlens.core import digest, sampling_data, seed_for, weighted_quantile
from priorlens.matching import coverage_measures
from priorlens.replay.seeds import seed as path_seed


def cohort_seed(rep, *keys):
    return seed_for(20260312,rep,*keys,scheme="sha256_64_v2")

def float_prior(prior):
    # The published JSON digests distinguish 1 from 1.0. Priors in these
    # cohorts serialized hyperparameters as floats, not Python integers.
    return {k:(v if isinstance(v,str) else np.asarray(v,dtype=float).tolist()) for k,v in prior.items()}


def jones_seed(model, rep, location):
    if model=="nig":
        return cohort_seed(rep+1,f"mu_{int(round(1000*location)):04d}","source_factorized")
    return cohort_seed(max(0,rep),f"tau_scale_{int(round(location*100)):05d}","source_factorized")


class JonesNumerics:
    def __init__(self,model,settings,location):
        self.n=settings["posterior_draws"]
        self.probs=np.linspace(1e-6,1-1e-6,settings.get("jones_quantiles",2000))
        self.u=(np.arange(256)+.5)/256
        self.model=model
        self.seed=jones_seed(model,settings["geometry_rep"],location) if "geometry_rep" in settings else None
        angles=(np.arange(64)+.5)*np.pi/64
        self.directions=np.stack((np.cos(angles),np.sin(angles)),axis=1)

    def features(self,post,target):
        if target.dimension==2:
            # Historical Midge integration randomized by the old target ID,
            # even though the scientific coordinates were changed to variance.
            alias=("joint_log" if self.model=="nig" or
                   any(c.variable=="tau" and c.transform=="log" for c in target.coordinates)
                   else "joint_tau")
            key=digest([sampling_data(post.data),post.prior,post.engine,alias])
            s=seed_for(self.seed,"target",key,scheme="sha256_64_v2")
            xy=target.values(post.sample(self.n,np.random.default_rng(s)))
            points=np.ascontiguousarray(xy.T) if self.model=="nig" else xy.T
            proj=np.sort(self.directions@points,axis=1)
            if self.n%512==0:
                ranks=np.arange(self.n//512-1,self.n,self.n//256)
                q=(proj[:,ranks] if self.model=="nig" else proj[:,self.n//512-1::self.n//256].copy())
            else:
                p=np.arange(1,self.n+1)/self.n
                q=np.array([np.interp(self.u,p,x) for x in proj])
            return q,None
        c,=target.coordinates
        if self.model=="lupus_logistic":
            return weighted_quantile(c.forward(post.points[:,1]),self.u,post.weights),None
        if self.model=="nig":
            p=post.params;a,b=p["kappa"],p["eta"]
            x=(b*stats.invgamma.ppf(self.probs,a) if c.variable=="sigma2" else
               p["mu"]+np.sqrt(b/(a*p["lambda"]))*stats.t.ppf(self.probs,2*a))
            return c.forward(x),self.probs
        if c.variable=="tau":
            t=post.eta_ppf(self.probs)
            x=(t-np.log(c.reference))/c.scale if c.transform=="log" else c.forward(np.exp(t))
            return x,self.probs
        return post.target(target,self.n,0).quantile(self.probs),self.probs

    @staticmethod
    def distance(a,b):
        x,u=a; y,_=b
        return np.sqrt(np.mean((x-y)**2) if u is None else np.trapezoid((x-y)**2,u))


def cp_tools(provider,data,targets,rep,case):
    """Keep the subset's seed independent of its prior and of the target list."""
    ids={uid:i for i,uid in enumerate(data["unit_ids"])}
    def prepare(d,p):
        if case=="lupus":
            post=provider.fit(d,p)
            x=post.points[:,1]; order=np.argsort(x); x=x[order]
            w=post.weights/post.weights.sum(); F=np.r_[0.,np.cumsum(w[order])]
            return [(x,F,np.interp([.025,.975],F[1:]/F[-1],x))]
        key=("observed",) if d is data else ("subset",[ids[u] for u in d["unit_ids"]])
        s=path_seed("anchored",case,rep,*key)
        post=next(iter(provider.fit_many([d],p,[s])))
        return coverage_measures.prepare_measures(coverage_measures.target_measures(post,targets,provider.settings["posterior_draws"],s))
    def cross(a,b):
        if case!="lupus":return coverage_measures.reciprocal([a],[b])[0]
        def mass(p,q):
            x,F,_=p;lo,hi=q[2]
            return F[x.searchsorted(hi,"right")]-F[x.searchsorted(lo,"left")]
        return mass(a,b),mass(b,a)
    return prepare,cross


class PaperRisk:
    """Raw MSE in the arithmetic/order of the published bootstrap banks."""
    def __init__(self,provider,data,target):
        self.provider,self.coords=provider,target.coordinates
        self.model=provider.model.name
        if self.model=="eight_schools":
            self.rank={p:i for i,p in enumerate(zip(data["y"],data["s"]))}

    def canonical(self,d):
        if self.model!="eight_schools":return d
        order=sorted(range(len(d["y"])),key=lambda i:self.rank[d["y"][i],d["s"][i]])
        return self.provider.model.subset(d,order,auxiliary=True)

    def moments(self,post):
        if self.model=="lupus_logistic":
            return np.array([post.weights@post.points[:,1]]),None
        if self.model=="nig":
            y=np.asarray(post.data["y"]); n=len(y); p=post.prior
            total=y.sum(); avg=total/n
            ss=max((y*y).sum()-total**2/n,0.)
            if ss==0 and np.ptp(y)>0:ss=((y-avg)**2).sum()
            if p["family"]=="jeffreys":
                mean,lam,a,b=avg,n,(n-1)/2,ss/2
            else:
                k=1/p["tau0_sq"]
                mean,lam,a,b=(k*p["mu0"]+total)/(k+n),k+n,p["kappa"]+n/2,p["eta"]+.5*(ss+k*n/(k+n)*(avg-p["mu0"])**2)
            ev=b/(a-1); means={"mu":mean,"sigma2":ev};var={"mu":ev/lam,"sigma2":ev**2/(a-2)}
            return (np.array([means[c.variable]/c.scale for c in self.coords]),
                    np.array([var[c.variable]/c.scale**2 for c in self.coords]))
        from priorlens.matching.moments import school_moments
        return np.array([school_moments(post,c,None,2) for c in self.coords]).T

    def reference(self,data,base):
        post=next(iter(self.provider.fit_many([data],base,[0])))
        return self.moments(post)[0]

    def risk(self,post,ref):
        if self.model=="lupus_logistic":
            return post.weights@(post.points[:,1]-ref[0])**2
        m,v=self.moments(post)
        return (v+(m-ref)**2).sum()

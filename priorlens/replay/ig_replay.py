"""Frozen Section 5.1 streams for small path replays or the original budgets."""
import numpy as np
from scipy import special
from scipy.integrate import cumulative_trapezoid
from priorlens.core import digest, seed_for
from priorlens.matching.losses import coverage_terms
from priorlens.matching.risk_selection import signed_minimum
from priorlens.replay.seeds import seed as lin_seed
from priorlens.matching.paths import build_paths

def cp_seed(model,rep):
    return lin_seed("subsample","gaussian" if model=="gaussian_scale" else "igschool",rep)

def risk_orders(data,model,rep,paths,limit):
    n=len(data["y"]);gaussian=model=="gaussian_scale"
    seed=[20261117,rep,2] if gaussian else seed_for(20261116,"R",rep,scheme="sha256_64_v2")
    rng=np.random.default_rng(seed)
    # Replacements in the published Gaussian run came *after* the original
    # 1000 proposals. Preserve that offset even when checking only two paths.
    ids=rng.integers(n,size=(1000,n+20))
    events=[]
    if gaussian:
        y=np.asarray(data["y"]); tries=np.zeros(1000,int)
        while True:
            bad=np.flatnonzero(y[ids[:,0]]==y[ids[:,1]])
            if not len(bad):break
            tries[bad]+=1
            if tries[bad].max()>limit: raise ValueError("IG bootstrap redraw limit reached")
            events.extend(dict(path=int(i),attempt=int(tries[i]),sample_size=2,reason="identical first two observations")
                          for i in bad if i<paths)
            ids[bad]=rng.integers(n,size=(len(bad),n+20))
    return ids[:paths],events

def _half_t4_logprior(t, scale):
    return t - 2.5*np.log1p(np.exp(2*t)/(4*scale*scale))

def _gaussian_risk_reference(y, scale):
    """The production full-data center uses its own adaptive log-sigma panel."""
    n = len(y)
    a = y.mean()
    s = ((y-a)**2).sum()
    if s <= 0:
        raise ValueError("Gaussian IG risk replay requires nonconstant observed data")
    t = .5*np.log(s/n) + np.linspace(-7., 7., 4097)
    v = np.exp(2*t)
    lp = (-(n-1)*t-.5*s/v-.5*np.log(v+n*625)-.5*n*a*a/(v+n*625)
          + _half_t4_logprior(t, scale))
    w = np.exp(lp-lp.max())
    if w[[0,-1]].max() > 1e-12:
        raise ValueError("Unresolved Gaussian risk reference tails")
    w[[0,-1]] *= .5
    w /= w.sum()
    return (w*(t-np.log(10))).sum()

def _gaussian_raw_risk(rows, ref, scale, epsilon=None):
    """Production trapezoid/MSE order, including the original BLAS block shape."""
    n = rows.shape[1]
    t = np.linspace(-52., 53., 8193)
    v = np.exp(2*t)
    prior = (_half_t4_logprior(t, scale) if epsilon is None else
             -2*epsilon*t-epsilon*np.exp(-2*t))
    squared_error = (t-np.log(10)-ref)**2
    out = np.empty(len(rows))
    for i in range(0,len(rows),16):
        x = rows[i:i+16]
        # A short replay must not change BLAS's matrix-vector kernel merely
        # because we requested fewer than the original 1000 rows.
        width = min(16,1000-i)
        take = len(x)
        if take < width:
            x = np.concatenate((x,np.repeat(x[-1:],width-take,axis=0)))
        a = x.mean(-1,keepdims=True)
        s = ((x-a)**2).sum(-1,keepdims=True)
        lp = -(n-1)*t-.5*s/v-.5*np.log(v+n*625)-.5*n*a**2/(v+n*625)+prior
        w = np.exp(lp-lp.max(1,keepdims=True))
        if not w[:,[0,-1]].max() < 1e-13:
            raise ValueError("Unresolved Gaussian bootstrap risk tails")
        w[:,[0,-1]] *= .5
        out[i:i+take] = (w @ squared_error / w.sum(1))[:take]
    return out

def gaussian_moment(data, info, base, grid, gate):
    """Replay the paper's Gaussian Reimherr quadrature on the accepted prefixes."""
    y = np.asarray(data["y"],dtype=float)
    n, ids, scale = len(y), gate.orders, base["tau_scale"]
    if not hasattr(gate,"ig_risk_baseline"):
        ref = _gaussian_risk_reference(y,scale)
        mean = np.log(2*scale/10)+.5*(special.digamma(.5)-special.digamma(2))
        empty = .25*(special.polygamma(1,.5)+special.polygamma(1,2))+(mean-ref)**2
        varied = [(_gaussian_raw_risk(y[ids[:,:k]],ref,scale) if k else
                   np.full(len(ids),empty)) for k in n+grid]
        gate.ig_risk_baseline = ref,varied
        gate.audit["accepted"] = len(ids)
        gate.audit["risk_engine"] = "gaussian_ig_paper_quadrature"
    ref,varied = gate.ig_risk_baseline
    fixed = _gaussian_raw_risk(y[ids[:,:n]],ref,scale,info["ig_shape"])
    banks = [fixed,*varied]
    loss = abs(fixed.mean()-np.mean(varied,axis=1))
    components = dict(sampling="bootstrap",loss="posterior_mse",target_reference=[ref],
        target_reference_source="baseline_target_posterior_mean",theta_star=None,theta_star_source=None,
        matching="baseline_n_plus_m_vs_informative_n",coupling="nested",aggregation="mean",
        selection="discrete_absolute_gap_min_abs_split_zero")
    return dict(epss=int(signed_minimum(grid,loss)),risk_components=components),banks

def school_bank(model,data,target,base,grid,paths,rep):
    seed=seed_for(20261116,"Jones",rep,scheme="sha256_64_v2")
    # The old stream was path-major over the complete size grid; skipped
    # candidates must still consume their random inputs, but need not be fit.
    bank=build_paths(model,data,target,base,np.arange(21),"source_factorized",paths,np.random.default_rng(seed))
    keep=set(grid);bank.candidates=[c for c in bank.candidates if c["m"] in keep]
    bank.checksum=digest(bank.candidates)
    return bank

def gaussian_cp(provider,data,info,base,k,orders,detail):
    """Central coverages on the native log grid, in retained-prefix order."""
    from priorlens.methods.coverage import _finish
    from priorlens.core import Coordinate, TargetSpec
    native=TargetSpec("log_sigma",(Coordinate("sigma","log"),))
    probs=np.array([.025,.975])
    def prepare(d,p):
        post=provider.fit(d,p)
        if not d["y"]:
            m=post.target(native)
            return m.quantile(probs),m.cdf
        return np.interp(probs,post.F,post.t),lambda x:np.interp(x,post.t,post.F)
    def cross(a,b):
        return (np.diff(a[1](b[0])).item(),np.diff(b[1](a[0])).item())
    full=[prepare(data,p) for p in (base,info)]
    n=len(data["y"]); c=np.empty((2,2,len(orders),len(k)))
    for j,m in enumerate(k):
        if m==0:
            c[:,:,:,j]=np.asarray(cross(*full))[None,:,None]
            continue
        for h,row in enumerate(orders):
            subset=provider.model.subset(data,row[:n-m])
            for arm,p in enumerate((info,base)):
                c[arm,:,h,j]=cross(full[arm],prepare(subset,p))
    a,b=c[:,0],c[:,1]; loss=coverage_terms(a,b)["loss"]
    return _finish(loss,[(loss[i],a[i],b[i]) for i in range(2)],k,len(orders),detail)

def gaussian_jones(data,info,base,coord,grid,paths,rep):
    """Exact Gaussian sufficient-statistic augmentation, not fabricated raw rows."""
    x=np.asarray(data["y"]); n=len(x); xbar=x.mean(); ssx=np.sum((x-xbar)**2)
    u=np.linspace(1e-6,1-1e-6,8000); offsets=np.linspace(-7.,7.,4097)
    def quant(n,mean,ss,p,probs):
        ig=p["tau_kind"]=="ig_variance"
        t=.5*np.log((ss+(2*p["ig_scale"] if ig else 0))/n)+offsets
        v=np.exp(2*t); den=v+n*p["mu_sd"]**2
        a=mean-p["mu_mean"]
        ll=-(n-1)*t-.5*ss/v-.5*np.log(den)-.5*n*a*a/den
        prior=(-2*p["ig_shape"]*t-p["ig_scale"]*np.exp(-2*t) if ig else
               t-(p["tau_df"]+1)/2*np.log1p(v/(p["tau_df"]*p["tau_scale"]**2)))
        w=np.exp(ll+prior-(ll+prior).max())
        if w[[0,-1]].max()>1e-12: raise ValueError("Unresolved IG Jones integration tails")
        # Uniform panels: production cancelled the common width before summation.
        F=cumulative_trapezoid(w,initial=0)
        return np.interp(probs,F/F[-1],t)
    dist=lambda a,b:np.sqrt(np.trapezoid((a-b)**2,u))/coord.scale
    fixed=[quant(n,xbar,ssx,p,u) for p in [info,base]]
    rng=np.random.default_rng([20261117,rep,1])
    sigma=np.exp(quant(n,xbar,ssx,info,rng.random(500))); v=sigma**2
    vmu=info["mu_sd"]**2; den=v+n*vmu
    mu=(v*info["mu_mean"]+n*vmu*xbar)/den+np.sqrt(v*vmu/den)*rng.normal(size=500)
    losses=np.empty((paths,2,len(grid))); losses[:,:,0]=dist(*fixed)
    for k in range(1,int(max(grid))+1):
        for arm,p in enumerate((base,info)):
            ybar=mu+sigma*rng.normal(size=500)/np.sqrt(k)
            within=v*rng.chisquare(k-1,size=500) if k>1 else np.zeros(500)
            if k not in grid:continue
            j=np.searchsorted(grid,k)
            for h in range(paths):
                q=quant(n+k,(n*xbar+k*ybar[h])/(n+k),ssx+within[h]+n*k/(n+k)*(xbar-ybar[h])**2,p,u)
                losses[h,arm,j]=dist(fixed[arm],q)
    curve=[]; selected=[]
    for h,arr in enumerate(losses):
        arm,j=np.unravel_index(arr.argmin(),arr.shape)
        selected.append(dict(path=h,signed_m=int(grid[j])*(1-2*arm),selected_direction=("positive","negative")[arm],selected_loss=arr[arm,j]))
        curve.extend(dict(path=h,direction=d,m=int(k),loss=row[j]) for d,row in zip(("positive","negative"),arr) for j,k in enumerate(grid))
    return dict(epss=np.mean([z["signed_m"] for z in selected])),curve,selected

"""NumPy kernels for grouped logistic likelihoods and damped Newton modes."""
import numpy as np
from scipy.special import expit, gammaln


def _counts(levels, totals, cases):
    x, n, y = (np.asarray(v, dtype=float) for v in (levels, totals, cases))
    if x.ndim != 1 or n.ndim != 2 or y.shape != n.shape or n.shape[1] != x.size:
        raise ValueError("Expected levels (J,) and paired counts (batch,J)")
    return x, n, y


def _priors(batch, locations, scales, dfs):
    loc, scale, df = (np.asarray(v, dtype=float) for v in (locations, scales, dfs))
    for v in (loc, scale):
        if v.ndim != 2 or v.shape[1] != 2 or v.shape[0] not in (1,batch):
            raise ValueError("Prior locations and scales require one or batch rows of two")
    if df.ndim != 1 or df.size not in (1,batch) or np.any(df<=0) or np.any(scale<=0):
        raise ValueError("Expected positive prior scales and degrees of freedom")
    return np.broadcast_to(loc,(batch,2)), np.broadcast_to(scale,(batch,2)), np.broadcast_to(df,(batch,))


def batch_count_loglik(points, levels, totals, cases):
    x,n,y = _counts(levels,totals,cases)
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("Expected points (n_points,2)")
    eta = p[:,0,None] + p[:,1,None]*x
    return y @ eta.T - n @ np.logaddexp(0.,eta).T


def batch_count_logposterior(points, levels, totals, cases, locations, scales, dfs):
    x,n,y = _counts(levels,totals,cases)
    p = np.asarray(points,dtype=float)
    if p.ndim != 3 or p.shape[0] != len(n) or p.shape[2] != 2:
        raise ValueError("Expected points (batch,n_points,2)")
    loc,scale,df = _priors(len(n),locations,scales,dfs)
    result = np.zeros(p.shape[:2])
    # Keep intermediate arrays at batch x points, not batch x points x levels.
    for j,level in enumerate(x):
        eta = p[:,:,0]+level*p[:,:,1]
        result += y[:,j,None]*eta - n[:,j,None]*np.logaddexp(0.,eta)
    log_constant = 2*(gammaln((df+1)/2)-gammaln(df/2))-np.log(df*np.pi)-np.log(scale).sum(axis=1)
    result += log_constant[:,None]
    for j in range(2):
        z = (p[:,:,j]-loc[:,j,None])/scale[:,j,None]
        result -= .5*(df+1)[:,None]*np.log1p(z*z/df[:,None])
    return result


def batch_newton_modes(levels, totals, cases, locations, scales, dfs, starts,
                       max_iterations=60, tolerance=1e-10):
    x,n,y = _counts(levels,totals,cases)
    loc,scale,df = _priors(len(n),locations,scales,dfs)
    modes = np.array(starts,dtype=float,copy=True)
    if modes.shape != (len(n),2):
        raise ValueError("Expected starts (batch,2)")
    hess = np.empty((len(n),2,2))
    ok = np.zeros(len(n),dtype=bool)
    iterations = np.zeros(len(n),dtype=int)
    design = np.column_stack((np.ones_like(x),x))
    for i,b in enumerate(modes):
        a = df[i]*scale[i]**2

        def derivatives(beta):
            prob = expit(design @ beta)
            delta = beta-loc[i]
            den = a+delta**2
            g = (y[i]-n[i]*prob) @ design - (df[i]+1)*delta/den
            H = (design.T*(n[i]*prob*(1-prob))) @ design
            H.flat[::3] += (df[i]+1)*(a-delta**2)/den**2
            return g,H

        def objective(beta):
            eta = design @ beta
            return ((y[i]*eta-n[i]*np.logaddexp(0.,eta)).sum()
                    -.5*(df[i]+1)*np.log1p((beta-loc[i])**2/a).sum())

        for it in range(max_iterations):
            iterations[i] = it+1
            g,H = derivatives(b)
            if max(abs(g)) < tolerance:
                ok[i] = True
                break
            h,d,cross = H[0,0],H[1,1],H[0,1]
            ridge = 0.
            for _ in range(16):
                if min(h,d)+ridge>0 and (h+ridge)*(d+ridge)-cross**2>1e-14:
                    break
                ridge = 1e-8 if not ridge else 10*ridge
            det = (h+ridge)*(d+ridge)-cross**2
            if not np.isfinite(det) or det<=0:
                break
            step = np.array([(d+ridge)*g[0]-cross*g[1],(h+ridge)*g[1]-cross*g[0]])/det
            step *= 10/max(10,np.linalg.norm(step))
            current = objective(b)
            for _ in range(30):
                candidate = b+step
                value = objective(candidate)
                if np.isfinite(value) and value>=current:
                    b[:] = candidate
                    ok[i] = max(abs(step)) < tolerance*(1+max(abs(b)))
                    break
                step *= .5
            else:
                break
            if ok[i]:
                break
        g,hess[i] = derivatives(b)
        ok[i] |= max(abs(g))<1e-7
    return dict(modes=modes, negative_hessians=hess, converged=ok, iterations=iterations)

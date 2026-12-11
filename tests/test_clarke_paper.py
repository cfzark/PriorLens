from itertools import combinations_with_replacement
from pathlib import Path
import runpy
import unittest
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import norm
from priorlens import epss
from priorlens.methods.clarke_exact import EmpiricalSearch
from priorlens.core import Coordinate, TargetSpec
from priorlens.methods.registry import resolve_method, run_method
from priorlens.models.builtin import BuiltinModel


class PaperClarke(unittest.TestCase):
    def test_losses_against_brute_force(self):
        y=[-.5,-.5,1.]; grid=[1,2,4]; p=dict(family="normal",mean=.1,sd=1.6)
        engine=EmpiricalSearch(y,grid,"normal_known")
        for mode in ("full","baseline_only","each_own"):
            got,_=engine.evaluate([p],dict(family="flat"),variant=mode)
            for i,m in enumerate(grid):
                losses=[]
                for ys in combinations_with_replacement(set(y),m):
                    u,s=np.mean(ys),1/np.sqrt(m)
                    lo,hi=norm.interval(.95,loc=u,scale=s)
                    qlo,qhi=norm.interval(.95,loc=p["mean"],scale=p["sd"])
                    if mode=="each_own" and (lo<qlo or hi>qhi):
                        losses.append(np.inf);continue
                    def integrand(t):
                        lp=norm.logpdf(t,u,s)-(np.log(.95) if mode!="full" else 0)
                        lq=norm.logpdf(t,p["mean"],p["sd"])-(np.log(.95) if mode=="each_own" else 0)
                        return np.exp(lp)*(lp-lq)
                    losses.append(quad(integrand,*( (-np.inf,np.inf) if mode=="full" else (lo,hi)))[0])
                self.assertAlmostEqual(got[i,0],min(losses),places=10)

    def test_api_and_manifest(self):
        d=dict(y=[-1,0,1])
        for mode,loss in [("full",0.),("baseline_only",-np.log(.95)),("each_own",0.)]:
            f=epss(d,model="normal_known",method="clarke",clarke_variant=mode,baseline_truncation=False,
                   interest=dict(family="normal",mean=0,sd=1),candidates=[1])
            self.assertEqual(f.status[0],"ok");self.assertAlmostEqual(f.min_kl[0],loss)
        model=BuiltinModel("normal_known")
        val,curve,_,_=run_method(model,model.validate_data(d),dict(family="normal",mean=2,sd=1),
                dict(family="flat"),TargetSpec("mu",(Coordinate("mu"),)),
                resolve_method(dict(preset="clarke_empirical_exact",clarke_variant="each_own")),[1],{},9)
        self.assertEqual(val["clarke_status"],"all_infinite_kl")
        self.assertTrue(np.isposinf(curve[0]["loss"]))
        f=epss(d,model="normal_known",method="clarke",clarke_variant="each_own",location=8,baseline_truncation=False)
        self.assertTrue(np.isnan(f.epss[0]) and np.isposinf(f.min_kl[0]))
        for kwargs in [dict(candidates=[0,1]),dict(clarke_alpha=0),dict(clarke_variant="bad")]:
            with self.assertRaises(ValueError): epss(d,model="normal_known",method="clarke",**kwargs)

    def test_plot_cap_is_not_an_estimate(self):
        fn=runpy.run_path(str(Path(__file__).resolve().parents[1]/"plotting/reproduce_clarke.py"))["display_means"]
        d=pd.DataFrame(dict(variant=["each_own"]*4,status=["ok","ok","all_infinite_kl","no_valid_candidate"],
                            min_kl=[0,1,np.inf,np.nan],epss=[2,8,np.nan,np.nan]))
        r=fn(d,["variant"],8).iloc[0]
        self.assertEqual((r.mean_epss,r.capped_reps,r.included_reps),(6.,1,3))
        self.assertTrue(np.isnan(d.epss[2]))

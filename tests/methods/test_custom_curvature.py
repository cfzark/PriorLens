import json
from pathlib import Path
import unittest

import numpy as np
from scipy.special import expit
from priorlens.core import Coordinate, TargetSpec
from priorlens import epss
from priorlens.methods.curvature import predictive_curve

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT/"examples/advanced/curvature.yaml"


class CustomCurvature(unittest.TestCase):
    def test_high_dimensional_block_is_not_marginal_curvature(self):
        from priorlens.methods.curvature import run_manifest
        class Correlated:
            variables=["a","b","c"]
            dimension=3
            curvature_design_fields=()
            def validate_prior(self,p): pass
            def prior_mean(self,p): return np.zeros(3)
            def draw_prior(self,p,rng): return rng.multivariate_normal(np.zeros(3),p["V"])
            def simulate(self,t,m,rng,design): return {"y":rng.normal(t[0],1,m)}
            def subset(self,d,ix): return {"y":np.asarray(d["y"])[ix]}
            def logprior(self,x,p): return -.5*((x@np.linalg.inv(p["V"]))*x).sum(axis=1)
            def loglik(self,x,d):return -.5*((x[:,:1]-d["y"])**2).sum(axis=1)
        V=np.array([[1,.8,0],[.8,1,0],[0,0,1]])
        target=TargetSpec("a",(Coordinate("a"),))
        m=Correlated()
        result,rows,_=run_manifest(m,{"y":[0]},dict(V=V),None,target,
            dict(preset="morita_curvature_v2",epsilon_prior=dict(V=100*V)),np.arange(5),None,11)
        self.assertEqual(result["epss"],3)
        self.assertAlmostEqual(rows[0]["prior_curvature"],1/(1-.8**2))  # marginal curvature would be 1

    def test_normal_curve_against_closed_form(self):
        folder = ROOT/"tests/fixtures/custom_1d"
        opts = dict(model="user_normal", stan=folder/"model.stan", adapter=folder/"adapter.py",
                    method="curvature", target="mu", field="mean", location=[0,1], step=1,
                    interest=dict(family="normal", mean=0, sd=np.sqrt(.2)),
                    epsilon_prior=dict(family="normal", mean=0, sd=np.sqrt(2000)), epsilon_field="mean",
                    candidates=[0,2,4,6,8], reps=4)
        result = epss(dict(y=[1,2]), **opts)
        np.testing.assert_allclose(result.epss, 4.9995, atol=1e-7)
        for cell in result.attrs["settings"]["curvature"]["cells"]:
            self.assertEqual(cell["scope"], "whole")
            for row in cell["curve"]:
                self.assertAlmostEqual(row["information"], .0005+row["m"], places=7)
                self.assertAlmostEqual(row["loss"], abs(4.9995-row["m"]), places=7)
        np.testing.assert_array_equal(epss(dict(y=[-55,13]),**opts).epss,result.epss)

    def test_joint_block_and_errors(self):
        # Fixed x makes the entire expected information curve deterministic.
        d = dict(x=[3.,3.],y=[0.,1.])
        block = epss(d,config=REG,reps=3)
        joint = epss(d,config=REG,reps=3,target=["beta0","beta1"])
        self.assertAlmostEqual(block.epss[0], .9999/9, places=7)
        self.assertAlmostEqual(joint.epss[0], 1.25*.9999/10, places=7)
        self.assertEqual(joint.attrs["settings"]["curvature"]["cells"][0]["scope"], "whole")
        with self.assertRaisesRegex(ValueError,"epsilon_prior"):
            epss(d,config=REG,epsilon_prior=None)
        with self.assertRaisesRegex(ValueError,"same finite full prior mean"):
            epss(d,config=REG,location=3,epsilon_field=None)
        with self.assertRaisesRegex(ValueError,"natural or linearly scaled"):
            epss(d,config=REG,target=dict(id="log_slope",coordinates=[dict(variable="beta1",transform="log")]))
        self.assertFalse(epss(d,config=REG,candidates=[0]).match_bracketed[0])

    def test_logistic_generic_trace_against_lupus_preset(self):
        class Logistic:
            dimension, variables, curvature_design_fields = 2, ["beta0","beta1"], ("x",)
            def validate_prior(self,p): pass
            def prior_mean(self,p): return p["loc"]
            def draw_prior(self,p,rng): return p["loc"] + rng.standard_t(7,2)*p["scale"]
            def logprior(self,t,p):
                return -4*np.log1p(((t-p["loc"])/p["scale"])**2/7).sum(axis=1)
            def simulate(self,t,m,rng,design):
                assert "y" not in design
                x = np.resize(design["x"],m)
                return dict(x=x,y=rng.binomial(1, expit(t[0]+t[1]*x)))
            def subset(self,d,ix): return {k:v[ix] for k,v in d.items()}
            def loglik(self,t,d):
                eta=t[:,:1]+t[:,1:]*d["x"]
                return (d["y"]*eta-np.logaddexp(0.,eta)).sum(axis=1)
        data=json.loads((ROOT/"examples/preset/lupus.json").read_text())
        target=TargetSpec("slope",(Coordinate("beta1"),))
        for b in (3,11):
            p=dict(loc=np.array([0.,b]),scale=np.array([10.,2.5]))
            weak=dict(p,scale=100*p["scale"])
            # Each positive candidate has exact copies of the observed design.
            res=predictive_curve(Logistic(),data,p,weak,target,np.array([0,55,110]),3,8)
            exact=epss(data,model="lupus_logistic",method="curvature",location=b)
            self.assertAlmostEqual(res["epss"], exact.epss[0], places=5)

    def test_outcome_dependent_information_and_sampling_law(self):
        class Count:
            dimension, variables, curvature_design_fields = 1, ["rate"], ()
            def prior_mean(self,p): return np.array([p["shape"]/p["rate"]])
            def validate_prior(self,p): pass
            def draw_prior(self,p,rng): return np.array([rng.gamma(p["shape"],1/p["rate"])])
            def simulate(self,t,m,rng,design): return dict(y=rng.poisson(t[0],m))
            def subset(self,d,ix): return dict(y=d["y"][ix])
            def loglik(self,t,d): return np.sum(d["y"])*np.log(t[:,0])-len(d["y"])*t[:,0]
            def logprior(self,t,p): return (p["shape"]-1)*np.log(t[:,0])-p["rate"]*t[:,0]
        p, weak = dict(shape=4,rate=2), dict(shape=.4,rate=.2)
        res=predictive_curve(Count(),dict(y=[0]),p,weak,TargetSpec("r",(Coordinate("rate"),)),
                             np.array([0,1,4]),8,19)
        rng=np.random.default_rng(19)
        counts=np.array([rng.poisson(rng.gamma(4,.5),4) for _ in range(8)])
        for row in res["diagnostics"]["curve"]:
            values=(-.6+counts[:,:row["m"]].sum(axis=1))/4
            self.assertAlmostEqual(row["information"],values.mean(),places=7)
            self.assertAlmostEqual(row["mcse"],values.std(ddof=1)/np.sqrt(8),places=7)

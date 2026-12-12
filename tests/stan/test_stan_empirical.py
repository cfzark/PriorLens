"""Bridge API contract and analytical regression oracles; compilation is an optional test."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import importlib.util
import os
import sys
import tempfile
import unittest
import numpy as np
from priorlens import epss
from priorlens.core import UncertifiedMoment

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/"examples/easy/regression/stan.yaml"


class RegressionKernel:
    predictions=[]
    def __init__(self,lib,data,seed):
        self.data=data
        self.x=np.vander(np.asarray(data["x"],float),len(data["prior_loc"]),increasing=True)
        prec=np.diag(1/np.array(data["prior_sd"],float)**2)
        self.h=self.x.T@self.x+prec
        self.b=self.x.T@data["y"]+prec@data["prior_loc"]
    def param_names(self,include_tp=False,include_gq=False):
        return [f"beta.{j+1}" for j in range(self.x.shape[1])]+([f"y_rep.{i+1}" for i in range(len(self.x))] if include_gq else [])
    def log_density(self,z,**kw): return self.b@z-z@self.h@z/2
    def log_density_gradient(self,z,**kw): return self.log_density(z),self.b-self.h@z
    def log_density_hessian(self,z,**kw): return (*self.log_density_gradient(z),-self.h)
    def param_unc_num(self):return self.x.shape[1]
    def new_rng(self,seed): return np.random.default_rng(seed)
    def param_unconstrain(self,x): return x
    def param_constrain(self,z,include_gq=False,rng=None,**kw):
        if not include_gq:return z
        self.predictions.append(self.data)
        return np.r_[z,rng.normal(self.x@z,1.)]


class EmpiricalStan(unittest.TestCase):
    def setUp(self):
        RegressionKernel.predictions=[]
        self.bridge=patch.dict(sys.modules,bridgestan=SimpleNamespace(
            StanModel=RegressionKernel,compile_model=lambda path:"testlib"))
        self.bridge.start()
        self.addCleanup(self.bridge.stop)

    def test_lin_and_jones_share_rows_not_responses(self):
        d=dict(y=[14.,21.,35.,42.],x=[1.,2.,3.,4.],z=[-2.,-4.,-6.,-8.],sigma=1)
        f=epss(d,config=CONFIG,method=["lin","wasserstein"],lin_estimator="knn",stan_finite_moments=2,
               row_fields=["y","x","z"],reps=1,posterior_draws=200,candidates=[0,1])
        self.assertTrue(np.isfinite(f.epss).all())
        self.assertEqual(sorted(x["N"] for x in RegressionKernel.predictions),[1,1,7])
        for row in RegressionKernel.predictions:
            np.testing.assert_array_equal(row["z"],-2*np.array(row["x"]))
            self.assertEqual(row["y"],[0]*row["N"])
        with self.assertRaisesRegex(UncertifiedMoment,"stan_finite_moments"):
            epss(config=CONFIG,method="wasserstein",reps=1,candidates=[0])
        with self.assertRaisesRegex(ValueError,"generated quantities"):
            epss(config=CONFIG,method="lin",lin_estimator="knn",stan_response="missing",reps=1)

    def test_curvature_user_epsilon_fixed_nuisance(self):
        with tempfile.TemporaryDirectory() as tmp:
            weak=Path(tmp)/"weak.yaml"
            # file supplied by the user (not generated with the target variance)
            weak.write_text("prior_loc: [0,1]\nprior_sd: [200,100]\n")
            frame=epss(dict(y=[1.,2.],x=[3.,3.],sigma=1.),config=CONFIG,
                       method="curvature",stan_prior_mean_field="prior_loc",
                       epsilon_prior=weak,candidates=[0,1,2],reps=2)
        cell=frame.attrs["settings"]["curvature"]["cells"][0]
        self.assertEqual(cell["scope"],"block")
        self.assertEqual(cell["evaluation_point"],[0,1])
        np.testing.assert_allclose(frame.epss,[.9999/9],atol=1e-7)
        with self.assertRaisesRegex(ValueError,"epsilon_prior"):
            epss(config=CONFIG,method="curvature")

    def test_clarke_full_uses_prior_and_row_multisets(self):
        kw=dict(config=CONFIG,method="clarke",clarke_estimator="knn",posterior_draws=400,
                candidates=[1,2],reps=1)
        with self.assertRaisesRegex(ValueError,"5 baseline fits"):
            epss(dict(x=[-1,1],y=[-.5,.5],sigma=1),**kw,clarke_max_fits=4)
        with self.assertWarnsRegex(UserWarning,"5 baseline fits"):
            f=epss(dict(x=[-1,1],y=[-.5,.5],sigma=1),**kw)
        self.assertEqual(f.attrs["settings"]["stan_fit_diagnostics"]["fits"],6)
        self.assertEqual(len(f.best_indices[0]),f.epss[0])
        self.assertEqual(RegressionKernel.predictions,[])
        self.assertEqual(f.attrs["settings"]["clarke"]["clarke_max_fits"],5000)

    def test_clarke_default_budget_boundary_without_fitting(self):
        from priorlens.methods.clarke_exact import knn_workload
        with self.assertWarnsRegex(UserWarning,"5000 baseline fits"):
            self.assertEqual(knn_workload(10,[1],500,5000),10)
        with self.assertRaisesRegex(ValueError,"5001 baseline fits"):
            knn_workload(5001,[1],1,5000)

    def test_nuts_cp_uses_cmdstan_only_and_fails_closed(self):
        from priorlens.core import NumericalFailure
        names=["beta[1]","beta[2]"]
        draws=np.random.default_rng(105).normal(size=(500,2))
        ok=dict(converged=True,engine="stan_nuts",rhat=1.003,ess_bulk=470.,
                ess_tail=412.,divergences=0,max_treedepth_hits=1)
        def fit(diag):
            return draws,np.full(len(draws),1/len(draws)),names,diag,{}
        with patch.dict(sys.modules,cmdstanpy=SimpleNamespace(CmdStanModel=lambda **kw:object()),bridgestan=None), \
                patch("priorlens.inference.stan_rows._nuts_draws",return_value=fit(ok)) as sample:
            f=epss(config=CONFIG,stan_backend="nuts",nuts_options={"sampling":600},reps=1,candidates=[0])
            s=f.attrs["settings"]
            self.assertEqual(f.epss.tolist(),[0])
            self.assertEqual(s["inference"]["sampling"],600)
            self.assertEqual(s["inference"]["backend"],"cmdstan_nuts")
            self.assertNotIn("sobol_power",s)
            self.assertEqual(s["stan_fit_diagnostics"]["fits"],sample.call_count)
            sample.return_value=fit(dict(ok,converged=False,divergences=1))
            with self.assertRaisesRegex(NumericalFailure,"NUTS failed diagnostics"):
                epss(config=CONFIG,stan_backend="nuts",candidates=[0],reps=1)

    def test_backend_validation_and_is_audit(self):
        for kw in (dict(stan_backend="nuts",sobol_power=12),dict(nuts_options={}),
                   dict(stan_backend="nuts",nuts_options=dict(chains=1)),
                   dict(stan_backend="nuts",nuts_options=dict(unused=1))):
            with self.assertRaises(ValueError):
                epss(config=CONFIG,**kw)
        f=epss(config=CONFIG,sobol_power=13,reps=1,candidates=[0])
        self.assertEqual(f.attrs["settings"]["inference"]["sobol_power"],13)

    def test_joint_three_of_four_all_methods(self):
        # Analytic Gaussian Bridge API double, with a fourth coefficient as nuisance.
        g=dict(moment=[0,1],wasserstein=[0,1],coverage=[0,1],lin=[0,1],clarke=[1],curvature=[0,1])
        prior=dict(prior_loc=[0.]*4,prior_sd=[1.]*4)
        weak=dict(prior_loc=[0.]*4,prior_sd=[10.]*4)
        kw=dict(config=CONFIG.with_name("joint3.yaml"),interest=prior,baseline=weak,
                location=0,reps=2,posterior_draws=320,stan_finite_moments=2)
        with self.assertWarnsRegex(UserWarning,"High-dimensional joint target"):
            f=epss(**kw,method=list(g),epsilon_prior=weak,stan_prior_mean_field="prior_loc",
                   candidates=g,projections=16)
        self.assertEqual(len(f),len(g))
        self.assertTrue(np.isfinite(f.epss).all())
        audit=f.attrs["settings"]
        self.assertEqual(audit["curvature"]["cells"][0]["scope"],"block")
        self.assertEqual(audit["knn"]["lin_estimator"],"knn")
        self.assertEqual(audit["knn"]["clarke_estimator"],"knn")
        with self.assertWarnsRegex(UserWarning,"High-dimensional joint target"):
            other=epss(**kw,method=["moment","coverage"],moment_style="wiesenfarth",
                       cp_region="knn_hdr",candidates=[0,1])
        self.assertTrue(np.isfinite(other.epss).all())


@unittest.skipUnless(importlib.util.find_spec("bridgestan") and os.getenv("BRIDGESTAN"),"needs configured BridgeStan")
class CompiledPrediction(unittest.TestCase):
    def test_joint_three_actual_stan(self):
        with self.assertWarnsRegex(UserWarning,"High-dimensional joint target"):
            f=epss(config=CONFIG.with_name("joint3.yaml"),method=["coverage","wasserstein"],
                   reps=1,stan_finite_moments=2)
        self.assertTrue(np.isfinite(f.epss).all())

    def test_predict_and_clarke(self):
        f=epss(config=CONFIG,method=["lin","clarke"],lin_estimator="knn",clarke_estimator="knn",
               candidates=dict(lin=[0],clarke=[1]),reps=1,posterior_draws=200)
        self.assertEqual(f.epss.tolist(),[0.,1.])

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from priorlens import epss, run
from priorlens.presets import locations, MODELS
from priorlens.models.builtin import BuiltinModel

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"examples/preset/gaussian.json"
GENERAL = ROOT/"examples/general"
ADVANCED = ROOT/"examples/advanced"


class EasyTests(unittest.TestCase):
    def test_yaml_accepts_inline_data_and_relative_paths(self):
        import yaml
        from pandas.testing import assert_frame_equal

        data = {"y": [1, 2, 3]}
        options = dict(model="normal_known", candidates=[0, 1], reps=3, seed=42)
        expected = epss(data, **options).drop(columns="cpu_seconds")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "analysis.yaml"
            (path.parent / "data.json").write_text(json.dumps(data), encoding="utf-8")
            for source in (data, "data.json"):
                path.write_text(yaml.safe_dump(dict(options, data=source)), encoding="utf-8")
                with self.subTest(source=source):
                    assert_frame_equal(epss(config=path).drop(columns="cpu_seconds"), expected)
                    assert_frame_equal(run(path).drop(columns="cpu_seconds"), expected)

    def test_lupus_is18_warning_is_not_a_hard_gate_waiver(self):
        from priorlens.inference.provider import importance_posterior, weight_diagnostics
        from priorlens.core import NumericalFailure
        model=BuiltinModel("lupus_logistic")
        d=json.loads((ROOT/"examples/preset/lupus.json").read_text())
        p=MODELS["lupus_logistic"][2]
        settings=dict(grouped_logistic_is18=True,sobol_power=18,sobol_max_power=18)
        reference=importance_posterior(model,d,p,settings,314)
        self.assertEqual(reference.points.shape,(2**18,2))
        # Reference values from the independent Section 5.4 diagnostic fitter.
        np.testing.assert_allclose(reference.weights@reference.points,[-.90464301,3.03581324],atol=1e-7,rtol=0)
        for hard in (False,True):
            def warned(*a,**kw):
                weights,acc=weight_diagnostics(*a,**kw)
                acc.update(pareto_k=.8,converged=False)
                if hard: acc["relative_ess"]=.01
                return weights,acc
            with patch("priorlens.inference.provider.weight_diagnostics",warned):
                if hard:
                    with self.assertRaises(NumericalFailure): importance_posterior(model,d,p,settings,314)
                else:
                    post=importance_posterior(model,d,p,settings,314)
                    self.assertTrue(post.accuracy["k_warning"])
                    self.assertFalse(post.accuracy["converged"])
                    np.testing.assert_array_equal(post.weights,reference.weights)

    def test_morita_figure_configs_and_default(self):
        configs = ROOT/"tests/fixtures"
        gauss = epss(config=configs/"curvature_gaussian.yaml")
        self.assertEqual(len(gauss),201)
        np.testing.assert_allclose(gauss.epss,4.999999,rtol=0,atol=1e-12)
        self.assertEqual(gauss.attrs["settings"]["curvature"]["epsilon_c"],5e6)
        poisson = epss(config=configs/"curvature_poisson.yaml")
        np.testing.assert_allclose(poisson.location,np.linspace(.1,5,31))
        np.testing.assert_allclose(poisson.epss,poisson.location*(1-1e-6),rtol=0,atol=1e-12)
        default = epss(DATA,model="normal_known",method="curvature")
        self.assertAlmostEqual(default.epss[0],4.9995)
        self.assertEqual(default.rule[0],"pre_data_curvature_c10000")
        override = epss(config=configs/"curvature_gaussian.yaml",location=0,step=None,epsilon_c=2)
        self.assertAlmostEqual(override.epss[0],2.5)

    def test_epsilon_c_validation(self):
        for invalid in (1,0,-2,True,np.nan,np.inf,"bad",{}):
            with self.subTest(invalid=invalid),self.assertRaisesRegex(ValueError,"epsilon_c"):
                epss(DATA,model="normal_known",method="curvature",epsilon_c=invalid)
        with self.assertRaisesRegex(ValueError,"epsilon_c"):
            epss(DATA,model="normal_known",method="coverage",epsilon_c=5)
        with self.assertRaisesRegex(ValueError,"epsilon_c"):
            epss(config=ADVANCED/"curvature.yaml",epsilon_c=5)

    def test_cli_multiple_methods(self):
        from priorlens.cli import main
        from io import StringIO
        import contextlib
        for flags in (['--method','coverage','moment'], ['--method','coverage','--method','moment']):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)/'run'
                argv = ['priorlens','epss',*flags,str(DATA),'--model','normal_known',
                        '--location','0','--reps','2','--output',str(out)]
                with patch.object(sys,'argv',argv), contextlib.redirect_stdout(StringIO()):
                    main()
                self.assertEqual(json.loads((out/'settings.json').read_text())['methods'],['coverage','moment'])
                self.assertEqual(len((out/'epss.csv').read_text().splitlines()),3)

    def test_grid(self):
        self.assertEqual(len(locations([-2,2])),101)
        self.assertEqual(locations([0,.3],.2),[0,.2,.3])
        self.assertEqual(locations(.1),[.1])
        for bounds,step in [([1,0],None),([1,2],0),(float("nan"),None)]:
            with self.assertRaises(ValueError): locations(bounds,step)

    def test_logistic_curvature(self):
        d=json.loads((ROOT/"examples/preset/lupus.json").read_text())
        run=lambda:epss(d,model="lupus_logistic",method="curvature",location=[3,11],step=8)
        r=run()
        np.testing.assert_allclose(r.epss,[6.881168,90.237846],atol=1e-5)
        d["y"]=[0]*len(d["y"])
        np.testing.assert_array_equal(r.epss,run().epss)

    def test_methods_and_grid_contract(self):
        for model,path in [("normal_known",DATA),("nig",ROOT/"examples/preset/midge.json"),
                           ("eight_schools",ROOT/"examples/preset/eight_schools.json"),
                           ("lupus_logistic",ROOT/"examples/preset/lupus.json")]:
            frame=epss(path,model=model,method=["coverage","wasserstein","moment"],reps=1,candidates=[0,1])
            self.assertTrue(np.isfinite(frame.epss).all())
            self.assertEqual(len(frame),3)
            self.assertIn("median" if model=="lupus_logistic" else "mean",frame.rule.iloc[-1])
            if model=="lupus_logistic":
                settings=frame.attrs["settings"]
                self.assertEqual(settings["inference"]["sobol_power"],18)
                self.assertEqual(settings["inference"]["sobol_max_power"],18)
                self.assertEqual([c["method"] for c in settings["lupus_is18_cells"]],
                                 ["coverage","wasserstein","moment"])
                self.assertTrue(all(c["n_fits"]>0 for c in settings["lupus_is18_cells"]))
        w=epss(DATA,model="normal_known",method="moment",moment_style="wiesenfarth",reps=2)
        self.assertIn("wiesenfarth",w.rule[0])
        for bad in [dict(method="unknown"),dict(candidates=[0,9]),dict(moment_style="wiesenfarth")]:
            with self.assertRaises(ValueError): epss(DATA,model="normal_known",**bad)

    def test_cli_and_adapter_example(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"estimate"
            cli=subprocess.run([sys.executable,"-m","priorlens","epss","--config",str(ADVANCED/"adapter.yaml"),
                            "--output",str(out)],capture_output=True,text=True,check=True)
            self.assertIn("Coverage-based matching",cli.stdout)
            self.assertEqual(json.loads((out/"settings.json").read_text())["locations"],[1.0])
            self.assertTrue((out/"epss.csv").exists())
            with self.assertRaises(FileExistsError): epss(config=ADVANCED/"adapter.yaml",output=out)

    def test_failure_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"bad"
            with self.assertRaises(ValueError):
                epss({"y":[0,0,0]},model="nig",candidates=[0,1],output=out)
            self.assertTrue((out/"failure.json").exists())
            self.assertFalse((out/"epss.csv").exists())

    def test_stan_row_contract_and_weighted_fit(self):
        # Exercise the Stan interface without claiming to compile the file.
        # Gaussian regression supplies the exact unconstrained kernel here.
        seen=[]
        class GaussianKernel:
            def __init__(self, lib, data, seed):
                seen.append(data)
                x=np.column_stack([np.ones(data["N"]),data["x"]])
                prec=np.diag(1/np.asarray(data["prior_sd"])**2)
                self.h=x.T@x+prec
                self.b=x.T@data["y"]+prec@data["prior_loc"]
            def param_names(self,**k): return ["beta.1","beta.2"]
            def param_unc_num(self): return 2
            def param_constrain(self,z,**k): return z
            def log_density(self,z,**k): return self.b@z-z@self.h@z/2
            def log_density_gradient(self,z,**k): return self.log_density(z),self.b-self.h@z
            def log_density_hessian(self,z,**k): return (*self.log_density_gradient(z),-self.h)
        fake=SimpleNamespace(compile_model=lambda path:"lib",StanModel=GaussianKernel)
        with patch.dict(sys.modules,bridgestan=fake):
            r=epss(config=GENERAL/"linear.yaml")
        self.assertTrue(np.isfinite(r.epss[0]))
        self.assertEqual({d["N"] for d in seen},{5,6})
        diagnostics=r.attrs["settings"]["stan_fit_diagnostics"]
        self.assertEqual(diagnostics["posterior_propriety"],"not verified")
        self.assertEqual(diagnostics["fits"],len(seen))
        self.assertGreater(diagnostics["min_importance_ess"],0)
        self.assertTrue(all(d["N"]==len(d["x"])==len(d["y"]) and d["sigma"]==1 for d in seen))

    def test_joint_nig_auto_moment_domain(self):
        r=epss(ROOT/"examples/preset/midge.json", model="nig", method="moment",
               target=["mu","sigma2"], reps=1)
        n=len(json.loads((ROOT/"examples/preset/midge.json").read_text())["y"])
        self.assertEqual(n+min(r.attrs["settings"]["candidates"]["moment"]),6)

    @unittest.skipUnless(importlib.util.find_spec("bridgestan") and os.getenv("BRIDGESTAN"),
                         "requires configured BridgeStan toolchain")
    def test_compiled_custom_stan(self):
        x=epss(config=GENERAL/"linear.yaml")
        self.assertLessEqual(abs(x.epss[0]),1)
        self.assertGreaterEqual(x.mean_min_loss[0],0)

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import yaml
from priorlens import epss
from priorlens.inference.count_provider import CountProvider
from priorlens.presets import MODELS
from priorlens.models.builtin import BuiltinModel

ROOT=Path(__file__).resolve().parents[1]

class ProductionInputs(unittest.TestCase):
    def test_paper_points_and_restricted_grid(self):
        data={"y":[1.6,1.7,1.8,1.9,2.,1.75,1.66,1.92,1.83]}
        target={"id":"joint_variance","coordinates":[{"variable":"mu","scale":.1},{"variable":"sigma2","scale":.01}]}
        def run(root,name,method,grid,**extra):
            dest=root/name
            f=epss(data,model="nig",target=target,method=method,location=1.9,reps=2,
                   paper_rep=-1,candidates=grid,details="candidates",output=dest,**extra)
            return f.attrs["settings"],pd.read_csv(dest/"candidates.csv.gz",float_precision="round_trip")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            audit,ref=run(root,"default","wasserstein",[0,1])
            self.assertEqual((audit["paper_rep"],audit["posterior_draws"],audit["seed_scheme"]),(-1,4096,"sha256_64_v2"))
            _,same=run(root,"explicit","wasserstein",[0,1],posterior_draws=4096)
            np.testing.assert_array_equal(ref.discrepancy,same.discrepancy)
            _,short=run(root,"changed","wasserstein",[0,1],posterior_draws=128)
            self.assertFalse(np.array_equal(ref.discrepancy,short.discrepancy))
            _,a=run(root,"risk1","moment",[-3,0,1,20])
            _,b=run(root,"risk2","moment",[0,1])
            np.testing.assert_array_equal(a[a.m.isin([0,1])].candidate_risk,b.candidate_risk)
        for opts in (dict(posterior_draws=0),dict(posterior_draws=True),dict(paper_rep=0,seed=123)):
            with self.assertRaises(ValueError):
                epss(data,model="nig",method="coverage",**opts)

    def test_budgets_grids_and_config_override(self):
        data={"y":[0.,1.,.2,-.4]}
        methods=["coverage","wasserstein","moment"]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"data.json").write_text(json.dumps(data))
            config=root/"job.yaml"
            config.write_text(yaml.safe_dump(dict(data="data.json",model="normal_known",
                method=methods,reps=[2,3,4],location=[0,1],step=.1,candidates=[0,1])))
            f=epss(config=config,location_grid=[1.,-.3],output=root/"a",details="candidates")
            audit=f.attrs["settings"]
            self.assertEqual(audit["reps_by_method"],dict(zip(methods,[2,3,4])))
            self.assertEqual(audit["locations"],[1.,-.3])
            rows=pd.read_csv(root/"a"/"candidates.csv.gz")
            for key,k in audit["reps_by_method"].items():
                self.assertTrue((rows[rows.method==key].groupby("location").path.nunique()==k).all())
                s=epss(data,model="normal_known",method=key,location_grid=[1.,-.3],reps=k,candidates=[0,1])
                np.testing.assert_array_equal(s.epss,f[f.method==s.method[0]].epss)
            f2=epss(config=config,location_grid=[1.,-.3],workers=2)
            np.testing.assert_array_equal(f2.epss,f.epss)
        for opts in [dict(reps=[1,2]),dict(reps=[True,1,2]),dict(location_grid=[1,1]),
                     dict(location_grid=[1,2],step=.3),dict(location_grid=[1,2],location=0)]:
            with self.assertRaises(ValueError):
                epss(data,model="normal_known",method=methods,**opts)

    def test_ig_endpoints_and_all_methods(self):
        for model,data,n in [("gaussian_scale",{"y":[.1,-.12,.05]},3),
                             ("eight_schools",ROOT/"examples/eight_schools/data.json",8)]:
            kw=dict(model=model,method=["coverage","wasserstein","moment"],location_grid=[1.,1e-5],
                reps=[2,1,2],interest={"family":"ig_epsilon"},baseline={"family":"half_t","df":4,"scale":25},
                candidates={"coverage":[0,n],"wasserstein":[0,1],"moment":[-n,0,1]})
            f=epss(data,**kw)
            self.assertTrue(np.isfinite(f.epss).all())
            priors=f.attrs["settings"]["resolved_interests"]
            self.assertEqual([(p["ig_shape"],p["ig_scale"]) for p in priors],[(1.,1.),(1e-5,1e-5)])
            with self.assertRaises(ValueError): epss(data,**dict(kw,location_grid=[0.]))

    def test_count_is_reuse_preserves_canonical_fit(self):
        model=BuiltinModel("lupus_logistic")
        d=model.validate_data(json.loads((ROOT/"examples/lupus/data.json").read_text()))
        p=MODELS["lupus_logistic"][2]; rev=model.subset(d,np.arange(len(d["y"]))[::-1])
        settings=dict(backend="importance",sobol_power=18,sobol_max_power=18,lupus_paper_is18=True)
        provider=CountProvider(model,settings,321)
        a=provider.fit(d,p,12); b=provider.fit(rev,p,13)
        self.assertIs(a,b)
        self.assertEqual((len(provider.accuracy),provider.hits),(1,1))
        fresh=CountProvider(model,settings,321).fit(rev,p,14)
        np.testing.assert_array_equal(b.weights,fresh.weights)
        np.testing.assert_array_equal(b.points,fresh.points)

    def test_gaussian_risk_replay_is_opt_in(self):
        data = {"y":(.1*np.random.default_rng(321).normal(size=20)).tolist()}
        kw = dict(model="gaussian_scale",method="moment",location_grid=[1.,1.e-5],
            interest={"family":"ig_epsilon"},baseline=dict(family="half_t",df=4,scale=25),
            candidates=[-20,-19,0,20],reps=3)
        replay = epss(data,**kw,ig_paper_rep=0).attrs["settings"]
        gate = replay["path_admissibility"]["moment"]
        self.assertEqual((gate["risk_engine"],gate["accepted"]),("gaussian_ig_paper_quadrature",3))
        self.assertAlmostEqual(replay["moment"]["target_reference"][0],-4.846233690731603,places=13)
        for extra in ({},{"ig_paper_rep":0,"reference":-3.}):
            audit = epss(data,**kw,**extra).attrs["settings"]
            self.assertNotIn("risk_engine",audit["path_admissibility"]["moment"])
            if "reference" in extra:
                self.assertEqual(audit["moment"]["target_reference"],[-3.])

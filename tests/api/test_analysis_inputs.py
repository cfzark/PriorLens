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

ROOT=Path(__file__).resolve().parents[2]

class ProductionInputs(unittest.TestCase):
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
                             ("eight_schools",ROOT/"examples/preset/eight_schools.json",8)]:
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
        d=model.validate_data(json.loads((ROOT/"examples/preset/lupus.json").read_text()))
        p=MODELS["lupus_logistic"][2]; rev=model.subset(d,np.arange(len(d["y"]))[::-1])
        settings=dict(backend="importance",sobol_power=18,sobol_max_power=18,grouped_logistic_is18=True)
        provider=CountProvider(model,settings,321)
        a=provider.fit(d,p,12); b=provider.fit(rev,p,13)
        self.assertIs(a,b)
        self.assertEqual((len(provider.accuracy),provider.hits),(1,1))
        fresh=CountProvider(model,settings,321).fit(rev,p,14)
        np.testing.assert_array_equal(b.weights,fresh.weights)
        np.testing.assert_array_equal(b.points,fresh.points)

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from priorlens import epss, InadmissiblePosterior, NumericalFailure
from priorlens.methods.coverage import exact_terms
from priorlens.matching.path_policy import PathPolicy
from priorlens.core import UndefinedMoment
from priorlens.inference.provider import load_adapter
from priorlens.matching.risk_components import RiskSampler

ROOT = Path(__file__).resolve().parents[2]


class PolicyTests(unittest.TestCase):
    def test_midge_redraw_and_fail_fast(self):
        opts = dict(data={"y":[1.,1.,1.,2.,1.]},model="nig",method="coverage",
                    candidates=[0,1,3],location=[1.,2.],step=1,reps=12,seed=42)
        f = epss(**opts,invalid_path_policy="redraw_whole_path")
        a = f.attrs["settings"]["path_admissibility"]["coverage"]
        rejected = []
        rng = np.random.default_rng(42)
        for path in range(12):
            while 3 not in rng.permutation(5)[:2]:
                rejected.append(path)
        self.assertTrue(rejected)
        self.assertEqual([r["path"] for r in a["rejections"]],rejected)
        self.assertEqual(a["accepted"],12)  # not twice this for two locations
        with tempfile.TemporaryDirectory() as d:
            for policy in ("error","redraw_whole_path"):
                out = Path(d)/policy
                with self.assertRaises(InadmissiblePosterior):
                    epss(**opts,invalid_path_policy=policy,max_path_redraws=0,output=out)
                failure = json.loads((out/"failure.json").read_text())
                self.assertEqual(failure["context"]["path"],rejected[0])
                self.assertEqual(failure["settings"]["path_admissibility"]["coverage"]["rejected"],1)

    def test_risk_legacy_matches_explicit_and_static_bounds(self):
        opts = dict(data={"y":[1.,1.,1.,1.,1.,1.,1.,1.,2.]},model="nig",method="moment",
                    candidates=[-3,0,20],location=[1.,2.],step=1,reps=16)
        f = epss(**opts)
        g = epss(**opts,invalid_path_policy="redraw_whole_path")
        np.testing.assert_array_equal(f.epss,g.epss)
        self.assertEqual(f.attrs["settings"]["path_admissibility"],g.attrs["settings"]["path_admissibility"])
        a = f.attrs["settings"]["path_admissibility"]["moment"]
        self.assertEqual(a["accepted"],16)
        self.assertGreater(a["rejected"],0)
        with self.assertRaises(UndefinedMoment):
            epss(**dict(opts,candidates=[-7,0]),invalid_path_policy="redraw_whole_path")
        with self.assertRaisesRegex(ValueError,"negative data size"):
            epss(**dict(opts,candidates=[-10,0]))

    def test_empty_proper_and_improper(self):
        base = dict(data={"y":[2.,4.]},model="normal_known",candidates=[0,2],reps=2)
        with self.assertRaises(InadmissiblePosterior):
            epss(**base,invalid_path_policy="redraw_whole_path",baseline_truncation=False)
        with patch("priorlens.methods.coverage.exact_terms", wraps=exact_terms) as compare:
            f = epss(**base,baseline=dict(family="normal",mean=5.,sd=3.))
            # At full deletion both varying distributions equal their PRIORS;
            # no observed sufficient statistic leaks into the empty candidate.
            for call,expected in zip(compare.call_args_list,[0.,5.]):
                np.testing.assert_allclose(call.args[1].mean()[:,-1],expected)
        self.assertEqual(f.attrs["settings"]["path_admissibility"]["coverage"]["rejected"],0)
        d = {"y":[28,8,-3,7,-1,1,18,12],"s":[15,10,16,11,9,11,10,18]}
        f = epss(d,model="eight_schools",method=["coverage","moment"],location=6,reps=2,
                 candidates={"coverage":[0,8],"moment":[-8,0,20]})
        self.assertTrue(np.isfinite(f.epss).all())

    def test_adapter_gate_and_nested_risk_per_grid(self):
        root = ROOT/"examples/general"
        model = load_adapter(dict(adapter=ROOT/"examples/advanced/adapter.py",stan=root/"linear.stan"))
        data = model.validate_data(json.loads((root/"data.json").read_text()))
        # Fixture with a prior-specific design constraint on two-row fits.
        def check(d,p):
            if p.get("restricted") and len(d["y"])==2 and min(d["x"])>=0:
                raise InadmissiblePosterior("design lacks negative x")
        model.check_posterior_admissibility = check
        audit = {}
        gate = PathPolicy(model,data,{2:[{},{"restricted":True}],4:[{}]},"redraw_whole_path",100,audit,True)
        seq = gate.permutations(6,25,123)
        for ix in seq: self.assertLess(min(np.array(data["x"])[ix[:2]]),0)
        self.assertGreater(audit["rejected"],0)
        for law in ("bootstrap","likelihood"):
            audit = {}
            gate = PathPolicy(model,data,{2:[{},{"restricted":True}],4:[{}]},"redraw_whole_path",100,audit,law=="bootstrap")
            bank = gate.risk_bank(RiskSampler(model,data,law,theta=[0.,1.]),123,[2,4])
            for i in range(25):
                prefix = bank.draw(2,i)
                self.assertLess(min(prefix["x"]),0)
                self.assertEqual(prefix["x"],bank.draw(4,i)["x"][:2])
            self.assertEqual(audit["accepted"],25)
            self.assertGreater(audit["rejected"],0)
        with patch.object(model,"check_posterior_admissibility",side_effect=NumericalFailure("solver")):
            audit = {}
            gate = PathPolicy(model,data,{2:[{}]},"redraw_whole_path",10,audit,True)
            with self.assertRaises(NumericalFailure):
                gate.permutations(6,1,123)
            self.assertEqual(audit["rejected"],0)

    def test_public_adapter_controls_cp_not_posterior_fitting(self):
        cfg = ROOT/"examples/advanced/adapter.yaml"
        root = ROOT/"examples/general"
        adapter = load_adapter(dict(adapter=ROOT/"examples/advanced/adapter.py",stan=root/"linear.stan"))
        def check(d,p):
            if p["loc"][1] == 2 and len(d["y"])==2 and min(d["x"])>=0:
                raise InadmissiblePosterior("prior-specific test constraint")
        adapter.check_posterior_admissibility = check
        with patch("priorlens.execution.compact_setup.load_adapter",return_value=adapter):
            table = epss(config=cfg,location=[1,2],step=1,reps=8,candidates=[0,4],
                         invalid_path_policy="redraw_whole_path")
        a = table.attrs["settings"]["path_admissibility"]["coverage"]
        self.assertEqual(a["accepted"],8)
        self.assertGreater(a["rejected"],0)
        self.assertTrue(all(ev["prior"]["loc"][1]==2 for ev in a["rejections"]))

    def test_legacy_nig_bank_is_replayed_not_just_same_rounded_epss(self):
        from priorlens.models.builtin import BuiltinModel
        from priorlens.presets import MODELS
        model = BuiltinModel("nig")
        data = model.validate_data({"y":[1.]*8+[2.]})
        _,_,prior,base = MODELS["nig"]
        sampler = RiskSampler(model,data,"bootstrap",invalid_policy="redraw_baseline_proper",admissibility_prior=base)
        from priorlens.matching.risk_components import RiskDatasetBank
        old = RiskDatasetBank(sampler,42,[4,9,29])
        gate = PathPolicy(model,data,{4:[base],9:[prior,base],29:[base]},"redraw_whole_path",1000,{},True)
        new = gate.risk_bank(sampler,42,[4,9,29])
        for i in range(15):
            for k in [4,9,29]:
                self.assertEqual(old.draw(k,i),new.draw(k,i))

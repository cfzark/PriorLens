"""Executable invariants of the manuscript path and tie conventions."""
import unittest
import numpy as np
from priorlens.models.builtin import BuiltinModel
from priorlens.methods.registry import resolve_method
from priorlens.matching.paths import build_paths
from priorlens.matching.risk_components import RiskSampler, RiskDatasetBank
from priorlens.matching.selection import BidirectionalSelector


class Design(unittest.TestCase):
    def test_nested_prefixes_and_aligned_rows(self):
        model=BuiltinModel("lupus_logistic")
        x=model.validate_data({"x":[-1.,0.,1.,2.],"y":[0,1,0,1]})
        for sampling in ("bootstrap","likelihood"):
            bank=RiskDatasetBank(RiskSampler(model,x,sampling,[0.,1.]),13,[2,4,6])
            for b in range(4):
                for k in (4,2):
                    for field in ("y","x","unit_ids"):
                        self.assertEqual(bank.draw(k,b)[field],bank.draw(6,b)[field][:k])

    def test_shortest_prefix_controls_whole_bootstrap(self):
        mod=BuiltinModel("nig")
        d=mod.validate_data({"y":[1.,1.,1.,2.]})
        s=RiskSampler(mod,d,"bootstrap",invalid_policy="redraw_baseline_proper",
                      admissibility_prior={"family":"jeffreys"})
        bank=RiskDatasetBank(s,12,[2,4,6])
        for i in range(30):
            self.assertEqual(bank.draw(2,i)["y"],bank.draw(6,i)["y"][:2])
            self.assertGreater(np.ptp(bank.draw(2,i)["y"]),0)
        self.assertGreater(s.counts["2"]["rejected"],0)

    def test_source_streams_and_ties(self):
        model=BuiltinModel("normal_known")
        x=model.validate_data({"y":[0.,1.,0.,1.]})
        def paths(loc, grid):
            p=model.optimized(x,{"family":"normal","mean":loc,"sd":1.})
            bank=build_paths(model,x,p,p,grid,"source_factorized",2,np.random.default_rng(9),source_seed=13)
            return {(r["path"],r["m"],a):np.asarray(r[a+"_data"]["y"][4:])
                    for r in bank.candidates for a in ("positive","negative")}
        old,new=paths(0,[1,2]),paths(1,[1,2,4])
        for key in old: np.testing.assert_allclose(new[key]-old[key],.2)
        self.assertFalse(np.array_equal(old[0,1,"positive"],old[0,2,"positive"][:1]))
        self.assertFalse(np.array_equal(old[0,1,"positive"],old[0,1,"negative"]))
        cp=BidirectionalSelector(resolve_method("cp_subsample_deletion_v2")["tie"])
        j=BidirectionalSelector(resolve_method("jones_source_faithful")["tie"])
        def rows(p,n): return [dict(direction="negative",m=n,loss=0.),dict(direction="positive",m=p,loss=0.)]
        self.assertEqual(cp(rows(5,2))["signed_m"],-2)
        self.assertEqual(cp(rows(2,2))["signed_m"],0)
        self.assertEqual(j(rows(5,2))["signed_m"],5)

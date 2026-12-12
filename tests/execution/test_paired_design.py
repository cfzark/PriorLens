"""Executable invariants of paired sampling and nested paths."""
import unittest
import numpy as np
from priorlens.models.builtin import BuiltinModel
from priorlens.matching.risk_components import RiskSampler, RiskDatasetBank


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

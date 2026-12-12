"""Scalar and sliced Wasserstein distances and Jones predictive paths."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from priorlens import epss
from priorlens.core import DefinitionError, Measure
from priorlens.execution.experiments import load_spec, resolved_tasks
from priorlens.matching.losses import Wasserstein
from priorlens.matching.paths import build_paths
from priorlens.matching.selection import BidirectionalSelector
from priorlens.methods.registry import resolve_method
from priorlens.models.builtin import BuiltinModel

ROOT = Path(__file__).resolve().parents[2]


class WassersteinTests(unittest.TestCase):
    def test_normal_w2_uses_standard_deviations(self):
        # Gaussian means differ by 3 and standard deviations by 4.
        p = Measure([-1, 1], [1, 1], family="norm")
        q = Measure([-2, 8], [1, 1], family="norm")
        self.assertAlmostEqual(Wasserstein()(p, q)["loss"], 5.)
        self.assertAlmostEqual(Wasserstein()(q, p)["loss"], 5.)
        self.assertAlmostEqual(Wasserstein(squared=True)(p, q)["loss"], 25.)

    def test_empirical_orders_pair_sorted_draws(self):
        p = Measure([4, 0, 2], [1, 1, 1])
        q = Measure([1, 7, 2], [1, 1, 1])
        # Sorted pairs have absolute differences 1, 0, 3.
        for order, expected in [(1, 4 / 3), (2, np.sqrt(10 / 3))]:
            with self.subTest(order=order):
                distance = Wasserstein(order=order, integration_rule="empirical_sort")
                self.assertAlmostEqual(distance(p, q)["loss"], expected)

    def test_empirical_sort_requires_equal_sizes_and_uniform_weights(self):
        p = Measure([0, 1], [1, 1])
        distance = Wasserstein(integration_rule="empirical_sort")
        for q in (Measure([0, 1, 2], [1, 1, 1]), Measure([0, 1], [1, 2])):
            with self.subTest(weights=q.weights), self.assertRaises(DefinitionError):
                distance(p, q)

    def test_slices_include_last_coordinate_and_preserve_paper_angles(self):
        x = np.random.default_rng(22).normal(size=(64, 4))
        for d in (2, 3, 4):
            p = Measure(x[:,:d], np.ones(len(x)))
            shifted = p.values.copy()
            shifted[:,-1] += 2
            q = Measure(shifted, p.weights)
            loss = Wasserstein(projections=64, projection_rule="auto", seed=41)(p,q)["loss"]
            if d == 2:
                self.assertEqual(loss,Wasserstein(projections=64,projection_rule="nig")(p,q)["loss"])
                expected = np.sqrt(2)
            else:
                v = np.random.default_rng(41).normal(size=(64,d))
                expected = 2*np.sqrt(np.mean(v[:,-1]**2/np.sum(v*v,axis=1)))
                with self.assertRaisesRegex(DefinitionError,"Planar"):
                    Wasserstein(projection_rule="nig")(p,q)
            self.assertAlmostEqual(loss,expected)

    def test_bounded_moment_reference_and_jones_full_data_loss(self):
        opts=dict(data={"y":[1,2,3]},model="normal_known",location=2,candidates=[0],
                  reps=1,baseline_truncation={"mu":[-1,1]})
        loc,sd=2.,1/np.sqrt(3)
        base=stats.truncnorm((-1-loc)/sd,(1-loc)/sd,loc=loc,scale=sd)
        target=stats.norm(2.,1/np.sqrt(8))
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/"bounded"
            f=epss(**opts,method=["moment","wasserstein"],details="candidates",output=dest)
            self.assertAlmostEqual(f.attrs["settings"]["moment"]["target_reference"][0],base.mean())
            u=np.linspace(1e-6,1-1e-6,2000)
            w=np.sqrt(np.trapezoid((base.ppf(u)-target.ppf(u))**2,u))
            rows=pd.read_csv(dest/"candidates.csv.gz")
            np.testing.assert_allclose(rows[rows.method=="wasserstein"].discrepancy,w)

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

    def test_source_faithful_scope(self):
        spec=load_spec(ROOT/"tests/fixtures/eight_schools_smoke.yaml")
        spec["methods"]=[{"preset":"jones_source_faithful"}]
        with self.assertRaises(DefinitionError): resolved_tasks(spec)

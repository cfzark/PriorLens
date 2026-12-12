"""Coverage EPSS, from paired deletions to the signed pathwise result."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from priorlens import epss
from priorlens.core import Coordinate, DefinitionError, NumericalFailure, TargetSpec, validate_grid
from priorlens.execution.experiments import load_spec, model_for, resolved_tasks
from priorlens.matching.losses import Coverage, kl
from priorlens.methods.coverage import select
from priorlens.methods.registry import run_method
from priorlens.models.builtin import BuiltinModel
from priorlens.presets import MODELS, prior_at

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "examples/preset/gaussian.json"


class CoverageTests(unittest.TestCase):
    def test_ties_keep_attained_loss_and_use_smallest_deletion_per_path(self):
        # The first two paths favor opposite arms at the smaller tied size.
        # On the third path the two signs cancel at k=3, with loss below k=0.
        positive = np.array([[.4, .1, .3], [.4, .3, .1], [.4, .2, .1]])
        negative = np.array([[.4, .3, .1], [.4, .1, .3], [.4, .3, .1]])
        offsets, minima = select(positive, negative, np.array([0, 1, 3]))
        np.testing.assert_array_equal(offsets, [1, -1, 0])
        np.testing.assert_array_equal(minima, [.1, .1, .1])

    def test_nonfinite_path_is_not_dropped(self):
        for value in (np.nan, np.inf, -np.inf):
            for arm in (0, 1):
                losses = np.full((2, 2, 2), .4)
                losses[arm, 1, 1] = value
                with self.subTest(arm=arm, value=value), self.assertRaises(NumericalFailure):
                    select(*losses, np.array([0, 1]))

    def test_deletion_bound(self):
        with self.assertRaises(DefinitionError): validate_grid([0,8],"number_deleted",8)

    def test_self_coverage_and_kl(self):
        model=BuiltinModel("beta_binomial")
        p=model.optimized({"y":[2,3,5]}, {"family":"beta","a":2.,"b":3.})
        t=TargetSpec("p",(Coordinate("p"),));measure=p.target(t)
        result=Coverage()(measure,measure)
        np.testing.assert_allclose(result["cp1"],[.95],atol=1e-12)
        self.assertAlmostEqual(result["loss"],0)
        self.assertAlmostEqual(kl(measure,measure),0)

    def test_equal_tail_monotone_invariance(self):
        model=BuiltinModel("beta_binomial")
        p=model.optimized({"y":[2,3,5]},{"family":"beta","a":2.,"b":3.})
        q=model.optimized({"y":[2,3,5]},{"family":"beta","a":4.,"b":2.})
        a=TargetSpec("p",(Coordinate("p"),));b=TargetSpec("logit",(Coordinate("p","logit"),))
        self.assertAlmostEqual(Coverage()(p.target(a),q.target(a))["loss"],Coverage()(p.target(b),q.target(b))["loss"],places=12)

    def test_conjugate_pathwise_oracle(self):
        # Independent enumeration using the original conjugate posteriors,
        # not the vectorized deletion routine.
        for name,y,loc in [("normal_known",[0,2,-1,1,3],.5),
                           ("beta_binomial",[1,0,1,0,1],.35),
                           ("poisson_gamma",[1,0,2,3,2],1.7)]:
            model=BuiltinModel(name,trials=1)
            _,field,ip,bp=MODELS[name]
            priors=[prior_at(ip,field,loc),bp]
            def fit(y,p):
                return model.optimized(model.validate_data({"y":y}),p).rv
            full=[fit(y,p) for p in priors]
            def loss(p,q):
                a,b=np.diff(p.cdf(q.ppf([.025,.975])))[0],np.diff(q.cdf(p.ppf([.025,.975])))[0]
                return (a-b)**2+(.95-min(a,b))**2
            es=[]; mins=[]; rng=np.random.default_rng(41)
            for s in range(8):
                order=rng.permutation(len(y)); options={0:loss(*full)}
                for k in (1,2):
                    subset=np.asarray(y)[sorted(order[:-k])]
                    for j,sign in enumerate([1,-1]):
                        options[sign*k]=loss(fit(subset,priors[j]),full[1-j])
                v=min(options.values()); winners=[m for m in options if options[m]==v]
                small=min(abs(m) for m in winners)
                es.append(np.mean([m for m in winners if abs(m)==small]));mins.append(v)
            frame=epss({"y":y},model=name,location=loc,candidates=[0,1,2],seed=41,reps=8)
            self.assertAlmostEqual(frame.epss[0],np.mean(es))
            self.assertAlmostEqual(frame.mean_min_loss[0],np.mean(mins))

    def test_role_swap_and_ties(self):
        a=dict(family="normal",mean=1,sd=.4); b=dict(family="flat")
        # Swap the same two mathematical priors in both orientations.
        call=lambda p,q:epss(DATA,model="normal_known",interest=p,baseline=q,reps=24,baseline_truncation=False)
        f,r=call(a,b),call(b,a)
        self.assertEqual(f.epss[0],-r.epss[0])
        self.assertEqual(f.mean_min_loss[0],r.mean_min_loss[0])
        self.assertEqual(call(a,a).epss[0],0)
        v,_=select(np.array([[3,1,1],[2,1,1]]),np.array([[3,1,1],[2,2,1]]),np.arange(3))
        np.testing.assert_array_equal(v,[0,1])

    def test_cp_prior_swap_and_explicit_default(self):
        opts=dict(data={"y":[-.6,.1,.9,.3]},model="normal_known",method="coverage",
                  cp_region="knn_hdr",posterior_draws=600,reps=5,candidates=[0,1,2])
        a,b=({"family":"normal","mean":m,"sd":s} for m,s in [(1,.25),(0,3)])
        with tempfile.TemporaryDirectory() as tmp:
            f,r=Path(tmp)/"f",Path(tmp)/"r"
            ab=epss(**opts,interest=a,baseline=b,output=f,details="candidates")
            ba=epss(**opts,interest=b,baseline=a,output=r,details="candidates")
            left,right=(pd.read_csv(d/"paths.csv.gz") for d in (f,r))
            np.testing.assert_array_equal(left.best_m,-right.best_m)
            left,right=(pd.read_csv(d/"candidates.csv.gz") for d in (f,r))
            for arm,reverse in (("positive","negative"),("negative","positive")):
                np.testing.assert_array_equal(left.loc[left.direction==arm,["discrepancy","r1","r2"]],
                                              right.loc[right.direction==reverse,["discrepancy","r1","r2"]])
        self.assertEqual(ab.epss[0],-ba.epss[0])
        self.assertEqual(ab.mean_min_loss[0],ba.mean_min_loss[0])
        opts.pop("cp_region")
        self.assertEqual(epss(**opts).epss[0],epss(**opts,cp_region="central").epss[0])

    def test_manifest_cp_pairs_the_actual_subsets_not_fit_seeds(self):
        spec = load_spec(ROOT/"tests/fixtures/clarke_central_smoke.yaml")
        spec["methods"] = [dict(preset="cp_subsample_deletion_v2", paths=7, region="central")]
        spec["candidates"].update(meaning="number_deleted",values=[0,1])
        def plan(): return resolved_tasks(spec)
        a,b = plan()
        seed = a["method"]["cp_path_seed"]
        self.assertEqual(seed,b["method"]["cp_path_seed"])
        self.assertNotEqual(a["seed"],b["seed"])
        def checksum(t):
            res = run_method(model_for(t),t["data"],t["prior"],t["baseline"],TargetSpec.parse(t["target"]),
                             t["method"],t["candidates"]["values"],t["inference"],t["seed"])[0]
            return res["path_checksum"]
        self.assertEqual(checksum(a),checksum(b))
        spec["replication_id"] = 1
        self.assertNotEqual(seed,plan()[0]["method"]["cp_path_seed"])
        spec["replication_id"] = 0
        spec["methods"][0]["path_group"] = "another"
        self.assertNotEqual(seed,plan()[0]["method"]["cp_path_seed"])

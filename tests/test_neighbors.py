import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from priorlens import epss
from priorlens.core import NumericalFailure
from priorlens.matching.neighbors import KNNReference, KNNRegion, reciprocal, thin

ROOT = Path(__file__).resolve().parents[1]


class NearestNeighborMatching(unittest.TestCase):
    def test_kl_known_normal_marginal_and_joint(self):
        rng = np.random.default_rng(41)
        for d in (1,2):
            x = rng.normal(size=(9000,d))
            y = rng.normal(size=(11000,d)) + 0.7
            ref = KNNReference(x,8)
            self.assertAlmostEqual(ref.divergence(y),d*.7**2/2,delta=.07)
            self.assertAlmostEqual(ref.divergence(y-.7),0,delta=.05)
            with self.assertRaises(NumericalFailure):
                ref.divergence(x)

    def test_hdr_coverage_and_direction(self):
        rng = np.random.default_rng(22)
        p = KNNRegion(rng.normal(size=12000),40)
        q = KNNRegion(rng.normal(size=12000)*3,40)
        r1,r2=reciprocal(p,q)
        self.assertGreater(r1,.98)
        self.assertLess(r2,.55)
        self.assertAlmostEqual(p.coverage(p.evaluation),.95,delta=.025)
        self.assertEqual(reciprocal(q,p),(r2,r1))

    def test_weighted_nodes_and_singular_target(self):
        rng = np.random.default_rng(9)
        x = np.arange(4000.)
        w = np.where(x<2000,1.,.1)
        y = thin(x,w,len(x),rng)
        self.assertAlmostEqual(np.mean(y>=2000),1/11,delta=.025)
        with self.assertRaises(NumericalFailure):
            KNNReference(np.column_stack((x,x)),5)

    def test_adapter_path_archive_and_aggregation(self):
        config=ROOT/"examples/easy/regression/portable.yaml"
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/"out"
            opts=dict(config=config, method="lin", lin_estimator="knn", candidates=[-1,0,1],
                      posterior_draws=400,target=["beta0","beta1"],reps=2)
            frame=epss(**opts,output=dest,details="candidates")
            path=pd.read_csv(dest/"paths.csv.gz")
            bank=pd.read_csv(dest/"candidates.csv.gz")
            self.assertEqual(len(bank),6)
            self.assertEqual(frame.epss[0],path.best_m.mean())
            other=epss(**opts,lin_aggregation="average_then_select")
            self.assertEqual(other.epss[0],frame.average_then_select[0])
            self.assertEqual(frame.epss[0],other.select_then_average[0])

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

    def test_same_prefix_kl_against_conjugate_oracle(self):
        from priorlens.inference.provider import PosteriorProvider
        from priorlens.methods import lin_kl
        from priorlens.models.builtin import BuiltinModel
        from priorlens.presets import compact_target
        model=BuiltinModel("normal_known")
        provider=PosteriorProvider(model,dict(backend="optimized"))
        data=model.validate_data({"y":[-.5,.1,.8,.3,-.2,.4]})
        base=dict(family="normal",mean=0.,sd=2.)
        info=dict(family="normal",mean=.5,sd=.7)
        t=compact_target("mu",model.name)
        grid=np.array([-1,0,1])
        bank=lin_kl.neighbor_bank(provider,data,base,t,2,42,9000,8)
        curves=[]
        lin_kl.neighbor_cell(provider,bank,info,t,grid,42,9000,"select_then_average",
                             lambda g,l,s: curves.append(l))
        p=lin_kl.posterior(model,base,6,sum(data["y"]))
        totals=np.array([np.cumsum(d["y"]) for d in bank[1]])
        oracle=lin_kl.loss_bank(model,info,p,totals,grid,n=len(data["y"]))
        np.testing.assert_allclose(curves[0],oracle,atol=.09,rtol=.07)

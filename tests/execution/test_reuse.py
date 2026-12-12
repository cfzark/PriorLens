import gzip
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from pandas.testing import assert_frame_equal

from priorlens import epss
from priorlens.methods.registry import risk_matching
from priorlens.inference.provider import PosteriorProvider
from priorlens.models.builtin import BuiltinModel


ROOT = Path(__file__).resolve().parents[2]


def scientific(frame):
    return frame.drop(columns=["cpu_seconds","cell_cpu_seconds"],errors="ignore").sort_values(
        ["method","location","target"]).reset_index(drop=True)


class GeneralReuse(unittest.TestCase):
    def test_grouped_fits_and_archives(self):
        targets=["mu","sigma2",["mu","sigma2"]]
        opts=dict(data=ROOT/"examples/preset/midge.json",model="nig",
            method=["coverage","wasserstein","moment"],location=[1.8,1.9],step=.1,reps=3,
            candidates={"moment":[-2,0,1],"wasserstein":[0,1],"coverage":[0,1,7]},
            invalid_path_policy="redraw_whole_path",details="candidates")
        original=BuiltinModel.optimized
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(BuiltinModel,"optimized",autospec=True,side_effect=original) as fit:
                singles=[epss(**opts,target=t,output=root/str(j)) for j,t in enumerate(targets)]
                separate=fit.call_count
                fit.reset_mock()
                together=epss(**opts,targets=targets,output=root/"group")
                self.assertLess(fit.call_count, separate*.65)
            both=epss(**opts,targets=targets,workers=2,output=root/"parallel")
            self.assertEqual(both.attrs["settings"]["moment_targets"],together.attrs["settings"]["moment_targets"])
            for j,single in enumerate(singles):
                tid=single.target.iloc[0]
                assert_frame_equal(scientific(single),scientific(together[together.target==tid]),
                                   check_exact=True,check_like=True)
                for file in ["candidates.csv.gz","paths.csv.gz"]:
                    # Preserve floating-point strings and exact row order.
                    a=pd.read_csv(root/str(j)/file,dtype=str,keep_default_na=False)
                    b=pd.read_csv(root/"group"/file,dtype=str,keep_default_na=False)
                    assert_frame_equal(a,b[b.target==tid].reset_index(drop=True))
                    self.assertEqual(gzip.decompress((root/"group"/file).read_bytes()),
                                     gzip.decompress((root/"parallel"/file).read_bytes()))

    def test_risk_reuse_vs_uncached_reference(self):
        for model,style in [("nig","reimherr"),("lupus_logistic","reimherr"),("nig","wiesenfarth")]:
            opt=dict(model=model,method="moment",moment_style=style,
                data=ROOT/("examples/preset/lupus.json" if model=="lupus_logistic" else "examples/preset/midge.json"),
                location=[1,2],step=.5,candidates=[-1,0,1],reps=3,details="candidates")
            with self.subTest(model=model,style=style),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                def uncached(*args, **kw):
                    return risk_matching(*args,**dict(kw,reuse_baseline=False))
                counts=[]
                for name in ["reference","reuse"]:
                    guard=patch("priorlens.methods.moment.risk_matching",uncached) if name=="reference" else nullcontext()
                    with guard,patch.object(PosteriorProvider,"remember",autospec=True,side_effect=PosteriorProvider.remember) as fit:
                        frame=epss(**opt,output=root/name)
                        counts.append(fit.call_count)
                    if name=="reference": reference=frame
                self.assertLess(counts[1],counts[0])
                assert_frame_equal(scientific(reference),scientific(frame),check_exact=True)
                self.assertEqual(*(gzip.decompress((root/name/"candidates.csv.gz").read_bytes())
                                   for name in ["reference","reuse"]))

    def test_adapter_and_targets_contract(self):
        cfg=ROOT/"examples/advanced/adapter.yaml"
        f=epss(config=cfg,targets=["beta0","beta1"],reps=2)
        for t in f.target:
            self.assertEqual(f[f.target==t].epss.iloc[0],epss(config=cfg,target=t,reps=2).epss.iloc[0])
        with self.assertRaisesRegex(ValueError,"distinct"):
            epss(config=cfg,targets=["beta1","beta1"])
        with self.assertRaisesRegex(ValueError,"target or"):
            epss(config=cfg,targets=["beta0"],target="beta0")

    def test_nig_group_must_not_shorten_a_marginal_grid(self):
        opts = dict(data=ROOT/"examples/preset/midge.json",model="nig",method="moment",reps=20,seed=3)
        for targets in (["mu","sigma2"], ["sigma2","mu"]):
            with self.subTest(targets=targets), patch.object(PosteriorProvider,"fit",side_effect=AssertionError("unexpected fit")):
                with self.assertRaisesRegex(ValueError,"different automatic") as error:
                    epss(**opts,targets=targets)
                self.assertIn("mu=-5:20",str(error.exception))
                self.assertIn("sigma2=-3:20",str(error.exception))
        # These are two separate analyses: a marginal and a single joint target.
        for target,lower in [("mu",-5),(["mu","sigma2"],-3)]:
            result = epss(**dict(opts,reps=1),target=target)
            self.assertEqual(result.attrs["settings"]["candidates"]["moment"],list(range(lower,21)))

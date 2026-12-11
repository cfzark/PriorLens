import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import quad

from priorlens import BuiltinModel, epss, InadmissiblePosterior
from priorlens.models.baseline_support import resolve_baseline
from priorlens.models.scale_prior import ScaleModel, resolve_prior

ROOT = Path(__file__).resolve().parents[1]


class BaselineSupportTests(unittest.TestCase):
    def test_default_is_used_at_boundary_and_only_on_baseline(self):
        # At the upper bound the default box cuts the original Gaussian posterior in half.
        y = [1e6-.5,1e6+.5]
        with tempfile.TemporaryDirectory() as tmp, self.assertLogs("priorlens", "WARNING") as messages:
            dest = Path(tmp)/"test"
            frame = epss({"y":y},model="normal_known",location_grid=[1e6,1e6+1],
                         candidates=[0],reps=2,details="candidates",output=dest)
            rows = pd.read_csv(dest/"candidates.csv.gz")
            row = rows[(rows.location==1e6) & (rows.direction=="positive")].iloc[0]
            p = stats.truncnorm(-2e6*np.sqrt(2),0,loc=1e6,scale=1/np.sqrt(2))
            q = stats.norm(1e6,1/np.sqrt(7))
            cov = lambda a,b: np.diff(a.cdf(b.ppf([.025,.975])))[0]
            np.testing.assert_allclose(sorted([row.r1,row.r2]),sorted([cov(p,q),cov(q,p)]))
            self.assertEqual(len(messages.records),1)
            audit = json.loads((dest/"settings.json").read_text())
            self.assertEqual(audit["baseline_truncation"],frame.attrs["settings"]["baseline_truncation"])
            self.assertEqual(audit["baseline_truncation"]["original_baseline"],{"family":"flat"})
            self.assertEqual(audit["baseline_truncation"]["parameters"]["mu"]["source"],"default")
            self.assertTrue(all("_support_box" not in v for v in audit["resolved_interests"]))

    def test_proper_priors_unchanged_and_unknown_not_inferred(self):
        for model,base in [("beta_binomial",{"family":"flat"}),("beta_binomial",{"family":"jeffreys"}),
                           ("normal_known",{"family":"normal","mean":0,"sd":2})]:
            kw=dict(data={"y":[0,1,1,0]},model=model,baseline=base,reps=3,candidates=[0,1])
            with self.assertNoLogs("priorlens", "WARNING"):
                a,b=epss(**kw),epss(**kw,baseline_truncation=False)
            self.assertFalse(a.attrs["settings"]["baseline_truncation"]["applied"])
            np.testing.assert_array_equal(a[["epss","mean_min_loss"]],b[["epss","mean_min_loss"]])
        self.assertFalse(resolve_baseline(None,{"family":"jeffreys"},"auto",["coverage"])[1]["applied"])

    def test_boxes_preserve_prior_kernel_and_natural_units(self):
        poisson = BuiltinModel("poisson_gamma")
        p,_=resolve_baseline(poisson.name,{"family":"jeffreys"},{"lambda":[1,9]},["coverage"])
        rv=poisson.optimized({"y":[]},p).rv
        self.assertAlmostEqual(rv.ppf(.5),4.)
        self.assertAlmostEqual(quad(lambda x: np.exp(poisson.logprior([[x]],p)[0]),1,9)[0],1.)
        rv=poisson.optimized({"y":[3,4]},p).rv
        g=stats.gamma(7.5,scale=.5)
        self.assertAlmostEqual(rv.cdf(3),(g.cdf(3)-g.cdf(1))/(g.cdf(9)-g.cdf(1)))
        midge=BuiltinModel("nig")
        p,a=resolve_baseline("nig",{"family":"jeffreys"},{"mu":[-1,1]},["coverage"])
        self.assertEqual(a["parameters"]["mu"]["source"],"user")
        self.assertEqual(a["parameters"]["sigma2"],dict(source="default",scale="natural",bounds=[1e-6,1e6]))
        np.testing.assert_allclose(np.exp(midge.logprior([[0,1],[0,2],[2,1]],p)),
                                   np.array([1,.5,0])/(2*np.log(1e12)))
        d=midge.optimized({"y":[-.8,.3,1.,1.2]},p).sample(500,np.random.default_rng(42))
        self.assertTrue((abs(d["mu"])<1).all())
        # Truncate both coordinates. Integrate the joint likelihood times 1/v
        # independently; compare a marginal probability, not just the support.
        box={"mu":[-.4,1.], "sigma2":[.3,1.5]}
        p,_=resolve_baseline("nig",{"family":"jeffreys"},box,["coverage"])
        obs=np.array([-.8,.3,1.,1.2])
        def integral(upper):
            def collapsed(v):
                sd=np.sqrt(v/len(obs))
                mass=np.diff(stats.norm.cdf((np.array([-.4,upper])-obs.mean())/sd))[0]
                return v**(-(len(obs)+1)/2)*np.exp(-np.sum((obs-obs.mean())**2)/(2*v))*mass
            return quad(collapsed,.3,1.5)[0]
        draws=midge.optimized({"y":obs},p).sample(12000,np.random.default_rng(611))
        self.assertAlmostEqual((draws["mu"]<=.4).mean(),integral(.4)/integral(1.),delta=.018)
        with self.assertRaises(InadmissiblePosterior):
            ScaleModel("gaussian_scale").check_posterior_admissibility({"y":[3,3]},resolve_prior({"family":"half_t","df":4,"scale":25},"gaussian_scale"))

    def test_unsupported_is_not_an_unbounded_fallback(self):
        for key in ["clarke","lin"]:
            with self.assertRaisesRegex(ValueError,"Unsupported baseline truncation combination"):
                epss({"y":[1,2,3]},model="normal_known",method=key)
        for mapping in [{"v":[1,2]},{"sigma2":[0,1]},{"mu":[2,1]}]:
            with self.assertRaises(ValueError):
                resolve_baseline("nig",{"family":"jeffreys"},mapping,["coverage"])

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

    def test_paper_coupling_including_every_candidate(self):
        kw=dict(data=ROOT/"data/midge.json",model="nig",method=["coverage","wasserstein","moment"],
                target="mu",paper_rep=-1,location_grid=[1.3],reps=[2,2,3],
                candidates=dict(coverage=[0,1,2],wasserstein=[0,1,2],moment=[-1,0,1]),details="candidates")
        with tempfile.TemporaryDirectory() as tmp, self.assertNoLogs("priorlens","WARNING"):
            a,b=Path(tmp)/"implicit",Path(tmp)/"explicit"
            x,y=epss(**kw,output=a),epss(**kw,output=b,baseline_truncation=False)
            self.assertFalse(x.attrs["settings"]["baseline_truncation"]["applied"])
            np.testing.assert_array_equal(x.epss,y.epss)
            for file in ("paths.csv.gz","candidates.csv.gz"):
                self.assertEqual(gzip.decompress((a/file).read_bytes()),gzip.decompress((b/file).read_bytes()))

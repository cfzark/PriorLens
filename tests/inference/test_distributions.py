"""Target transformations, normalized densities and posterior diagnostics."""
import unittest

import numpy as np

from priorlens.core import Coordinate, TargetSpec, Measure, DefinitionError
from priorlens.models.builtin import BuiltinModel
from priorlens.inference.provider import PosteriorProvider, weight_diagnostics
from priorlens.matching.losses import Coverage, kl
from priorlens.inference.quadrature import WeightedPosterior


class DistributionTests(unittest.TestCase):
    def test_joint_duplicate_variable(self):
        with self.assertRaises(DefinitionError): TargetSpec("bad",(Coordinate("mu"),Coordinate("mu")))

    def test_transform_inverse_and_jacobian(self):
        x=np.array([.2,.3,.7])
        for c in [Coordinate("x",scale=10),Coordinate("x","log",reference=10),Coordinate("x","square",scale=100),Coordinate("x","logit")]:
            np.testing.assert_allclose(c.inverse(c.forward(x)),x,atol=1e-12)
            numerical=(c.forward(x+1e-6)-c.forward(x-1e-6))/2e-6
            np.testing.assert_allclose(np.exp(c.log_jacobian(x)),numerical,rtol=1e-8)

    def test_kernel_is_not_normalized_density(self):
        from scipy.stats import norm
        x = norm.ppf((np.arange(1000)+.5)/1000)[:,None]
        p = Measure(x,np.ones(1000),log_kernel=lambda z: norm.logpdf(z[:,0])+100)
        q = Measure(x,np.ones(1000),log_kernel=lambda z: norm.logpdf(z[:,0])-50)
        # Constants do not affect HDR membership, but cannot be used as KL densities.
        result = Coverage(region="exact_density")(p,q)
        # Weighted finite-support HDR boundaries can differ by tied nodes; the
        # normalizer constants must not produce a macroscopic coverage change.
        np.testing.assert_allclose(result["cp1"],[.95],atol=3/len(x))
        np.testing.assert_allclose(result["cp2"],[.95],atol=3/len(x))
        for truncated in [False,True]:
            with self.assertRaises(DefinitionError): kl(p,q,truncated=truncated)

    def test_joint_density_not_exposed_as_marginal(self):
        model = BuiltinModel("nig")
        prior = {"family":"nig","mu0":0.,"tau0_sq":.2,"kappa":6.,"eta":5.}
        data = model.validate_data({"y":[-1,0,1]})
        original = model.optimized(data,prior)
        draws = original.sample(1000,np.random.default_rng(1))
        post = WeightedPosterior(model,data,prior,np.column_stack([draws[v] for v in model.variables]),np.ones(1000),{"engine":"test"})
        marginal = post.target(TargetSpec("mu",(Coordinate("mu"),)))
        joint = post.target(TargetSpec("joint",(Coordinate("mu"),Coordinate("sigma2","log"))))
        self.assertIsNone(marginal.logpdf)
        self.assertIsNone(marginal.log_kernel)
        self.assertIsNone(joint.logpdf)
        self.assertIsNotNone(joint.log_kernel)

    def test_is_degeneracy_is_failure(self):
        lw=np.full(1000,-1e6);lw[0]=0
        _,diagnostic=weight_diagnostics(lw,np.arange(1000)[:,None])
        self.assertFalse(diagnostic["converged"])

    def test_reuse_fallback(self):
        model=BuiltinModel("normal_known");data=model.validate_data({"y":[-1,0,1]})
        prior={"family":"normal","mean":0.,"sd":1.}
        provider=PosteriorProvider(model,{"posterior_reuse":"importance","is_min_ess":100000000})
        anchor=provider.fit(data,prior)
        post=provider.fit(model.validate_data({"y":[20,30]}),prior,anchor=anchor)
        self.assertTrue(post.accuracy["fallback_used"])
        self.assertEqual(post.engine,"analytic")

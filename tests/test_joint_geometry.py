"""Independent checks of joint CP calibration and sliced-distance geometry."""
import unittest

import numpy as np

from priorlens.core import DefinitionError, Measure
from priorlens.matching.density_hdr import density_hdr_region
from priorlens.matching.losses import Wasserstein
from priorlens.matching.regions import central_region


class JointGeometry(unittest.TestCase):
    def test_joint_central_and_pdf_hdr_on_new_draws(self):
        rng = np.random.default_rng(142)
        def measure(n):
            x = rng.normal(size=(n, 4))
            return Measure(x, np.ones(n), log_kernel=lambda z: -np.sum(z*z, axis=1)/2)
        p, independent = measure(4096), measure(8192)
        for region in (central_region(p), density_hdr_region(p)):
            self.assertGreaterEqual(region.own_mass, .95)
            self.assertAlmostEqual(region.mass(independent), .95, delta=.025)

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

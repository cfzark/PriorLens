"""Joint CP calibration on independent posterior draws."""
import unittest

import numpy as np

from priorlens.core import Measure
from priorlens.matching.density_hdr import density_hdr_region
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

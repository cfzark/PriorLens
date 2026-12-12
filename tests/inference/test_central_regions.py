"""Central regions for scalar and joint posterior targets."""
import unittest
from pathlib import Path

import numpy as np

from priorlens.core import Coordinate, TargetSpec, Measure, digest
from priorlens.models.builtin import BuiltinModel
from priorlens.matching.losses import Coverage
from priorlens.matching.regions import central_region
from priorlens.execution.experiments import load_spec, resolved_tasks

ROOT = Path(__file__).resolve().parents[2]
NIG = {"family": "nig", "mu0": 0., "tau0_sq": .2, "kappa": 6., "eta": 5.}
JEFFREYS = {"family": "jeffreys"}


class CentralRegions(unittest.TestCase):
    def test_scalar_equivalent_to_existing_equal_tail(self):
        settings = [("normal_known", {"y": [-1, 0, 1]}, {"family": "normal", "mean": 1., "sd": 1.}, {"family": "flat"}, "mu"),
                    ("poisson_gamma", {"y": [1, 2, 3]}, {"family": "gamma", "shape": 3., "rate": 2.}, JEFFREYS, "lambda"),
                    ("beta_binomial", {"y": [1, 2, 3]}, {"family": "beta", "a": 2., "b": 3.}, JEFFREYS, "p"),
                    ("nig", {"y": [-1, 0, 1]}, NIG, JEFFREYS, "mu")]
        for name, data, prior, baseline, variable in settings:
            model = BuiltinModel(name)
            target = TargetSpec("scalar", (Coordinate(variable),))
            p, q = [model.optimized(data, pr).target(target) for pr in (prior, baseline)]
            for family, weight, cap in [("historical", 1., False), ("direct", 0., True), ("direct", 1., True)]:
                kw = {"alphas": (.05, .1), "loss_family": family, "gap_weight": weight, "cap_nominal": cap}
                old, new = Coverage(**kw)(p, q), Coverage(region="central", **kw)(p, q)
                for key in old:
                    self.assertEqual(new[key], old[key])

    def test_joint_nominal_mass_not_product_of_marginal_intervals(self):
        u = (np.arange(100) + .5) / 100
        x, y = np.meshgrid(u, u)
        p = Measure(np.column_stack([x.ravel(), y.ravel()]), np.ones(10000))
        region = central_region(p, .05)
        self.assertGreaterEqual(region.own_mass, .95)
        self.assertLess(region.own_mass, .97)
        self.assertLess(region.tail_probability, .025)
        product = float(p.weights @ np.all((p.values >= .025) & (p.values <= .975), axis=1))
        self.assertLess(product, .93)
        result = Coverage(region="central")(p, p)
        self.assertEqual(result["cp1"], result["cp2"])
        self.assertAlmostEqual(result["cp1"][0], region.own_mass)

    def test_correlated_weighted_joint_and_cross_coverage(self):
        rng = np.random.default_rng(415)
        z = rng.multivariate_normal([0, 0], [[1, .8], [.8, 1]], 3000)
        p = Measure(z, rng.uniform(.2, 1., len(z)))
        q = Measure(z + [1., -.3], rng.uniform(.2, 1., len(z)))
        result = Coverage(region="central", alphas=(.05, .2))(p, q)
        for k, alpha in enumerate((.05, .2)):
            rp, rq = central_region(p, alpha), central_region(q, alpha)
            self.assertGreaterEqual(rp.own_mass, 1 - alpha)
            self.assertLess(rp.own_mass - (1 - alpha), 4 * p.weights.max())
            manual = float(p.weights @ np.all((p.values >= rq.lower) & (p.values <= rq.upper), axis=1))
            self.assertAlmostEqual(result["cp1"][k], manual)
            self.assertEqual(result["region_diagnostics"][k]["p"]["own_mass"], rp.own_mass)

    def test_holdout_mass_and_positive_affine_invariance(self):
        rng = np.random.default_rng(991)
        covariance = [[1., .65], [.65, 2.]]
        p = Measure(rng.multivariate_normal([0, 0], covariance, 16000), np.ones(16000))
        region = central_region(p)
        holdout = Measure(rng.multivariate_normal([0, 0], covariance, 30000), np.ones(30000))
        self.assertLess(abs(region.mass(holdout) - .95), .012)
        transformed = central_region(Measure(p.values * [10., .5] + [2., -1.], p.weights))
        np.testing.assert_allclose(transformed.lower, region.lower * [10., .5] + [2., -1.], atol=1e-12)
        np.testing.assert_allclose(transformed.upper, region.upper * [10., .5] + [2., -1.], atol=1e-12)

    def test_tied_support_reports_overshoot_without_density(self):
        p = Measure(np.ones((10, 2)), np.ones(10))
        result = Coverage(region="central")(p, p)
        self.assertAlmostEqual(result["region_diagnostics"][0]["p"]["own_mass"], 1.)
        self.assertAlmostEqual(result["region_diagnostics"][0]["p"]["mass_error"], .05)
        self.assertAlmostEqual(result["adequacy"], .05)

    def test_central_region_spec_and_calibration_isolation(self):
        from priorlens.execution.calibration import context
        spec = load_spec(ROOT / "tests/fixtures/nig_smoke.yaml")
        spec["candidates"].update(meaning="number_deleted")
        spec["methods"] = [{"preset": "cp_subsample_deletion_v2", "paths": 1, "region": "central"}]
        central = resolved_tasks(spec)[0]
        spec["methods"][0]["region"] = "exact_density"
        hdr = resolved_tasks(spec)[0]
        self.assertNotEqual(digest(context(central, ["mu0"])), digest(context(hdr, ["mu0"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)

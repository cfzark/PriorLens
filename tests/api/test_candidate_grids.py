import unittest
from pathlib import Path

import numpy as np

from priorlens import InadmissiblePosterior, epss
from priorlens.presets import candidate_grid

MIDGE = Path(__file__).resolve().parents[2] / "examples/preset/midge.json"


class NIGCoverageCandidates(unittest.TestCase):
    def test_midge_defaults(self):
        for options in ({}, {"target": "sigma2"}):
            with self.subTest(options=options):
                result = epss(MIDGE, model="nig", **options)
                settings = result.attrs["settings"]
                self.assertEqual(settings["candidates"]["coverage"], [0, 1, 2, 3, 4, 5, 9])
                self.assertEqual(settings["path_admissibility"]["coverage"]["rejected"], 0)
                self.assertTrue(np.isfinite(result.epss).all())

    def test_midge_redraw_and_explicit_grids(self):
        result = epss(MIDGE, model="nig", invalid_path_policy="redraw_whole_path")
        settings = result.attrs["settings"]
        self.assertEqual(settings["candidates"]["coverage"], [*range(8), 9])
        self.assertGreater(settings["path_admissibility"]["coverage"]["rejected"], 0)
        for m in (6, 7):
            with self.subTest(m=m), self.assertRaisesRegex(InadmissiblePosterior, "redraw_whole_path"):
                epss(MIDGE, model="nig", candidates=[0, m], seed=0, reps=20)

    def test_grid_depends_on_repeats_and_prior(self):
        def grid(y, **options):
            result = epss({"y": y}, model="nig", reps=2, **options)
            return result.attrs["settings"]["candidates"]["coverage"]

        self.assertEqual(grid([1., 2., 3., 4.]), [0, 1, 2, 4])
        tied = [1., 2., 1., 3.]
        self.assertEqual(grid(tied, invalid_path_policy="error"), [0, 1, 4])
        self.assertEqual(grid(tied, baseline_truncation=False), [0, 1])
        proper = dict(family="nig", mu0=1., tau0_sq=1., kappa=1., eta=1.)
        self.assertEqual(grid(tied, baseline=proper), [0, 1, 2, 3, 4])
        with self.assertRaisesRegex(InadmissiblePosterior, "two distinct"):
            grid([1., 1., 1.])


class PublicCandidates(unittest.TestCase):
    def test_defaults_and_cap(self):
        for method, n, endpoints in [
            ("coverage",3,(0,3)), ("coverage",25,(0,20)), ("wasserstein",3,(0,20)),
            ("moment",3,(-3,20)), ("lin",3,(-20,3)), ("clarke",3,(2,8)),
            ("curvature",3,(0,400)),
        ]:
            grid=candidate_grid(method,None,n,"normal_known")
            self.assertEqual(list(grid),list(range(endpoints[0],endpoints[1]+1)))
        self.assertEqual(list(candidate_grid("clarke",None,3,"poisson_gamma")),list(range(1,9)))

    def test_effective_domains_and_varying_side(self):
        def grid(method,**options):
            f=epss({"y":[-.2,.4,1.]},model="normal_known",method=method,reps=2,
                   seed=123,posterior_draws=128,**options)
            return f.attrs["settings"]["candidates"][method]
        self.assertEqual(grid("coverage"),list(range(4)))
        self.assertEqual(grid("coverage",baseline_truncation=False),list(range(3)))
        self.assertEqual(grid("moment"),list(range(-3,21)))
        self.assertEqual(grid("moment",baseline_truncation=False),list(range(-2,21)))
        self.assertEqual(grid("moment",varying_side="target"),list(range(-20,4)))
        self.assertEqual(grid("moment",moment_style="wiesenfarth"),list(range(-20,4)))
        self.assertEqual(grid("lin",lin_estimator="knn"),list(range(-20,4)))
        with self.assertRaisesRegex(ValueError,"Improper empty-data"):
            grid("coverage",baseline_truncation=False,candidates=[0,3])

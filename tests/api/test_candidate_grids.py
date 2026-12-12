import unittest
from priorlens import epss
from priorlens.presets import candidate_grid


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

"""Check model support before inference; do not treat mock fits as Stan validation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from priorlens import epss, DefinitionError, Measure
from priorlens.inference.stan_posterior import load_posterior_spec
from priorlens.matching.coverage_measures import central_cached_mass
from priorlens.matching.regions import central_region
from priorlens.models.truncation import bounded_stan_source

ROOT = Path(__file__).resolve().parents[1]
SOURCE = """data { real anchor; } // parameters { real phantom; }
parameters { real mu; /* real comment; */ real<lower=0> sigma; vector[2] beta; }
transformed parameters { real shift = mu + 1; }
model { mu ~ normal(anchor, sigma); }"""


class BoundsTests(unittest.TestCase):
    def test_natural_coordinates_and_shared_kernel(self):
        result = bounded_stan_source(SOURCE, {"sigma": [.01, 9], "mu": [-2, 3]})
        self.assertIn("real<lower=0.01, upper=9.0> sigma;", result)
        self.assertIn("real<lower=-2.0, upper=3.0> mu;", result)
        self.assertEqual(SOURCE.split("transformed parameters")[1], result.split("transformed parameters")[1])
        self.assertIn("vector[2] beta;", result)

    def test_unsupported_or_widened_bounds_fail(self):
        for key, pair in [("sigma", [-1, 10]), ("phantom", [0, 1]), ("beta", [0, 1]),
                          ("shift", [0, 1]), ("mu", [1, 1]), ("mu", [0, float("inf")]),
                          ("mu", [False, 1]), ("mu", [3, 1])]:
            with self.subTest(key=key, pair=pair), self.assertRaises(DefinitionError):
                bounded_stan_source(SOURCE, {key: pair})
        with self.assertRaises(DefinitionError):
            bounded_stan_source(SOURCE.replace("lower=0", "lower=anchor"), {"sigma": [0, 2]})
        with self.assertRaisesRegex(ValueError, "custom Stan"):
            epss({"y": [1, 2]}, model="normal_known", truncation={"mu": [1, 2]})

    def test_posterior_schema_and_compact_compile_input(self):
        root = ROOT/"examples"/"lupus_stan"
        spec = yaml.safe_load((root/"posterior.yaml").read_text())
        spec.update(data=str(root/"data.json"), model={"stan": str(root/"model.stan")},
                    truncation={"beta1": [-4, 4]})
        compiled = []
        class AtCompiler(Exception): pass
        def inspect_compile(path, *args, sobol_power):
            self.assertEqual(sobol_power,12)
            compiled.append(Path(path).read_text())
            raise AtCompiler
        with TemporaryDirectory() as tmp:
            config = Path(tmp)/"posterior.yaml"
            config.write_text(yaml.safe_dump(spec))
            self.assertEqual(load_posterior_spec(config)["truncation"], spec["truncation"])
            with patch("priorlens.execution.compact_setup.StanRows", side_effect=inspect_compile), self.assertRaises(AtCompiler):
                epss(spec["data"], stan=spec["model"]["stan"], target="beta1",
                     interest=spec["priors"]["interest"], baseline=spec["priors"]["baseline"],
                     field="prior_loc.1", truncation=spec["truncation"], candidates=[0])
            self.assertIn("real<lower=-4.0, upper=4.0> beta1;", compiled[0])
            self.assertNotIn("lower=-4.0", (root/"model.stan").read_text())

    def test_cached_rectangle_equals_reference_on_discrete_support(self):
        rng = np.random.default_rng(240)
        values = rng.integers(-3, 5, size=(150, 2))
        measure = Measure(values, rng.integers(0, 8, size=len(values)))
        for alpha in (.05, .2, .5):
            self.assertEqual(central_cached_mass(measure, alpha).diagnostics(),
                             central_region(measure, alpha).diagnostics())

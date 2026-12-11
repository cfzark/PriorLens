import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from priorlens import epss
from priorlens.cli import main
from priorlens.methods.registry import risk_matching
from priorlens.matching.risk_components import RiskSampler


class MomentInterfaceTests(unittest.TestCase):
    data = {"y": [0, 1, 2, 1, 4, 0]}
    common = dict(model="poisson_gamma", method="moment", baseline={"family": "jeffreys"}, baseline_truncation=False,
                  interest={"family": "gamma", "shape": 15, "rate": 5}, field="shape",
                  candidates=[-2, -1, 0, 1, 2], reps=9, seed=42)

    def test_poisson_candidate_risks_and_selections(self):
        n = len(self.data["y"])
        baseline_mean = (sum(self.data["y"])+.5)/n
        cases = [
            (dict(reference=3, sampling="likelihood"), 3, "likelihood", "posterior_mse", "baseline"),
            ({}, baseline_mean, "bootstrap", "posterior_mse", "baseline"),
            (dict(moment_style="wiesenfarth"), baseline_mean, "likelihood", "squared_mean", "target"),
            # Side can be changed without silently switching the loss or generating law.
            (dict(varying_side="target"), baseline_mean, "bootstrap", "posterior_mse", "target"),
            (dict(moment_style="wiesenfarth", varying_side="baseline"),
             baseline_mean, "likelihood", "squared_mean", "baseline"),
        ]
        for opts, ref, law, metric, side in cases:
            with self.subTest(opts=opts):
                paths, curves, checksums = [], [], []
                def draw(sampler, count, rng):
                    self.assertEqual(sampler.sampling, law)
                    if law == "likelihood":
                        np.testing.assert_allclose(sampler.theta, [ref])
                    data = original_draw(sampler, count, rng)
                    paths.append(np.asarray(data["y"]))
                    return data
                def run(*args, **kwargs):
                    result = risk_matching(*args, **kwargs)
                    curves.append(result[1])
                    checksums.append(result[0]["risk_components"]["data_checksums"])
                    return result
                original_draw = RiskSampler._draw
                with patch.object(RiskSampler, "_draw", draw), patch("priorlens.methods.moment.risk_matching", run):
                    frame = epss(self.data, **self.common, location=[9, 10], step=1, **opts)
                audit = frame.attrs["settings"]["moment"]
                self.assertEqual(audit["varying_side"], side)
                self.assertEqual(audit["coupling"], "nested")
                np.testing.assert_allclose(audit["target_reference"], [ref])
                B = self.common["reps"]
                self.assertEqual(len(paths), B)  # draw once, not twice with identical seeds
                self.assertEqual(checksums[0],checksums[1])
                sums = np.cumsum(paths, axis=1)
                def risk(k, shape, rate):
                    a, b = shape+sums[:, k-1], rate+k
                    return np.mean((a/b-ref)**2 + (a/b**2 if metric=="posterior_mse" else 0))
                for i, shape in enumerate([9, 10]):
                    gaps = []
                    for row in curves[i]:
                        m = row["m"]
                        fixed, variable = ((risk(n, shape, 5), risk(n+m, .5, 0)) if side=="baseline"
                                           else (risk(n, .5, 0), risk(n-m, shape, 5)))
                        gap = abs(variable-fixed)
                        np.testing.assert_allclose([row["reference_risk"], row["candidate_risk"], row["loss"]],
                                                   [fixed, variable, gap], atol=1e-12, rtol=1e-12)
                        gaps.append((gap, abs(m), m))
                    ordered = sorted(gaps)
                    self.assertGreater(ordered[1][0]-ordered[0][0], 1e-12)  # oracle selection is unambiguous
                    self.assertEqual(frame.epss.iloc[i], ordered[0][2])

    def test_cli_yaml_and_resolved_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"data.json").write_text(json.dumps(self.data))
            (path/"config.yaml").write_text(yaml.safe_dump(dict(self.common, data="data.json", reference=2)))
            argv = ["priorlens", "epss", "--config", str(path/"config.yaml"), "--reference", "3",
                    "--sampling", "likelihood", "--loss", "squared_mean", "--varying-side", "target",
                    "--output", str(path/"out")]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                main()
            opts = json.loads((path/"out"/"settings.json").read_text())["moment"]
            self.assertEqual((opts["theta_star"], opts["target_reference"]), ([3.], [3.]))
            self.assertEqual((opts["varying_side"], opts["loss"]), ("target", "squared_mean"))

    def test_invalid_combinations_and_nonidentity_reference(self):
        for override in (dict(reference=[1,2]), dict(reference="truth"), dict(reference=np.nan),
                         dict(loss="unsupported"), dict(varying_side="both"), dict(theta_star=2),
                         dict(method="coverage", sampling="likelihood")):
            with self.subTest(override=override), self.assertRaises(ValueError):
                epss(self.data, **(self.common | override))
        t = {"id":"scaled", "coordinates":[{"variable":"lambda","scale":2}]}
        with self.assertRaisesRegex(ValueError, "theta_star"):
            epss(self.data, **self.common, target=t, reference=1.5, sampling="likelihood")
        opts = epss(self.data, **self.common, target=t, reference=1.5, theta_star=3,
                    sampling="likelihood").attrs["settings"]["moment"]
        self.assertEqual((opts["theta_star"], opts["target_reference"]), ([3.], [1.5]))

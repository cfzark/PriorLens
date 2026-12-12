"""The compact and advanced entry points must not silently run a retired method."""
import subprocess
import sys
import unittest
from priorlens.core import DefinitionError
from priorlens.methods.registry import PRESETS, resolve_method


class MethodSurfaceTests(unittest.TestCase):
    def test_public_imports_load_numerical_backends_on_demand(self):
        # Discovery itself imports backends. Check first use in a fresh interpreter.
        script = """
import sys
import priorlens
from priorlens import epss, run, validate

assert set(priorlens.__all__) <= set(dir(priorlens))
assert "priorlens.execution.compact" not in sys.modules
assert "priorlens.inference.stan_posterior" not in sys.modules
from priorlens import Coverage, PosteriorProvider, posterior
from priorlens.matching.losses import Coverage as implementation
assert Coverage is implementation
assert PosteriorProvider is priorlens.PosteriorProvider
assert posterior is priorlens.posterior
"""
        subprocess.run([sys.executable, "-c", script], check=True)

    def test_registry_has_only_paper_path_laws(self):
        self.assertEqual({(v["scheme"],v["tie"]) for v in PRESETS.values() if v["name"]=="jones"},
                         {("source_factorized","positive")})
        self.assertEqual({(v["scheme"],v["tie"]) for v in PRESETS.values() if v["name"]=="cp"},
                         {("subsample_deletion","symmetric")})
        self.assertNotIn("lin", {v["name"] for v in PRESETS.values()})
        self.assertEqual(resolve_method("lin_kl_predictive")["name"], "lin_kl")

    def test_no_silent_translation(self):
        for p in ["lin_ppd_v1","lin_plugin_v1","cp_bootstrap_deletion_v2","jones_subsample_deletion_v2"]:
            with self.subTest(p=p), self.assertRaises(DefinitionError):
                resolve_method(p)
        for options in [dict(scheme="bootstrap_deletion"), dict(tie="negative"), dict(loss_family="direct")]:
            with self.assertRaises(DefinitionError):
                resolve_method(dict(preset="cp_subsample_deletion_v2",**options))
        with self.assertRaises(DefinitionError):
            resolve_method(dict(preset="jones_source_adaptation_v2",scheme="nested_shared_source"))

    def test_old_lin_cli_is_not_an_alias(self):
        result = subprocess.run([sys.executable,"-m","priorlens","lin","--help"],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn("invalid choice",result.stderr)

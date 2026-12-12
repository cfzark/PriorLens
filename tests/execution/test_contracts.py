"""Definition and workflow tests independent of legacy results."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from priorlens.core import DefinitionError, NumericalFailure, validate_grid
from priorlens.models.builtin import BuiltinModel
from tests.observed_examples import SCHOOLS_Y,SCHOOLS_S
from priorlens.matching.selection import BidirectionalSelector
from priorlens.matching.paths import build_paths
from priorlens.execution.experiments import load_spec,resolved_tasks,prepare,run_task,merge

ROOT=Path(__file__).resolve().parents[2]


class Contracts(unittest.TestCase):
    def test_grid_rejects_silent_rounding(self):
        for grid in [[0,.5],[1,1],[2,1],[-1,0],[float('nan')]]:
            with self.assertRaises(DefinitionError): validate_grid(grid,"number_augmented",8)

    def test_ties_and_unmatched(self):
        rows=[{"m":m,"direction":d,"loss":1.,"adequacy":.2,"gap":.01} for m in [1,2] for d in ["negative","positive"]]
        self.assertEqual(BidirectionalSelector("positive")(rows)["signed_m"],1)
        self.assertEqual(BidirectionalSelector("negative")(rows)["signed_m"],-1)
        self.assertIsNone(BidirectionalSelector(delta=.1)(rows)["signed_m"])
        rows[0]["loss"]=float('nan')
        with self.assertRaises(NumericalFailure): BidirectionalSelector(delta=.1)(rows)

    def test_worker_rejects_runtime_change(self):
        spec = load_spec(ROOT/"tests/fixtures/normal_smoke.yaml")
        with tempfile.TemporaryDirectory() as directory:
            spec["output_root"] = directory
            plan = prepare(spec)
            with patch("priorlens.execution.experiments.runtime_fingerprint",return_value={"changed":True}):
                with self.assertRaises(DefinitionError): run_task(plan["manifest"],0)

    def test_calibration_roundtrip_and_context_gate(self):
        from priorlens.execution.calibration import calibrate
        spec = load_spec(ROOT/"tests/fixtures/normal_smoke.yaml")
        spec["prior_grid"] = [{"prior_id":"center","mean":0.}]
        spec["candidates"] = {"meaning":"number_deleted","values":[0,1,2],"unit":"observation"}
        spec["methods"] = [{"preset":"cp_subsample_deletion_v2","paths":2,"region":"equal_tail"}]
        with tempfile.TemporaryDirectory() as directory:
            spec["output_root"] = str(Path(directory)/"calibration")
            plan = prepare(spec)
            run_task(plan["manifest"],0)
            merge(spec["output_root"])
            artifact = Path(directory)/"delta.json"
            result = calibrate([spec["output_root"]],artifact,location_fields=["mean"])
            self.assertEqual(len(result["groups"]),1)
            spec["methods"][0]["delta_artifact"] = str(artifact)
            spec["prior_grid"] = [{"prior_id":"conflict","mean":3.}]
            task = resolved_tasks(spec)[0]
            self.assertIsNotNone(task["method"]["delta"])
            spec["priors"]["interest"]["sd"] = 2.
            with self.assertRaises(DefinitionError): resolved_tasks(spec)

    def test_worker_rejects_task_tampering(self):
        spec = load_spec(ROOT/"tests/fixtures/normal_smoke.yaml")
        with tempfile.TemporaryDirectory() as directory:
            spec["output_root"] = directory
            plan = prepare(spec)
            task = next((Path(directory)/"tasks").glob("*.json"))
            payload = json.loads(task.read_text())
            payload["seed"] += 1
            task.write_text(json.dumps(payload))
            import pandas as pd
            manifest = pd.read_csv(plan["manifest"],sep="\t")
            task_id = manifest[manifest.task_file == str(task)].iloc[0].task_id
            with self.assertRaises(DefinitionError): run_task(plan["manifest"],task_id)

    def test_focal_school_paths(self):
        model=BuiltinModel("eight_schools");data=model.validate_data({"y":SCHOOLS_Y,"s":SCHOOLS_S})
        prior={"family":"schools","mu_mean":0.,"mu_sd":25.,"tau_kind":"half_t","tau_df":4.,"tau_scale":25.}
        p=model.optimized(data,prior)
        for scheme in ["subsample_deletion","bootstrap_deletion","bootstrap_augmentation"]:
            bank=build_paths(model,data,p,p,[0,1,2],scheme,2,np.random.default_rng(1),"school_1")
            for row in bank.candidates:
                current=row["positive_data"]
                self.assertEqual(current["unit_ids"].count("school_1"),1)
                i=current["unit_ids"].index("school_1")
                self.assertEqual(current["y"][i],28.)
                self.assertEqual(current["s"][i],15.)

    def test_grid_ids_preserve_seed_on_refinement(self):
        spec=load_spec(ROOT/"tests/fixtures/normal_smoke.yaml")
        before={t["task_key"] for t in resolved_tasks(spec)}
        spec["prior_grid"].insert(1,{"prior_id":"refined","mean":-.5})
        after={t["task_key"] for t in resolved_tasks(spec)}
        self.assertTrue(before.issubset(after))

    def test_workflow_resume_corruption_and_completion(self):
        spec=load_spec(ROOT/"tests/fixtures/normal_smoke.yaml")
        spec["prior_grid"]=spec["prior_grid"][:1];spec["methods"]=spec["methods"][:2]
        with tempfile.TemporaryDirectory() as directory:
            spec["output_root"]=directory
            plan=prepare(spec)
            run_task(plan["manifest"],0)
            missing=prepare(spec,resume=True)
            self.assertEqual(missing["n_pending"],1)
            run_task(missing["manifest"],0)
            result=merge(directory)
            self.assertEqual(result["status"],"pass")
            with self.assertRaises(DefinitionError): prepare(spec,resume=True)
            # Corrupt source row must be rejected by the merger.
            leaf=next((Path(directory)/"leaves").glob("*/result.json"))
            leaf.write_text('{}')
            with self.assertRaises(DefinitionError): merge(directory)


if __name__=="__main__": unittest.main(verbosity=2)

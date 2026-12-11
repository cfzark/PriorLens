import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from priorlens import epss
from priorlens.core import TargetSpec
from priorlens.execution.experiments import load_spec, model_for, resolved_tasks
from priorlens.methods.registry import run_method

ROOT = Path(__file__).resolve().parents[1]


class DetailTests(unittest.TestCase):
    def test_manifest_cp_pairs_the_actual_subsets_not_fit_seeds(self):
        spec = load_spec(ROOT/"tests/fixtures/clarke_central_smoke.yaml")
        spec["methods"] = [dict(preset="cp_subsample_deletion_v2", paths=7, region="central")]
        spec["candidates"].update(meaning="number_deleted",values=[0,1])
        def plan(): return resolved_tasks(spec)
        a,b = plan()
        seed = a["method"]["cp_path_seed"]
        self.assertEqual(seed,b["method"]["cp_path_seed"])
        self.assertNotEqual(a["seed"],b["seed"])
        def checksum(t):
            res = run_method(model_for(t),t["data"],t["prior"],t["baseline"],TargetSpec.parse(t["target"]),
                             t["method"],t["candidates"]["values"],t["inference"],t["seed"])[0]
            return res["path_checksum"]
        self.assertEqual(checksum(a),checksum(b))
        spec["replication_id"] = 1
        self.assertNotEqual(seed,plan()[0]["method"]["cp_path_seed"])
        spec["replication_id"] = 0
        spec["methods"][0]["path_group"] = "another"
        self.assertNotEqual(seed,plan()[0]["method"]["cp_path_seed"])

    def test_archive_replays_curves_and_selections(self):
        keys = ["coverage","wasserstein","lin","moment","clarke","curvature"]
        grid = {k:([1,2] if k=="clarke" else [-1,0,1] if k in ("lin","moment") else [0,1,2]) for k in keys}
        opts = dict(data={"y":[-1.,0.,1.,2.]},model="normal_known",location=[0,1],step=1,reps=4,
                    method=keys,candidates=grid,seed=37,baseline_truncation=False)
        summary = epss(**opts)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"archive"
            new = epss(**opts,details="candidates",output=root)
            np.testing.assert_equal(summary.epss.to_numpy(),new.epss.to_numpy())
            read = lambda name: pd.read_csv(root/(name+".csv.gz"),float_precision="round_trip")
            paths, bank = read("paths"), read("candidates")
            self.assertEqual(len(paths),2*3*4)
            for loc in [0,1]:
                for key in keys:
                    c = bank[(bank.method==key)&(bank.location==loc)]
                    if key in ("clarke","curvature"):
                        self.assertTrue(c.path.isna().all())
                        self.assertEqual(len(c),len(grid[key]))
                        continue
                    if key=="moment":
                        for m,g in c.groupby("m"):
                            raw,agg = g[g.path.notna()],g[g.path.isna()].iloc[0]
                            self.assertEqual(len(raw),4)
                            self.assertAlmostEqual(abs(raw.fixed_risk.mean()-raw.candidate_risk.mean()),agg.discrepancy)
                        continue
                    p = paths[(paths.method==key)&(paths.location==loc)]
                    self.assertAlmostEqual(p.best_m.mean(),new[new.location==loc].iloc[keys.index(key)].epss)
                    if key=="coverage":
                        np.testing.assert_allclose((c.r1-c.r2)**2+(.95-np.minimum(c.r1,c.r2))**2,c.discrepancy)
                    for i,g in c.groupby("path"):
                        self.assertEqual(len(g),len(grid[key])*(1 if key=="lin" else 2))
                        win = p[p.path==i].iloc[0]
                        self.assertEqual(win.discrepancy,g.discrepancy.min())
                        tied = g[g.discrepancy==win.discrepancy]
                        if key=="wasserstein" and any(tied.direction=="positive"):
                            tied = tied[tied.direction=="positive"]
                        winners = tied[tied.m.abs()==tied.m.abs().min()]
                        self.assertEqual(win.best_m,winners.m.mean())
                        self.assertEqual(win.best_abs_m,winners.m.abs().min())

    def test_paths_only_and_joint_cp(self):
        with tempfile.TemporaryDirectory() as tmp:
            opts = dict(model="nig",data={"y":[1.6,1.7,2.1,1.8]},target=["mu","sigma2"],
                        candidates=[0,1],location=1.8,reps=2)
            for level in ("paths","candidates"):
                root = Path(tmp)/level
                df = epss(**opts,details=level,output=root)
                p = pd.read_csv(root/"paths.csv.gz")
                self.assertAlmostEqual(p.discrepancy.mean(),df.mean_min_loss.iloc[0])
                self.assertEqual((root/"candidates.csv.gz").exists(),level=="candidates")
                if level=="candidates":
                    c = pd.read_csv(root/"candidates.csv.gz")
                    np.testing.assert_allclose((c.r1-c.r2)**2+(.95-np.minimum(c.r1,c.r2))**2,c.discrepancy)

    def test_no_silent_discard(self):
        with self.assertRaisesRegex(ValueError,"fresh output"):
            epss({"y":[0,1]},model="normal_known",details="paths")
        with self.assertRaisesRegex(ValueError,"No method"):
            epss({"y":[0,1]},model="normal_known",method="moment",details="paths",output="unused")

import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pandas.testing import assert_frame_equal

from priorlens import epss, InadmissiblePosterior
from priorlens.execution.parallel import worker_count


class ParallelEPSS(unittest.TestCase):
    def paired(self, opts):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [Path(tmp)/str(w) for w in (1,2)]
            frames = [epss(**opts, workers=w, details="candidates", output=d)
                      for w,d in zip((1,2),dirs)]
            if worker_count(2,2) == 2:
                self.assertEqual(frames[1].attrs["settings"]["execution"]["workers"], 2)
            assert_frame_equal(*(f.drop(columns="cpu_seconds") for f in frames), check_exact=True)
            reports = [json.loads((d/"settings.json").read_text()) for d in dirs]
            for report in reports:
                report.pop("execution")
            self.assertEqual(*reports)
            for name in ("paths.csv.gz", "candidates.csv.gz"):
                self.assertEqual((dirs[0]/name).exists(), (dirs[1]/name).exists())
                if (dirs[0]/name).exists():
                    self.assertEqual(*(gzip.decompress((d/name).read_bytes()) for d in dirs))
            return reports[0]

    def test_all_methods_joint_grid(self):
        self.paired(dict(data={"y":[-1.,-.2,.3,1.]}, model="normal_known",
            method=["coverage","moment","wasserstein","lin","curvature","clarke"],baseline_truncation=False,
            candidates={"coverage":[0,1],"moment":[-1,0,1],"wasserstein":[0,1],
                        "lin":[-1,0,1],"curvature":[0,5,10],"clarke":[2,3]},
            location=[0,1], step=.5, reps=4))

    def test_redraw_same_paths_and_audit(self):
        audit=self.paired(dict(data={"y":[1.,1.,1.,2.,1.]},model="nig",method="coverage",
            candidates=[0,1,3],location=[1.,2.],step=.5,reps=12,seed=42,
            invalid_path_policy="redraw_whole_path"))
        self.assertGreater(audit["path_admissibility"]["coverage"]["rejected"],0)

    def test_nested_risk_redraw_and_wf(self):
        self.paired(dict(data={"y":[1.,1.,1.,2.,1.,1.,3.]},model="nig",method="moment",
            candidates=[-3,0,1],location=[1,2],step=1,reps=8,
            invalid_path_policy="redraw_whole_path"))
        self.paired(dict(data={"y":[1,2,3]},model="poisson_gamma",method="moment",
            moment_style="wiesenfarth",candidates=[-1,0,1],location=[1,2],step=1,reps=4))

    def test_failure_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"fail"
            with self.assertRaises(InadmissiblePosterior):
                epss({"y":[1.,1.,1.,2.,1.]},model="nig",method="coverage",
                     candidates=[0,1,3],location=[1.,2.],step=1,reps=12,seed=42,
                     workers=2,output=out,details="paths",invalid_path_policy="error")
            report=json.loads((out/"failure.json").read_text())
            self.assertEqual(report["settings"]["path_admissibility"]["coverage"]["rejected"],1)
            self.assertIn("path",report["context"])
            self.assertFalse((out/"epss.csv").exists())

    def test_custom_adapter_grid(self):
        cfg = Path(__file__).resolve().parents[1]/"examples/easy/regression/curvature.yaml"
        self.paired(dict(config=cfg,location=[1.,2.],step=1.))

    def test_limits(self):
        for bad in (0,-1,1.5,True):
            with self.assertRaisesRegex(ValueError,"workers"):
                epss({"y":[1,2]},model="normal_known",workers=bad)
        with patch.dict("os.environ", {"SLURM_CPUS_PER_TASK":"1"}):
            self.assertEqual(worker_count(16,100),1)
        self.assertEqual(worker_count(8,1),1)

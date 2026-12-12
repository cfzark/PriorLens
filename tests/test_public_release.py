from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
import pandas as pd
import yaml

from priorlens import validate, validate_posterior, run, TargetSpec
from priorlens.execution.workflows import run_risk_summary
from priorlens.execution.experiments import load_spec,model_for
from priorlens.inference.provider import PosteriorProvider

ROOT=Path(__file__).resolve().parents[1]


class PublicReleaseTests(unittest.TestCase):
    def test_example_and_fixture_configs(self):
        folders = (ROOT / "examples", ROOT / "tests/fixtures")
        for path in sorted(p for folder in folders for p in folder.rglob("*.yaml")):
            with self.subTest(path=path.relative_to(ROOT)):
                spec = yaml.safe_load(path.read_text(encoding="utf-8"))
                if spec.get("workflow") == "posterior":
                    self.assertEqual(validate_posterior(path)["status"], "valid")
                elif "schema_version" in spec:
                    self.assertTrue(validate(path))
                else:
                    # Check compact configs without requiring a Stan installation.
                    for key in ("data", "stan", "adapter"):
                        if isinstance(spec.get(key), str):
                            source = path.parent / spec[key]
                            self.assertTrue(source.is_file(), str(source))

    def test_custom_is_against_gaussian_oracle(self):
        spec=load_spec(ROOT/'examples/advanced/regression.yaml')
        model=model_for(spec);data=model.validate_data(spec['data']);prior=spec['priors']['interest']
        post=PosteriorProvider(model,spec['inference']).fit(data,prior,1469)
        x=np.column_stack([np.ones(len(data['y'])),data['x']]);s=model.sigma
        prec=np.diag(1/np.asarray(prior['sd'])**2)
        cov=np.linalg.inv(prec+x.T@x/s**2)
        mean=cov@(prec@prior['loc']+x.T@data['y']/s**2)
        target=TargetSpec.parse(spec['targets'][0]);measure=post.target(target,512,123)
        self.assertLess(np.max(np.abs(measure.mean-mean)/np.sqrt(np.diag(cov))),.003)
        self.assertLess(np.max(np.abs(measure.covariance-cov)/np.max(np.abs(cov))),.01)

    def test_risk_reductions_before_argmin_and_reference_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec=ROOT/'tests/fixtures/risk_summary.yaml'
            base=Path(tmp);out=base/'paired';run_risk_summary(spec,out)
            rows=pd.read_csv(out/'results.csv');banks=json.loads((out/'raw_risks.json').read_text())
            for b in banks:
                a=np.asarray(b['raw']);grid=np.asarray(b['grid'])
                for label,reduce in [('mean',np.mean),('median',np.median)]:
                    r=reduce(a,axis=1);loss=abs(r[1:]-r[0])
                    tied=grid[loss==loss.min()]
                    expected=tied[abs(tied)==min(abs(tied))].mean()
                    row=rows[(rows.method==b['identity']['method'])&(rows.target==b['identity']['target'])&(rows.aggregation==label)]
                    self.assertEqual(float(row.epss.iloc[0]),expected)
            result=run(spec,base/'generic');self.assertEqual(result['status'],'pass')
            leaves=list((base/'generic').glob('**/result.json'))
            matched=0
            for leaf in leaves:
                value=json.loads(leaf.read_text())
                # Generic leaf identities include method and target mappings.
                if value.get('method_id') in ('reimherr','wiesenfarth'):
                    row=rows[(rows.method==value['method_id'])&(rows.target==value['target_id'])&(rows.aggregation=='mean')]
                    self.assertEqual(float(row.epss.iloc[0]),value['epss']);matched+=1
            self.assertEqual(matched,10)

    def test_public_package_excludes_paper_replay(self):
        self.assertFalse(any((ROOT / "priorlens/replay").rglob("*.py")))

    def test_public_yaml_run_and_pdf_examples(self):
        from priorlens import epss
        examples = ROOT / "examples/preset"
        self.assertAlmostEqual(epss(config=examples/"eight_schools.yaml").epss[0], 5.746, places=12)
        cfg = examples/"lupus.yaml"
        self.assertAlmostEqual(epss(config=cfg).epss[0], 6.881167574474372, places=12)
        self.assertEqual(run(cfg).epss.tolist(), epss(config=cfg).epss.tolist())

    def test_replay_options_are_not_public(self):
        from priorlens import epss
        with self.assertRaisesRegex(TypeError, "paper_rep"):
            epss({"y":[0., 1.]}, model="normal_known", paper_rep=0)

    def test_no_legacy_imports(self):
        import ast
        files=list((ROOT/"priorlens").rglob("*.py"))
        self.assertTrue(files)
        for path in files:
            tree=ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom): self.assertNotIn((node.module or "").split(".")[0],("prioreffect","prioreffect_v2"))
                if isinstance(node,ast.Import):
                    for alias in node.names: self.assertNotIn(alias.name.split(".")[0],("prioreffect","prioreffect_v2"))


if __name__=='__main__':unittest.main()

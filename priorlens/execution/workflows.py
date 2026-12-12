"""Paired mean and median raw-risk summaries for the manifest runner."""

from pathlib import Path

import numpy as np
import pandas as pd

from priorlens.core import DefinitionError, TargetSpec, digest, seed_scope, write_json
from priorlens.execution.experiments import load_spec, model_for, resolved_tasks, runtime_fingerprint
from priorlens.inference.provider import PosteriorProvider
from priorlens.matching.selection import signed_minimum
from priorlens.methods.moment import risk_matching


def fresh(output):
    path = Path(output).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def certify(out, files, **metadata):
    write_json(
        out / "done.json",
        dict(
            status="pass",
            precision_certified=False,
            **metadata,
            files={f: digest((out / f).read_text()) for f in files},
        ),
    )
    return dict(status="pass", output=str(out), **metadata)


def run_risk_summary(spec_path, output):
    """Mean and median BEFORE argmin, sharing the exact raw risk bank."""
    spec = load_spec(spec_path)
    tasks = [t for t in resolved_tasks(spec) if t["method"]["name"] in {"reimherr", "wiesenfarth"}]
    if not tasks:
        raise DefinitionError("No R/W tasks in specification")
    out = fresh(output)
    write_json(out / "resolved.json", {"spec": spec, "runtime": runtime_fingerprint(spec), "tasks": tasks})
    results, banks = [], []
    try:
        model = model_for(spec)
        for task in tasks:
            raw = []
            with seed_scope(task["seed_scheme"]):
                mean, curves, _ = risk_matching(
                    model,
                    task["data"],
                    task["prior"],
                    task["baseline"],
                    TargetSpec.parse(task["target"]),
                    dict(task["method"], risk_aggregation="mean"),
                    np.array(task["candidates"]["values"]),
                    PosteriorProvider(model, task["inference"]),
                    task["seed"],
                    raw_risks=raw,
                )
            a = np.asarray(raw)
            grid = np.asarray(task["candidates"]["values"])
            med = np.median(a, axis=1)
            chosen = int(signed_minimum(grid, np.abs(med[1:] - med[0])))
            identity = dict(
                prior_id=task["prior_id"], target=task["target"]["id"], method=task["method"]["id"]
            )
            results.extend(
                [
                    {**identity, "aggregation": "mean", **mean},
                    {
                        **identity,
                        "aggregation": "median",
                        "epss": chosen,
                        "boundary_rate": float(chosen in (grid[0], grid[-1])),
                        "status": "matched",
                    },
                ]
            )
            banks.append(
                dict(
                    identity=identity,
                    grid=grid.tolist(),
                    raw=a.tolist(),
                    curves=curves,
                    risk_components=mean["risk_components"],
                )
            )
        pd.DataFrame(results).to_csv(out / "results.csv", index=False)
        write_json(out / "raw_risks.json", banks)
        return certify(out, ["resolved.json", "results.csv", "raw_risks.json"], rows=len(results))
    except Exception as e:
        write_json(out / "failure.json", {"type": type(e).__name__, "error": str(e)})
        raise

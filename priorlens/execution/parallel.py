"""Process-level parallelism across prior cells, never across an argmin or path."""

import gzip
import os
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import pandas as pd


def worker_count(requested, cells):
    if requested == 1 or cells == 1:
        return 1
    from joblib import cpu_count

    slots = cpu_count()
    if os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_CPUS_PER_TASK"):
        slots = min(slots, int(os.environ.get("SLURM_CPUS_PER_TASK") or 1))
    return min(requested, slots, cells)


def _block(request, chunk, directory):
    from priorlens.execution.compact import _run

    return _run(**dict(request, output=directory, workers=1), _chunk=chunk)


def _join_archives(parts, dest):
    for name in ("paths.csv.gz", "candidates.csv.gz"):
        with ExitStack() as stack:
            out = header = None
            for part in parts:
                path = part / name
                if not path.exists():
                    continue
                with gzip.open(path, "rb") as src:
                    first = src.readline()
                    if out is None:
                        out = stack.enter_context(gzip.open(dest / name, "wb", compresslevel=1))
                        header = first
                        out.write(first)
                    elif first != header:
                        raise ValueError("Incompatible archive columns: " + name)
                    copyfileobj(src, out)


def parallel_grid(request, methods, locs, count, dest, audit):
    from joblib import Parallel, delayed, parallel_config

    # Group adjacent cells so reusable path banks / enumeration tables are
    # built once per block. Small closed-form methods do not need tiny blocks.
    n = len(locs)
    chunks = []
    for method in methods:
        blocks = min(n, count)
        if len(methods) > 1 and method in ("lin", "curvature") and not request.get("adapter"):
            blocks = 1
        chunks.extend((method, i * n // blocks, (i + 1) * n // blocks) for i in range(blocks))
    archive = request.get("details", "summary") != "summary"
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(TemporaryDirectory(dir=dest))) if archive else None
        parts = [tmp / str(i) if archive else None for i in range(len(chunks))]
        try:
            with parallel_config(backend="loky", inner_max_num_threads=1):
                frames = Parallel(n_jobs=min(count, len(chunks)), batch_size=1)(
                    delayed(_block)(request, chunk, part) for chunk, part in zip(chunks, parts)
                )
        except Exception as exc:
            failed = getattr(exc, "priorlens_settings", {})
            audit.update(failed)
            raise
        for f in frames:  # submission order, regardless of completion order
            report = f.attrs.pop("settings")
            if "lupus_is18_cells" in report:
                audit.setdefault("lupus_is18_cells", []).extend(report["lupus_is18_cells"])
            for k in (
                "inference",
                "adapter_sha256",
                "stan_sha256",
                "posterior_propriety",
                "lin",
                "clarke",
                "moment",
                "moment_targets",
            ):
                if k in report:
                    audit[k] = report[k]
            for k in ("path_admissibility", "rules", "candidates"):
                for name, value in report[k].items():
                    if name in audit[k] and audit[k][name] != value:
                        raise RuntimeError(f"Grid blocks disagree on {name} {k}")
                    audit[k][name] = value  # count the shared paths once
            cfg = report.get("curvature")
            if cfg is not None:
                audit.setdefault("curvature", {}).update({k: v for k, v in cfg.items() if k != "cells"})
                if "cells" in cfg:
                    audit["curvature"].setdefault("cells", []).extend(cfg["cells"])
        frame = pd.concat(frames, ignore_index=True)
        if archive:
            _join_archives(parts, dest)
    audit["execution"]["workers"] = min(count, len(chunks))
    frame.attrs["settings"] = audit
    return frame

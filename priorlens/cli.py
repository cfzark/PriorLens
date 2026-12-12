"""Convenience facade plus access to the retained validated manifest CLI."""

import argparse
import json
import sys

from priorlens.api import epss, run, validate
from priorlens.core import native


def _method_args(argv, methods):
    """Expand a space-separated list without consuming the positional JSON file."""
    result = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        result.append(arg)
        i += 1
        if arg == "--":
            result.extend(argv[i:])
            break
        if arg == "--method" and i < len(argv) and argv[i] in methods:
            result.append(argv[i])
            i += 1
            while i < len(argv) and argv[i] in methods:
                result.extend(("--method", argv[i]))
                i += 1
    return result


def main():
    if len(sys.argv) > 1 and sys.argv[1] in {
        "plan",
        "run-task",
        "run-task-group",
        "merge",
        "calibrate-cp",
        "validate-spec",
    }:
        from priorlens.execution.cli import main as kernel_cli

        return kernel_cli()
    p = argparse.ArgumentParser(
        description="Estimate the effective prior sample size for your data.",
        epilog="Start with priorlens epss --help. See docs/architecture.md for task manifests and worker commands.",
    )
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
    easy = sub.add_parser("epss", help="Compare priors on one observed dataset")
    easy.add_argument("data", nargs="?")
    for key in ("config", "model", "output"):
        easy.add_argument("--" + key)
    easy.add_argument(
        "--target",
        type=lambda s: json.loads(s) if s.lstrip().startswith(("[", "{")) else s,
        help='One parameter name or a JSON joint target, e.g. ["a","b","c"]',
    )
    easy.add_argument(
        "--targets",
        type=json.loads,
        help='Multiple posterior-matching targets as JSON, e.g. \'["mu","sigma2",["mu","sigma2"]]\'',
    )
    from priorlens.presets import METHODS

    easy.add_argument(
        "--method",
        choices=list(METHODS),
        action="append",
        help="One or more methods, in output order. Default: coverage",
    )
    easy.add_argument("--location", type=float, nargs="+", metavar="NUMBER")
    easy.add_argument(
        "--location-grid",
        type=float,
        nargs="+",
        help="Evaluate these distinct values in this order; no interpolation",
    )
    easy.add_argument("--field", help="Prior parameter to vary, e.g. mu0 or loc.1")
    easy.add_argument("--step", type=float)
    easy.add_argument(
        "--reps", type=int, nargs="+", help="One shared count, or one count per method in order"
    )
    easy.add_argument(
        "--posterior-draws",
        type=int,
        help="Posterior sample points for target comparison (default 4096); not IS nodes or paths",
    )
    easy.add_argument("--sobol-power", type=int, help="Custom-model IS budget: use 2^power nodes per fit")
    easy.add_argument(
        "--stan-backend",
        choices=["importance", "nuts"],
        help="Custom Stan EPSS posterior engine (default importance)",
    )
    easy.add_argument(
        "--nuts-options",
        type=json.loads,
        help='JSON per-fit NUTS controls, e.g. \'{"chains":4,"sampling":1000}\'',
    )
    easy.add_argument(
        "--projections", type=int, help="Sliced Wasserstein direction count for custom models (default 64)"
    )
    easy.add_argument("--seed", type=int, help="Master seed for a new analysis (default 20260312)")
    easy.add_argument("--seed-scheme", choices=["sha256_64_v2", "sha256_32_v1"], help=argparse.SUPPRESS)
    easy.add_argument(
        "--lupus-count-cache",
        action="store_true",
        default=None,
        help="Reuse Lupus importance sampling fits for identical predictor and response counts",
    )
    easy.add_argument(
        "--school-batch",
        action="store_true",
        default=None,
        help="Batch posterior fits for observed subsets of the Eight Schools data",
    )
    easy.add_argument(
        "--workers", type=int, help="Maximum local processes across methods and prior settings (default 1)"
    )
    easy.add_argument("--invalid-path-policy", choices=["error", "redraw_whole_path"])
    easy.add_argument(
        "--baseline-truncation",
        type=lambda s: s if s == "auto" else json.loads(s),
        help='auto, false, or natural-scale bounds as JSON, e.g. {"mu":[-10,10]}',
    )
    easy.add_argument("--max-path-redraws", type=int, help="Maximum replacement proposals per path")
    easy.add_argument(
        "--candidates", type=int, nargs="+", help="Explicit candidate sizes (use YAML for per-method grids)"
    )
    easy.add_argument(
        "--details",
        choices=["summary", "paths", "candidates"],
        help="Optional path/candidate diagnostics in a fresh output directory",
    )
    easy.add_argument(
        "--epsilon-c", type=float, help="Built-in curvature weak-prior factor (>1; default 10000)"
    )
    easy.add_argument("--clarke-variant", choices=["full", "baseline_only", "each_own"])
    easy.add_argument("--clarke-alpha", type=float, help="Excluded mass for Clarke HDRs (default 0.05)")
    easy.add_argument("--lin-aggregation", choices=["select_then_average", "average_then_select"])
    easy.add_argument("--lin-estimator", choices=["analytic", "knn"])
    easy.add_argument("--clarke-estimator", choices=["analytic", "knn"])
    easy.add_argument(
        "--clarke-max-fits",
        type=int,
        help="Maximum numerical baseline multiset fits across the grid (default 5000)",
    )
    easy.add_argument(
        "--epsilon-prior", help="JSON/YAML file containing custom Morita weak-prior hyperparameters"
    )
    easy.add_argument("--stan-response", help="Stan predictive generated-quantity vector (default y_rep)")
    easy.add_argument(
        "--stan-prior-mean-field", help="Prior input field giving the full natural-coordinate mean for Morita"
    )
    easy.add_argument(
        "--stan-finite-moments",
        type=int,
        choices=[1, 2],
        help="User assertion for all compared target posteriors",
    )
    easy.add_argument("--cp-region", choices=["central", "knn_hdr"])
    easy.add_argument("--knn-k", type=int, help="Nearest-neighbour order for sample-based KL/HDR (default 5)")
    easy.add_argument("--risk-aggregation", choices=["mean", "median"])
    easy.add_argument("--moment-style", choices=["reimherr", "wiesenfarth"])
    easy.add_argument(
        "--reference", nargs="+", help="Moment reference: baseline_mean or numeric target coordinate(s)"
    )
    easy.add_argument("--sampling", choices=["bootstrap", "likelihood"])
    easy.add_argument("--loss", choices=["posterior_mse", "squared_mean"])
    easy.add_argument(
        "--varying-side", choices=["baseline", "target"], help="Vary baseline N+m or target N-m"
    )
    easy.add_argument("--theta-star", type=float, nargs="+", help="Full parameter for likelihood sampling")
    for name in ("run", "validate", "risk-summary", "posterior"):
        c = sub.add_parser(name)
        c.add_argument("--spec", required=True)
        if name != "validate":
            c.add_argument("--output", required=True, help="Fresh output directory")
        if name == "run":
            c.add_argument("--resume", action="store_true")
        if name == "posterior":
            c.add_argument(
                "--backend", choices=["importance", "general"], help="Override the posterior backend"
            )
    if len(sys.argv) == 1:
        p.print_help()
        return
    argv = sys.argv[1:]
    a = p.parse_args(_method_args(argv, METHODS) if argv[0] == "epss" else argv)
    if a.command == "epss":
        args = {k: v for k, v in vars(a).items() if k != "command" and v is not None}
        if "reps" in args and len(args["reps"]) == 1:
            args["reps"] = args["reps"][0]
        if "reference" in args:
            try:
                args["reference"] = (
                    "baseline_mean"
                    if args["reference"] == ["baseline_mean"]
                    else list(map(float, args["reference"]))
                )
            except ValueError:
                p.error("--reference expects baseline_mean or numeric target coordinate(s)")
        if "data" not in args and "config" not in args:
            p.error("epss requires data.json or --config")
        print(epss(**args).to_string(index=False))
        return
    if a.command == "validate":
        from pathlib import Path

        import yaml

        if yaml.safe_load(Path(a.spec).read_text()).get("workflow") == "posterior":
            from priorlens.inference.stan_posterior import validate_posterior

            result = validate_posterior(a.spec)
        else:
            tasks = validate(a.spec)
            result = {"tasks": len(tasks), "status": "valid"}
    elif a.command == "posterior":
        from priorlens.inference.stan_posterior import posterior

        result = posterior(a.spec, a.output, a.backend)
    elif a.command == "run":
        result = run(a.spec, a.output, a.resume)
        if hasattr(result, "to_string"):
            print(result.to_string(index=False))
            return
    else:
        from priorlens.execution.workflows import run_risk_summary

        result = run_risk_summary(a.spec, a.output)
    print(json.dumps(native(result), indent=2))

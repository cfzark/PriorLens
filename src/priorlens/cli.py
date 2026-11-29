"""Convenience facade plus access to the retained validated manifest CLI."""
import argparse
import json
import sys
from .api import run, validate
from prioreffect_v2.core import native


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
    if len(sys.argv) > 1 and sys.argv[1] in {'plan', 'run-task', 'run-task-group', 'merge', 'calibrate-cp', 'validate-spec'}:
        from prioreffect_v2.cli import main as kernel_cli
        return kernel_cli()
    p = argparse.ArgumentParser(description="Estimate the effective prior sample size for your data.",
        epilog="Start with: priorlens epss --help. Advanced research commands are documented in LEGACY.md.")
    sub = p.add_subparsers(dest='command', required=True, metavar="COMMAND")
    easy = sub.add_parser("epss", help="Compare priors on one observed dataset")
    easy.add_argument("data", nargs="?")
    for key in ("config","model","target","output"):
        easy.add_argument("--"+key)
    from .presets import METHODS
    easy.add_argument("--method", choices=list(METHODS), action="append",
                      help="One or more methods, in output order. Default: coverage")
    easy.add_argument("--location", type=float, nargs="+", metavar="NUMBER")
    easy.add_argument("--step", type=float)
    easy.add_argument("--reps", type=int)
    easy.add_argument("--moment-style", choices=["reimherr","wiesenfarth"])
    for name in ('run', 'validate', 'lin', 'risk-summary', 'posterior'):
        c = sub.add_parser(name)
        c.add_argument('--spec', required=True)
        if name != 'validate':
            c.add_argument('--output', required=True, help='Fresh output directory')
        if name == 'run':
            c.add_argument('--resume', action='store_true')
        if name == 'posterior':
            c.add_argument('--backend', choices=['importance', 'general'], help='Override the posterior backend')
    if len(sys.argv)==1:
        p.print_help()
        return
    argv = sys.argv[1:]
    a = p.parse_args(_method_args(argv,METHODS) if argv[0]=="epss" else argv)
    if a.command == "epss":
        from .easy import epss
        args = {k:v for k,v in vars(a).items() if k!="command" and v is not None}
        if "data" not in args and "config" not in args:
            p.error("epss requires data.json or --config")
        print(epss(**args).to_string(index=False))
        return
    if a.command == 'validate':
        import yaml
        from pathlib import Path
        if yaml.safe_load(Path(a.spec).read_text()).get('workflow') == 'posterior':
            from .stan_posterior import validate_posterior
            result = validate_posterior(a.spec)
        else:
            tasks = validate(a.spec)
            result = {'tasks': len(tasks), 'status': 'valid'}
    elif a.command == 'posterior':
        from .stan_posterior import posterior
        result = posterior(a.spec, a.output, a.backend)
    elif a.command == 'run':
        result = run(a.spec, a.output, a.resume)
    elif a.command == 'lin':
        from .workflows import run_lin
        result = run_lin(a.spec, a.output)
    else:
        from .workflows import run_risk_summary
        result = run_risk_summary(a.spec, a.output)
    print(json.dumps(native(result), indent=2))

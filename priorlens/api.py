"""Small stable facade, deliberately without hidden numerical changes."""
from pathlib import Path
from priorlens.execution.experiments import load_spec, resolved_tasks, prepare, run_task_group, merge


def validate(spec):
    """Resolve an advanced manifest into task definitions without fitting posteriors."""
    return resolved_tasks(load_spec(spec))


def run(spec, output=None, resume=False):
    """Run a public EPSS YAML through epss; version-1 task manifests retain their explicit contract."""
    import yaml
    with Path(spec).open(encoding="utf-8") as stream:
        header = yaml.safe_load(stream)
    if isinstance(header, dict) and "schema_version" not in header:
        if resume:
            raise ValueError("resume is available only for versioned task manifests")
        from priorlens.easy import epss
        return epss(config=spec, **({"output": output} if output is not None else {}))
    settings = load_spec(spec)
    return run_settings(settings, output, resume)


def run_settings(settings, output=None, resume=False):
    """Execute an already loaded specification through the common manifest runner."""
    settings = dict(settings)
    if output is not None:
        settings['output_root'] = str(Path(output).resolve())
    plan = prepare(settings, resume)
    if plan['n_pending']:
        run_task_group(plan['manifest'], list(range(plan['n_pending'])))
    return merge(settings['output_root'])

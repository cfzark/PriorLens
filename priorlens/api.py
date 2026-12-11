"""Small stable facade, deliberately without hidden numerical changes."""
from pathlib import Path
from priorlens.execution.experiments import load_spec, resolved_tasks, prepare, run_task_group, merge


def validate(spec):
    """Preview an advanced EPSS task manifest without fitting posteriors.

    Parameters
    ----------
    spec : path-like
        YAML file with schema_version 1, not a compact epss configuration.

    Returns
    -------
    list
        Resolved tasks. Validation checks the design, not posterior
        propriety or the accuracy of future numerical fits.
    """
    return resolved_tasks(load_spec(spec))


def run(spec, output=None, resume=False):
    """Run an EPSS analysis described by a YAML file.

    Parameters
    ----------
    spec : path-like
        A compact configuration or a versioned task manifest.
    output : path-like, optional
        Override the configured output directory.
    resume : bool, default False
        Resume an existing versioned run. Compact analyses need a new
        output directory and cannot be resumed.

    Returns
    -------
    pandas.DataFrame or dict
        Compact files return the same table as epss(config=spec).
        Versioned manifests write task results and return a merge report.
    """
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

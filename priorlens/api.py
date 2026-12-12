"""Python entry points for EPSS analyses and versioned task manifests."""

from pathlib import Path


def _read_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _config_options(path, settings):
    """Resolve only file names relative to the YAML, keeping inline data intact."""
    if not isinstance(settings, dict):
        raise ValueError("Expected a YAML mapping")
    base = Path(path).resolve().parent
    for key in ("data", "stan", "adapter", "output", "epsilon_prior"):
        if isinstance(settings.get(key), str):
            settings[key] = base / settings[key]
    return settings


def epss(data=None, *, config=None, **options):
    """Estimate effective prior sample size (EPSS) for one observed dataset.

    Start with a model and a prior setting. The default method compares
    posterior credible regions and reports the effect of the target prior
    relative to the baseline in units of observations.

    For example, ``epss({"y": [0.2, 0.4, -0.1]}, model="normal_known")``
    compares priors for a normal mean with known observation SD 1.

    Parameters
    ----------
    data : mapping or path-like, optional
        Observations as a dictionary or a JSON file. Include ``y`` and any
        aligned predictors or standard errors. May instead be set in config.
    config : path-like, optional
        Compact YAML file. Paths inside it are relative to the YAML file.
        Explicit Python arguments override configuration values.
    **options
        The most common keyword options are listed below. See docs/preset.md
        for method-specific controls and docs/general.md for custom models.

    Other Parameters
    ----------------
    model : str, optional
        Built-in preset: "normal_known", "beta_binomial", "poisson_gamma",
        "nig", "gaussian_scale", "eight_schools" or "lupus_logistic".
    method : str or list of str, default "coverage"
        "coverage" deletes observed units; "wasserstein" adds predictions.
        "moment" matches posterior risks. "lin" compares two posteriors
        by KL; "clarke" compares a posterior to a prior by KL. "curvature"
        matches prior information before observing responses.
    interest, baseline : mapping, optional
        Target prior and comparison prior. Presets supply defaults.
        Custom curvature matching uses a separate ``epsilon_prior``.
    field : str, optional
        Hyperparameter of the target prior to vary, e.g. "mean" for a
        normal mean prior. The preset specifies the default field.
    location : number or pair of numbers, optional
        One prior setting or an inclusive range. A range defaults to 100
        equal intervals; use ``step`` to set the spacing.
    location_grid : sequence of numbers, optional
        Exact prior settings in output order, instead of location and step.
    target : str, list or mapping, optional
        Parameter to compare. In the "nig" preset, ``target="mu"`` compares
        the marginal posteriors of the mean. Use ``target=["mu", "sigma2"]``
        for one joint EPSS.
        A mapping can specify transformations and coordinate scales.
    targets : list, optional
        Separate comparisons instead of one target. For example,
        ``targets=["mu", "sigma2"]`` requests two marginal EPSS estimates.
        If automatic candidate grids differ, run separately or specify a
        grid valid for every target.
    candidates : sequence of int or mapping, optional
        Increasing sample sizes or offsets, not prior settings. Coverage
        and Wasserstein take nonnegative magnitudes and try both signs.
        Moment and Lin take signed offsets. For several methods, supply
        grids keyed by method. Include zero except for Clarke, which
        uses positive sizes. Omit to use admissible preset defaults.
    cp_region : {"central", "knn_hdr"}, default "central"
        Compare central 95% intervals or joint rectangles, or estimate
        highest-density regions from nearest-neighbour distances.
    moment_style : {"reimherr", "wiesenfarth"}, default "reimherr"
        Compare posterior MSE on bootstrap samples or squared error of
        the posterior mean on simulated samples, respectively.
    lin_aggregation : {"select_then_average", "average_then_select"}, optional
        By default average pathwise selections. The alternative selects
        the candidate with the smallest mean KL divergence.
    reps : int or sequence of int, default 100
        Paths or risk replications per prior setting where applicable.
        A sequence follows method order, not prior-grid order.
    posterior_draws : int, default 4096
        Comparison points for sampled posterior representations, not the
        number of predictive paths, importance nodes or NUTS iterations.
    seed : int, default 20260312
        Master seed for the analysis.
    workers : int, default 1
        Local workers for eligible groups of settings. A single cell is
        serial. Direct Stan calls require one worker.
    baseline_truncation : "auto", mapping or False, default "auto"
        Bound recognized improper preset baselines in natural units.
        Supply bounds by parameter name or use False to keep the original
        prior. Check that all required posteriors and moments then exist.
    stan, adapter : path-like, optional
        Custom Stan model or trusted Python adapter. For direct Stan
        predictions, supply a response generator (default ``y_rep``).
    output : path-like, optional
        New directory for the summary and resolved settings.
    details : {"summary", "paths", "candidates"}, default "summary"
        With output, also save path selections where defined or the full
        candidate records. Moment matching selects after risk aggregation.

    Returns
    -------
    pandas.DataFrame
        One row per method, posterior target and prior setting. Read
        ``result["epss"]`` for estimates and ``result.attrs["settings"]``
        for the actual grids, prior support and numerical settings.

    Raises
    ------
    ValueError
        An option, grid or input format is invalid.
    DefinitionError
        The model, target, method or grid is incompatible.
    NumericalFailure
        A required numerical comparison cannot be resolved.

    Notes
    -----
    For coverage matching, a positive value means the target side used
    fewer observations at the best match, on average. Opposite signed
    selections can cancel. A negative estimate alone does not establish
    prior-data conflict.

    Automatic bounds change the baseline, not just the search range.
    Analytic Lin and Clarke do not support bounded flat baselines. Use a
    supported proper conjugate baseline or, for full KL, a kNN estimator.

    Examples
    --------
    Generate 20 observations with known standard deviation 1. Compare
    a normal mean prior of variance 0.2 with the bounded flat baseline.
    The result means the target side used 4.7 fewer observations on
    average, not that any individual path deleted a fractional row.

    >>> import numpy as np
    >>> from priorlens import epss
    >>> data = {"y": np.random.default_rng(42).normal(size=20).tolist()}
    >>> result = epss(data, model="normal_known", location=0, seed=42)
    >>> round(float(result["epss"].iloc[0]), 1)
    4.7

    Change the prior mean, keeping the data fixed. Each of the three
    settings gives one estimate per method. Ten paths suffice to try
    the interface, not to assess Monte Carlo stability.

    >>> sweep = epss(data, model="normal_known", location_grid=[-1, 0, 1],
    ...              method=["coverage", "wasserstein"], reps=10, seed=42)
    >>> len(sweep)
    6
    """
    settings = _config_options(config, _read_yaml(config)) if config else {}
    if data is not None:
        options["data"] = data
    return _analyze(settings, options)


def _analyze(settings, options):
    """Merge caller overrides before loading optional weak-prior parameters."""
    from priorlens.execution.compact import _run

    if "targets" in options and "target" not in options:
        settings.pop("target", None)
    if "target" in options and "targets" not in options:
        settings.pop("targets", None)
    if "location_grid" in options and "location" not in options:
        settings.pop("location", None)
        settings.pop("step", None)
    if "location" in options and "location_grid" not in options:
        settings.pop("location_grid", None)
    settings.update(options)
    if isinstance(settings.get("epsilon_prior"), (str, Path)):
        settings["epsilon_prior"] = _read_yaml(settings["epsilon_prior"])
    if any(str(k).startswith("_") for k in settings):
        raise ValueError("Private execution options cannot be supplied")
    return _run(**settings)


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
    from priorlens.execution.experiments import load_spec, resolved_tasks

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
    header = _read_yaml(spec)
    if isinstance(header, dict) and "schema_version" not in header:
        if resume:
            raise ValueError("resume is available only for versioned task manifests")
        options = {"output": output} if output is not None else {}
        return _analyze(_config_options(spec, header), options)
    from priorlens.execution.experiments import load_spec

    settings = load_spec(spec)
    return run_settings(settings, output, resume)


def run_settings(settings, output=None, resume=False):
    """Execute an already loaded specification through the common manifest runner."""
    from priorlens.execution.experiments import merge, prepare, run_task_group

    settings = dict(settings)
    if output is not None:
        settings["output_root"] = str(Path(output).resolve())
    plan = prepare(settings, resume)
    if plan["n_pending"]:
        run_task_group(plan["manifest"], list(range(plan["n_pending"])))
    return merge(settings["output_root"])

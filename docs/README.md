# Documentation guide

Choose the entry point by the result you need. The YAML formats are not interchangeable.

| I want to… | Start here | What I get |
|---|---|---|
| Compare priors for my observations | [Using `epss()`](compact_api.md), [observed-data recipes](cases.md), or [custom Stan](general_tutorial.md#compact-stan-experiments-without-a-python-adapter) | Estimates by method, target and prior, with optional path and candidate records |
| Plan or resume an advanced experiment | [Manifest configuration](configuration.md) | Resolved tasks, per-task results and a verified merge |
| Fit posteriors without computing EPSS | [Stan posterior command](stan_posterior.md) | Posterior summaries and numerical diagnostics, no matching paths |
| Change the implementation | [Source layout and ownership](architecture.md) | Where priors, fits, paths, losses, selection and replay are defined |

For a worked introduction, see the [conjugate notebook](../notebooks/conjugate_epss.ipynb).
Built-in compact examples need neither a manifest nor a Stan compiler.

1. [Install and execute](installation.md).
2. Choose [model names and priors](models.md).
3. Declare [data, targets and grids](configuration.md).
4. Select [method presets](methods/index.md) and their [options](options.md).
5. Choose [posterior computation](posterior.md) and [pseudo-data sampling](sampling.md).
6. Read [outputs and diagnostics](diagnostics.md).
7. Explore [costs](complexity.md), [architecture](architecture.md) and [references](references.md).

For your first estimate, run the [Gaussian quick start](../README.md#quick-start).

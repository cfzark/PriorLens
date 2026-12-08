# Architecture and extension

All installed code belongs to one Python package, [priorlens](../priorlens/).
Users call `from priorlens import epss` or `priorlens epss`; neither requires a
research checkout. The advanced public entry points (`run`, `validate`,
`posterior`) also remain available from `priorlens`.

| Where to look inside `priorlens/` | What it owns |
|---|---|
| [easy.py](../priorlens/easy.py), [presets.py](../priorlens/presets.py), [api.py](../priorlens/api.py), [cli.py](../priorlens/cli.py) | User arguments, defaults, Python and command-line entry points |
| [core.py](../priorlens/core.py), [models/](../priorlens/models/) | Target coordinates, errors, seeds, model likelihoods and priors |
| [inference/](../priorlens/inference/) | Fit a posterior: quadrature, importance sampling, Stan resources and model-specific acceleration |
| [matching/](../priorlens/matching/) | Construct pseudo-data paths and credible regions, compute discrepancies, apply selection and tie rules |
| [methods/](../priorlens/methods/) | Compose those operations into individual EPSS methods and resolve method presets |
| [execution/](../priorlens/execution/) | Plan tasks, distribute work, save path/candidate details and recover runs |
| [replay/](../priorlens/replay/) | Reproduce paper-specific numerical settings and random streams |

For Jones, start at [methods/wasserstein.py](../priorlens/methods/wasserstein.py):
it selects the predictive paths and numerical settings. The shared
[two-arm evaluator](../priorlens/matching/bidirectional.py) fits the candidate
posteriors; the [losses module](../priorlens/matching/losses.py) defines the
Wasserstein distance. For Morita, start at
[methods/curvature.py](../priorlens/methods/curvature.py). Its
[model-specific presets](../priorlens/methods/morita_presets.py) implement
different information criteria, not successive software versions.

The old top-level kernel namespaces are not installed. For example, adapter
authors can import `TargetSpec`, `BuiltinModel` and `PosteriorProvider`
directly from `priorlens`. The advanced runner
fingerprints the installed source tree: start a new run under this layout
rather than mixing it with tasks from an old manifest.

## Adding components

For posterior-only models, use the [Stan interface](stan_posterior.md). For
general EPSS models, implement the [adapter contract](general_tutorial.md). For an
accelerator, compare full candidate objectives, pathwise selections and
diagnostics against the reference on a fixed data bank.

Cache identity includes model, data, prior, target definitions, grid and
numerical settings. A region defines its own-posterior mass, cross-probability,
density coordinates and boundary-tie handling. A method defines its data law,
loss, aggregation order, sign and tie rule.

source_map.json records retained source provenance and integration changes;
release_manifest.json inventories the current distribution.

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

## Trace one compact analysis

1. [`epss`](../priorlens/easy.py) merges explicit arguments with the compact YAML. [Setup](../priorlens/execution/compact_setup.py) resolves the model, targets, prior grid and numerical controls. [Baseline support](../priorlens/models/baseline_support.py) resolves any automatic bounds once, not per subset.
2. [The compact runner](../priorlens/execution/compact.py) sets up each method. [Path preparation](../priorlens/execution/compact_paths.py) handles CP deletion and nested moment admissibility across the full prior grid. Jones and Lin build predictive banks; these are not deletion paths.
3. A [posterior provider](../priorlens/inference/provider.py) or model-specific backend fits the required posteriors. Methods project them to their targets and score candidates. Comparing a marginal and a joint target does not inherently require two posterior fits.
4. Each method selects before or after aggregation according to its definition. [Detail writers](../priorlens/execution/details.py) archive the comparisons. The runner returns a DataFrame and, when requested, saves it with resolved settings.

## Where does a scientific change belong?

| Change | Owner |
|---|---|
| Unbounded scalar conjugate posterior updates | [Scalar conjugacy](../priorlens/models/scalar_conjugacy.py), shared by fitted models, analytic CP and Lin. Preserve historical rounding where it affects replay. Bounded laws use a separate inference route. |
| CP matching | [Compact deletion](../priorlens/methods/coverage.py) owns signs and paired subsets. Region estimators supply reciprocal probabilities; [`coverage_terms`](../priorlens/matching/losses.py) turns them into a loss. |
| Jones augmentation or Wasserstein geometry | [Jones entry](../priorlens/methods/wasserstein.py), [two-arm evaluation](../priorlens/matching/bidirectional.py), [distances](../priorlens/matching/losses.py) |
| Moment risk and reduction | [Moment method](../priorlens/methods/moment.py) and [risk components](../priorlens/matching/risk_components.py). Compact Lupus uses median risk; the manifest estimator uses mean risk. |
| Lin or Clarke KL | [Lin](../priorlens/methods/lin_kl.py) and [Clarke](../priorlens/methods/clarke_exact.py) own different comparison experiments. Their numerical KL uses [one kNN implementation](../priorlens/matching/neighbors.py); its HDR estimator is not a KL loss. |
| Morita curvature | [Method and custom block calculation](../priorlens/methods/curvature.py), [model-specific formulas](../priorlens/methods/morita_presets.py) |
| Paper-specific streams or candidate ranges | [Replay settings](../priorlens/replay/compact_settings.py). Section 5 uses the dataset and prior pair from the paper design. Do not turn an archived setting into a new user default. |

The advanced [registry](../priorlens/methods/registry.py) validates and dispatches manifest presets; it is not a second implementation of moment or Clarke matching. Advanced runs fingerprint the implementation: start a fresh output directory when the installed source changes.

## Adding components

Use the [adapter contract](general.md#adapter) for custom row operations or predictive generation.
See [method definitions](methods.md) and [advanced entry points](#advanced-entry-points) for the matching and fit-only workflows.
To validate a new accelerator, compare candidate objectives, pathwise selections
and diagnostics against the reference using the same data and paths.

Cache identity includes model, data, prior, target definitions, grid and
numerical settings. A region defines its own-posterior mass, cross-probability,
density coordinates and boundary-tie handling. A method defines its data law,
loss, aggregation order, sign and tie rule.

The [release inventory](../release_manifest.json) records checksums for the shipped sources and reference inputs.

## Advanced entry points

The compact `epss` interface compares priors for one observed dataset. For explicit task manifests, use `priorlens run --spec` and start from the [manifest example](../configs/risk_components_smoke.yaml). Its YAML defines a model, data, prior pair, targets, candidate semantics, method presets and backend. Keep a stable installation for a run. To fit Stan posteriors without EPSS, use the separate [posterior-only YAML](../examples/lupus_stan/posterior.yaml):

```bash
priorlens posterior --spec examples/lupus_stan/posterior.yaml --output results/lupus_posterior
```

Use `--backend importance` for the BridgeStan route. Use a fresh output directory and check diagnostics before interpreting either fit. For EPSS output, keep the resolved settings and compare numerical diagnostics, losses and selected candidates at the same seeds when changing budgets.

<details>
<summary>Batch execution</summary>

### Batch execution

On a Slurm cluster, submit a manifest-based analysis with the generic worker:

```bash
sbatch --account=YOUR_ACCOUNT --cpus-per-task=1 --mem=4G --time=00:20:00 \
  --export=ALL,SPEC=configs/risk_components_smoke.yaml,OUTPUT=results/nig_batch \
  tools/run_slurm.sh
```

Use the same installed version for every task in a batch. The runner checks
the numerical runtime against the original plan.

For task-level scheduling, plan the run, execute each task group and then merge:

```bash
priorlens plan --spec configs/risk_components_smoke.yaml
priorlens run-task-group --manifest results/fixtures/risk_components_smoke/manifest.tsv --group-index 0 --group-size 10
priorlens merge --root results/fixtures/risk_components_smoke
```

The second command runs group 0. Run all remaining groups before merging.
For independent serial workers, set `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=1`. Use `priorlens run --resume` with the original specification
to continue a partially completed run.

</details>

For the advanced configuration schema, see [manifest configuration](configuration.md) and the [method option catalog](options.md).

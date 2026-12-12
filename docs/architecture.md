# Architecture and extension

All installed code belongs to one Python package, [priorlens](../priorlens/).
Use `from priorlens import epss` in Python or `priorlens epss` in a terminal. The advanced public entry points (`run`, `validate`,
`posterior`) also remain available from `priorlens`.

| Where to look inside `priorlens/` | What it owns |
|---|---|
| [presets.py](../priorlens/presets.py), [api.py](../priorlens/api.py), [cli.py](../priorlens/cli.py) | User arguments, defaults, Python and command-line entry points |
| [core.py](../priorlens/core.py), [models/](../priorlens/models/) | Target coordinates, errors, seeds, model likelihoods and priors |
| [inference/](../priorlens/inference/) | Fit a posterior: quadrature, importance sampling, Stan resources and model-specific acceleration |
| [matching/](../priorlens/matching/) | Construct pseudo-data paths and credible regions, compute discrepancies, apply selection and tie rules |
| [methods/](../priorlens/methods/) | Compose those operations into individual EPSS methods and resolve method presets |
| [execution/](../priorlens/execution/) | Plan tasks, distribute work, save path/candidate details and recover runs |

## Trace one compact analysis

1. [`epss` and `run`](../priorlens/api.py) share the compact YAML reader. Explicit arguments override the file. Numerical backends load on demand.
2. [`resolve_request`](../priorlens/execution/compact_setup.py) builds an analysis plan with the targets, full prior grid, budgets and seeds. [Baseline support](../priorlens/models/baseline_support.py) resolves automatic bounds once for that grid.
3. [`_run_cells`](../priorlens/execution/compact.py) chooses local or parallel execution. Each worker sees the full grid. Each `_MethodRun` prepares its candidates and [paths](../priorlens/execution/compact_paths.py) before visiting individual prior locations.
4. `evaluate_cell` calls the selected method for one location. The [posterior provider](../priorlens/inference/provider.py) can reuse a fit across targets. Each method determines when to aggregate and how to [break ties](../priorlens/matching/selection.py).
5. `_collect_results` builds rows in target order. [Detail writers](../priorlens/execution/details.py) archive paths and candidates when requested. The main process returns a DataFrame and saves it with the resolved settings if an output directory was supplied.

## Where does a scientific change belong?

| Change | Owner |
|---|---|
| Unbounded scalar conjugate posterior updates | [Scalar conjugacy](../priorlens/models/scalar_conjugacy.py), shared by fitted models, analytic CP and Lin. Keep the order of floating-point operations stable for reproducible comparisons. Bounded laws use a separate inference route. |
| CP matching | [Compact deletion](../priorlens/methods/coverage.py) owns signs and paired subsets. Region estimators supply reciprocal probabilities; [`coverage_terms`](../priorlens/matching/losses.py) turns them into a loss. |
| Jones augmentation or Wasserstein geometry | [Jones entry](../priorlens/methods/wasserstein.py), [two-arm evaluation](../priorlens/matching/bidirectional.py), [distances](../priorlens/matching/losses.py) |
| Moment risk and reduction | [Moment method](../priorlens/methods/moment.py) and [risk components](../priorlens/matching/risk_components.py). Both entries use `risk_aggregation`: median for the logistic preset, mean otherwise. Set it explicitly to override. |
| Lin or Clarke KL | [Lin](../priorlens/methods/lin.py) and [Clarke](../priorlens/methods/clarke.py) own different comparison experiments. Their numerical KL uses [one kNN implementation](../priorlens/matching/neighbors.py); its HDR estimator is not a KL loss. |
| Morita curvature | [Method and custom block calculation](../priorlens/methods/curvature.py), [model-specific formulas](../priorlens/methods/morita_presets.py) |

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

Run `python -m unittest discover -s tests` from the repository root after making
changes. GitHub Actions runs the same command on pushes and pull requests.
The suite includes executable docstrings, local documentation links, section
anchors, parameter coverage and example inputs.

For a quick check of one method, run `python -m unittest tests.methods.test_cp`
or `python -m unittest tests.methods.test_wasserstein`. Run
`python -m unittest tests.test_docstrings` to check just the docstring examples.

## Advanced entry points

For ordinary analyses, set only `seed`. The following settings control how PriorLens derives the random streams used by each method.

### `seed_scheme`

The default `sha256_64_v2` derives 64-bit seeds. Use `sha256_32_v1` only to reproduce a run that used 32-bit streams.

### `method_seeds`

Optional per-method unsigned 64-bit seeds for replaying a saved analysis. Unlisted methods use `seed`.

## Running a configuration

For a compact YAML file, use [the public options](preset.md) with `epss(config=...)`, `run(path, output)` or `priorlens run --spec`. These interfaces share the same numerical defaults.

Task manifests declare `schema_version: 1`. They support named targets, per-method candidate grids and resuming incomplete runs. See the [risk components example](../examples/advanced/risk_components.yaml) and the [school-specific example](#school-specific-effects). Run manifests with `priorlens.run` or `priorlens run --spec` on Linux, macOS or [WSL](installation.md#windows-limitations).

To fit Stan posteriors without EPSS, use the separate [posterior-only YAML](../examples/advanced/lupus/posterior.yaml):

```bash
priorlens posterior --spec examples/advanced/lupus/posterior.yaml --output results/lupus_posterior
```

Use `--backend importance` for the BridgeStan route. Use a fresh output directory and check diagnostics before interpreting either fit. For EPSS output, keep the resolved settings and compare numerical diagnostics, losses and selected candidates at the same seeds when changing budgets.

## School-specific effects

The [Eight Schools manifest](../examples/advanced/focal_school.yaml) compares the **marginal effect of school 1**, `theta[1]`, on its original scale. Both priors use an independent Normal(0, 25^2) prior on the population mean. The half-t prior on the population SD has four degrees of freedom and scale 6 under the target prior or 25 under the baseline.

Run these commands from the repository root with a fresh output directory.

```bash
priorlens validate --spec examples/advanced/focal_school.yaml
priorlens run --spec examples/advanced/focal_school.yaml --output results/advanced/focal_school
```

Read `epss` in `results/advanced/focal_school/selected.csv` in units of **other schools**. School 1 always appears once with its observed estimate 28 and standard error 15. To study another school, change `theta[1]` and `focal_unit_id: school_1` together to match the same original row, and update the target ID.

Each of 16 demonstration paths orders the other seven schools without replacement. Both arms use the same nested subsets, deleting 0 through 7 other schools. For each path, [CP](methods.md#coverage) minimizes the H1 loss using reciprocal coverage of 95% equal-tail intervals. Exact ties favor fewer deletions, then opposite signs cancel. The reported EPSS averages the signed selections. A positive sign indicates deletion under the target prior. Increase `paths` and vary `seed` to assess Monte Carlo stability.

<details>
<summary>Batch execution and manifest method options</summary>

### Batch execution

Use the same installed version for every task in a batch. The runner checks
the numerical runtime against the original plan.

For task-level scheduling, plan the run, execute each task group and then merge:

```bash
priorlens plan --spec examples/advanced/risk_components.yaml
priorlens run-task-group --manifest results/advanced/risk_components/manifest.tsv --group-index 0 --group-size 10
priorlens merge --root results/advanced/risk_components
```

Group 0 covers all four tasks in this example. For larger runs, execute every group before merging.
For independent serial workers, set `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=1`. Use `priorlens run --resume` with the original specification
to continue a partially completed run.

### Manifest method options

These keys belong in entries under `methods` in the advanced manifest. See the [risk components example](../examples/advanced/risk_components.yaml) for the YAML structure and the [resolver](../priorlens/methods/registry.py) for accepted values. The compact interface has its own [preset](preset.md) and [general](general.md) parameters.

#### Identity and scope

| Keys | Meaning |
|---|---|
| `preset` | Registered method preset |
| `id` | Unique configured-method identifier |
| `name` | Family populated by the preset |
| `targets` | Target IDs evaluated by this method |
| `candidates` | Method-local values, unit and meaning |
| `paths` | Jones/CP/Lin path count |
| `posterior_draws` | Draw count for sampled target representations |
| `path_group` | Shared path-bank identity for compatible generic constructions |
| `focal_protocol` | fixed_observed_anchor_v1 for focal Schools |

#### Jones/CP paths and selection

| Keys | Values / meaning |
|---|---|
| `scheme` | Fixed by the method: Jones augments, CP deletes observed units without replacement. |
| `tie` | Fixed by the method: Jones prefers the positive arm on equal minima; CP splits opposite signs after minimizing absolute size. |
| `invalid_path_policy` | In the compact interface use error or redraw_whole_path; see [compact path policy](preset.md#invalid_path_policy). The advanced subsample runner uses error. |
| `max_path_redraws` | Maximum whole-path attempts |

#### Jones distance

| Keys | Values / meaning |
|---|---|
| `quantile_grid_size` | Analytic-PPF integration points (default `2000`). Cloud calculations use a fixed `256`-point grid. |
| `integration_rule` | quantile / empirical_sort (equal-size uniform clouds) |
| `squared` | Square the calculated distance |
| `projections` | Joint sliced-W2 direction count, default 64 unless explicitly specified |
| `projection_rule` | random (unit sphere) / nig (2D half-step angles) / auto (nig in 2D, random above 2D) |
| `projection_seed` | Random-direction seed |

#### CP regions and objectives

| Keys | Values / meaning |
|---|---|
| `region` | equal_tail / central / pdf_hdr / exact_density / kde; a target-ID mapping is also accepted |
| `alphas` | Tail-probability vector, usually [.05] |
| `alpha_weights` | Nonnegative level weights, normalized in the objective |
| `quantile_rule` | weighted_cdf / numpy_linear (uniform weights) |
| `loss_family` | `historical` selects the fixed H1 reciprocal coverage loss for CP |
| `gap_weight` | Fixed to 1 for CP |
| `cap_nominal` | Fixed to false for CP; use uncapped coverages |
| `cache_regions` | Reuse prepared regions |
| `delta` | Absolute-adequacy tolerance |
| `delta_artifact` | Setting-matched no-conflict calibration file |
| `secondary` | gap / min_m among adequate candidates |

H1 uses `gap_weight=1` and `cap_nominal=false`.
See [CP](methods.md#coverage) for formulas and region definitions.

#### Lin

`lin_aggregation`: `select_then_average` (default) or
`average_then_select` for `lin_kl_predictive`. Its numeric budget is `paths`;
the signed grid must lie strictly between −N and N.

Candidate meaning: informative_fresh_size_reduction. See [Lin](methods.md#lin).

#### Moment matching (Reimherr and Wiesenfarth)

| Keys | Values / meaning |
|---|---|
| `risk` | posterior_mse / squared_mean / posterior_variance |
| `risk_reps` | Risk pseudo-datasets per size |
| `sampling` | bootstrap / likelihood |
| `reference_rule` | `baseline_posterior_mean` (default) averages the target under the baseline posterior. `plugin_estimate` evaluates the target at a parameter estimate. |
| `theta_star` | Natural-parameter plug-in vector |
| `target_reference` | Reference vector in target coordinates |
| `risk_moments` | `marginal` (default) uses coordinate-wise moments. `joint_measure` computes the risk from the posterior measure of the full target. |
| `risk_coupling` | `nested` (default) reuses prefixes. `shared_by_size` and `independent` use separate draws for each size. |
| `risk_data_seed` | Unsigned 64-bit seed for shared pseudo-data |
| `risk_invalid_policy` | error / redraw_baseline_proper (NIG bootstrap) |
| `risk_max_redraws` | Redraw cap (default `1000`) |

With `plugin_estimate`, specify `theta_star` when a multivariate model needs a plug-in estimate. An explicit `target_reference` overrides the reference in target coordinates. The previous names `legacy_plugin` and `legacy_joint` are accepted as aliases for `plugin_estimate` and `joint_measure`, respectively.

`risk-summary` reduces the same raw bank by mean and median before matching.

#### Clarke

| Keys | Values / meaning |
|---|---|
| `truncated` | Full KL / common-region truncated KL |
| `clarke_variant` | The `clarke_empirical_exact` preset accepts `full`, `baseline_only` or `each_own`. Common-region presets use `region` instead. |
| `region` | hdr / central, optionally by target |
| `alpha` | Region tail probability (default `0.05`). |
| `density_engine` | exact_density / kde |
| `max_candidates` | Exhaustive-enumeration bound |
| `central_tkl_orders` | Increasing integration orders |
| `central_tkl_tolerance` | Integration tolerance (default `1e-6`) |
| `quantile_rule` | weighted_cdf / numpy_linear for central regions |

The feasible candidate set and exclusions are recorded.

#### Morita

| Keys | Values / meaning |
|---|---|
| `epsilon_prior` | Explicit epsilon prior for generic curvature |
| `hessian_step` | Finite-difference step for generic curvature |
| `prior_predictive_reps` | Monte Carlo budget for the applicable information construction |
| `epsilon_c` | Versioned epsilon variance inflation |
| `morita_design` | new_schools_empirical_s for Schools Case2 |
| `moment_tolerance` | Schools covariance numerical tolerance |

Versioned presets construct their epsilon priors from epsilon_c.
See [Morita](methods.md#curvature) for model/target definitions.

</details>

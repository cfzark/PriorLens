# Architecture

## Overview

PriorLens separates statistical models, posterior inference and matching rules so that different [EPSS methods](methods.md) can share the same computational components.

```mermaid
flowchart TD
    A["Python API / CLI"] --> B["Configuration & validation"]
    B --> C["Execution plan"]
    C --> D["Models"]
    C --> E["EPSS methods"]
    D --> F["Posterior inference"]
    E --> F
    E --> G["Matching & selection"]
    F --> G
    G --> H["Results & diagnostics"]
```

### Package structure

| Inside [`priorlens/`](../priorlens/) | Responsibility |
| --- | --- |
| [api.py](../priorlens/api.py), [cli.py](../priorlens/cli.py), [presets.py](../priorlens/presets.py) | Python and command-line entry points, model defaults and method names |
| [execution/](../priorlens/execution/) | Validate requests, schedule work, collect outputs and resume manifest runs |
| [core.py](../priorlens/core.py), [models/](../priorlens/models/) | Define target coordinates, random streams, errors, likelihoods and priors |
| [inference/](../priorlens/inference/) | Fit posteriors with model-specific solvers, quadrature, importance sampling or Stan |
| [methods/](../priorlens/methods/) | Define the comparison experiment and aggregation order for each EPSS method |
| [matching/](../priorlens/matching/) | Generate paths, construct credible regions, compute discrepancies and resolve ties |

## How `epss()` works

### Execution flow

1. **Read the request.** [`epss()`](../priorlens/api.py) accepts Python arguments or compact YAML. Explicit arguments override file settings. [Preset](preset.md) and [General](general.md) share this interface.
2. **Plan the full grid.** [`resolve_request`](../priorlens/execution/compact_setup.py) resolves targets, priors, budgets and seeds. [Automatic baseline bounds](../priorlens/models/baseline_support.py) use the full prior grid so every location has the same baseline.
3. **Evaluate each method.** [`_MethodRun`](../priorlens/execution/compact.py) prepares the candidate grid and any shared paths. `evaluate_cell` evaluates one prior setting and returns results in target order. For instance, coverage selects a signed size on each path before averaging. Moment matching summarizes risks before selecting a size.
4. **Collect results.** The returned DataFrame carries the resolved settings in `result.attrs["settings"]`. With `output`, the main process writes `epss.csv` and `settings.json` to a fresh directory. [Detail writers](../priorlens/execution/details.py) can also save `paths.csv.gz` and `candidates.csv.gz`.

### Parallelism and reproducibility

The [scheduler](../priorlens/execution/parallel.py) partitions work by method and contiguous blocks of prior settings. Each worker resolves the full grid, then evaluates its assigned block. A worker keeps all candidates for a path together. The main process collects blocks in submission order.

Seeds come from the analysis request. For example, [coverage](../priorlens/execution/compact_paths.py) generates deletion orders once per block from the method seed. Both arms use the same retained observations, and other blocks can reconstruct the same orders. [Parallel tests](../tests/execution/test_parallel.py) compare estimates and saved details across worker counts.

Use [`workers`](preset.md#workers) to limit local processes. Direct Stan calls without a Python adapter require `workers=1`.

### Posterior reuse

A [`PosteriorProvider`](../priorlens/inference/provider.py) belongs to one model. Its standard cache key includes the data, prior, inference settings, seed and any proposal anchor. A fit can serve several targets because projection happens after fitting. Changing the target or candidate grid alone leaves this key unchanged. Deterministic Eight Schools fits can also use a data-based cache that omits the seed.

## Method implementations

| `method` | Entry point and supporting code |
| --- | --- |
| [`coverage`](methods.md#coverage) | [Paired deletion](../priorlens/methods/coverage.py) for `epss()`, [two-arm matching](../priorlens/matching/bidirectional.py) for manifests, [reciprocal coverage loss](../priorlens/matching/losses.py) |
| [`wasserstein`](methods.md#wasserstein) | [Jones method](../priorlens/methods/wasserstein.py), [predictive augmentation](../priorlens/matching/paths.py), [Wasserstein distances](../priorlens/matching/losses.py) |
| [`moment`](methods.md#moment) | [Risk aggregation and selection](../priorlens/methods/moment.py), [sampling and reference rules](../priorlens/matching/risk_components.py) |
| [`lin`](methods.md#lin) | [Predictive KL matching](../priorlens/methods/lin.py), [nearest-neighbor estimates](../priorlens/matching/neighbors.py) |
| [`clarke`](methods.md#clarke) | [Empirical multiset search](../priorlens/methods/clarke.py), [truncated KL integration](../priorlens/matching/central_tkl.py) |
| [`curvature`](methods.md#curvature) | [Generic block curvature](../priorlens/methods/curvature.py), [model-specific Morita formulas](../priorlens/methods/morita_presets.py) |

Shared [scalar conjugate updates](../priorlens/models/scalar_conjugacy.py) support unbounded models. [Bounded posteriors](../priorlens/inference/bounded.py) use a separate inference path. Check [selection rules](../priorlens/matching/selection.py) when changing tie handling.

## Extending PriorLens

- **Custom model.** Supply [Stan code](general.md#stan) or use a [Python adapter](general.md#adapter) for custom resampling and prediction.
- **New method.** Implement the comparison and selection rules in [methods/](../priorlens/methods/). Expose the method through [presets.py](../priorlens/presets.py) and [`_MethodRun`](../priorlens/execution/compact.py). For task manifests, add a [registered preset](../priorlens/methods/registry.py) and [budget checks](../priorlens/execution/experiments.py).
- **Faster implementation.** Fix the data, priors, seeds and paths. Compare candidate losses, pathwise selections and diagnostics against the reference implementation.

Run the [test suite](../tests/) from the repository root after making changes.

```bash
python -m unittest discover -s tests
```

## Advanced reference

<a name="running-a-configuration"></a>
<details>
<summary>Running a configuration · Compact YAML and task manifests</summary>

| Feature | Compact configuration | Task manifest |
| --- | --- | --- |
| Python entry | `epss(config=path)` or `run(path)` | `validate(path)`, then `run(path)` |
| YAML | [Built-in](preset.md) or [custom](general.md) model options | `schema_version: 1` with named targets and method presets |
| Multiple targets | `targets` for coverage, Wasserstein and moment matching | Each method can select its own target IDs |
| Scheduling | Local processes via `workers` | Independently scheduled tasks or groups |
| Resume | Use a fresh output directory | Resume incomplete tasks in the original directory |
| Result | DataFrame and optional `epss.csv` | Merge report and `selected.csv` |

To fit the slope alone, use `epss(config="examples/advanced/adapter.yaml")`. The [regression manifest](../examples/advanced/regression.yaml) evaluates the intercept, the slope and their joint distribution with four method presets. That gives 12 tasks for one prior setting.

From the repository root on Linux, macOS or [WSL](installation.md#windows-limitations), validate the design and run it in a fresh directory.

```bash
priorlens validate --spec examples/advanced/regression.yaml
priorlens run --spec examples/advanced/regression.yaml --output results/regression
```

Read `results/regression/selected.csv`. The example uses `run_mode: smoke` with small budgets to check the workflow. For a study, use `run_mode: production`, specify the [required budgets](#manifest-method-options) and check numerical stability. Validation alone cannot establish posterior propriety or Monte Carlo accuracy.

</details>

<a name="posterior-fitting"></a>
<details>
<summary>Posterior fitting without EPSS</summary>

To fit Stan models without calculating EPSS, use `priorlens.posterior` or `priorlens posterior --help`. The [posterior specification](../priorlens/inference/stan_posterior.py) requires `schema_version: 1` and `workflow: posterior`. Choose `--backend importance` for BridgeStan or `--backend general` for CmdStan NUTS.

</details>

<a name="random-seeds"></a>
<details>
<summary>Random seeds and reproducibility</summary>

Use `seed` for routine analyses. The compact interface accepts an unsigned 32-bit integer.

### `seed_scheme`

Both compact configurations and manifests default to `sha256_64_v2` for derived seeds. Use `sha256_32_v1` to replay older runs that used 32-bit streams.

### `method_seeds`

In compact configurations, supply a mapping from selected method keys to unsigned 64-bit seeds. For example, `method_seeds={"coverage": 42}` overrides only the coverage seed. Other methods use `seed`.

</details>

<a name="batch-execution"></a>
<details>
<summary>Batch execution and recovery</summary>

The [regression manifest](../examples/advanced/regression.yaml) sets `output_root` to `results/advanced/regression`. Run these commands from the repository root with a fresh output directory. Use the same installed version for every task.

```bash
priorlens plan --spec examples/advanced/regression.yaml
priorlens run-task-group --manifest results/advanced/regression/manifest.tsv --group-index 0 --group-size 12
priorlens merge --root results/advanced/regression
```

Group 0 covers all 12 tasks. For larger runs, schedule each group before merging. Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` for independent single-threaded workers.

To finish an interrupted batch, use the original specification and output directory. The [runner](../priorlens/execution/experiments.py) checks the scientific settings, source files and numerical software versions, verifies completed tasks and runs the missing ones. Start a fresh run if the scientific settings or implementation change.

```bash
priorlens run --spec examples/advanced/regression.yaml --output results/advanced/regression --resume
```

</details>

<a name="manifest-method-options"></a>
<details>
<summary>Manifest method options and required budgets</summary>

Put these keys in entries under `methods` in the [manifest](../examples/advanced/regression.yaml). The [registry](../priorlens/methods/registry.py) resolves presets and the [task planner](../priorlens/execution/experiments.py) checks the budgets.

#### Required budgets

`production` is the default. Set each listed budget explicitly, even when a smoke run supplies a fallback.

| Method or preset | Required in production |
| --- | --- |
| Coverage | `paths`, `posterior_draws` |
| Jones | `paths`, `posterior_draws`, `quantile_grid_size`, plus `projections` for any joint target of dimension greater than one |
| Reimherr and Wiesenfarth | `risk_reps`, `posterior_draws` |
| Lin | `paths` |
| Clarke | `max_candidates`, plus `posterior_draws` except for `clarke_empirical_exact` |
| Generic Morita (`morita_curvature_v2`) | `prior_predictive_reps`, `posterior_draws` |
| Morita for Eight Schools (`morita_2012_case2_schools_mc_v2`) | `prior_predictive_reps` |
| Analytic Morita presets | No sampling budget |

#### Identity and scope

| Key | Meaning |
| --- | --- |
| `preset` | Registered method preset |
| `id` | Unique method ID, defaulting to the preset name |
| `name` | Method family supplied by the preset |
| `targets` | List of target IDs to evaluate, defaulting to all declared targets |
| `candidates` | Method-specific values, unit and meaning, overriding the top-level grid |
| `paths` | Number of paths for coverage, Jones or Lin |
| `posterior_draws` | Draws used to represent a sampled posterior target |
| `path_group` | Identifier for coordinating compatible random streams across tasks |
| `focal_protocol` | `fixed_observed_anchor_v1` keeps the same observed school in every comparison |

#### Jones and coverage paths

| Key | Meaning |
| --- | --- |
| `scheme` | Jones uses `source_factorized` for augmentation. CP uses `subsample_deletion` without replacement. |
| `tie` | Jones uses `positive` to prefer the positive arm on equal minima. CP uses `symmetric` to prefer the smallest magnitude, then report zero if both signs remain. |
| `invalid_path_policy` | Keep `error` for these manifest presets. See [compact path policies](preset.md#invalid_path_policy) for redraw options in `epss()`. |
| `max_path_redraws` | Limits whole-path redraws. Inactive under `error`. |

#### Wasserstein distance (Jones)

| Key | Meaning |
| --- | --- |
| `quantile_grid_size` | Integration points for analytic quantile functions. Smoke fallback is `2000`. Sample-based quantile integration uses a fixed `256`-point grid. |
| `integration_rule` | `quantile` or `empirical_sort` for equally sized, uniformly weighted samples |
| `squared` | Square the computed distance |
| `projections` | Directions for joint sliced Wasserstein distance. Smoke fallback is `64`. |
| `projection_rule` | `random` samples the unit sphere. `nig` uses half-step angles in two dimensions. `auto` uses `nig` in two dimensions and `random` above two. |
| `projection_seed` | Seed for random directions |

#### Coverage regions and objectives

See [coverage](methods.md#coverage) for the reciprocal coverage loss and region definitions.

| Key | Meaning |
| --- | --- |
| `region` | `equal_tail`, `central`, `pdf_hdr`, `exact_density` or `kde`. Can also map target IDs to regions. |
| `alphas` | Tail probabilities, default `[0.05]` |
| `alpha_weights` | Nonnegative weights normalized across levels |
| `quantile_rule` | `weighted_cdf` or `numpy_linear` for uniform weights. `pdf_hdr` requires `weighted_cdf`. |
| `loss_family` | Fixed to `historical` for reciprocal coverage loss |
| `gap_weight` | Fixed to `1` |
| `cap_nominal` | Fixed to `false` so coverages remain uncapped |
| `cache_regions` | Reuse prepared regions |
| `delta` | Absolute adequacy tolerance |
| `delta_artifact` | No-conflict calibration file matching the current settings |
| `secondary` | Among adequate candidates, minimize the gap (`gap`) or the size (`min_m`) |

#### Lin

For [Lin](methods.md#lin), use `preset: lin_kl_predictive` and candidate meaning `informative_fresh_size_reduction`. The signed grid must satisfy `−N < m < N`.

| Key | Meaning |
| --- | --- |
| `lin_aggregation` | `select_then_average` (default) chooses a size on each path. `average_then_select` chooses once from the mean loss curve. |

#### Moment matching (Reimherr and Wiesenfarth)

| Key | Meaning |
| --- | --- |
| `risk` | `posterior_mse`, `squared_mean` or `posterior_variance` |
| `risk_reps` | Number of simulated datasets per size |
| `risk_aggregation` | Reduce risks before matching with `mean` or `median`. The default is `median` for `lupus_logistic` and `mean` otherwise. |
| `sampling` | `bootstrap` or `likelihood` |
| `reference_rule` | `baseline_posterior_mean` (default) averages the target under the baseline posterior. `plugin_estimate` evaluates the target at a parameter estimate. |
| `theta_star` | Full natural-parameter vector for a plug-in estimate. Supply it for multivariate models that need the estimate. |
| `target_reference` | Explicit reference in target coordinates, overriding the computed reference |
| `risk_moments` | `marginal` (default) uses coordinate-wise moments. `joint_measure` uses the full target's posterior measure. |
| `risk_coupling` | `nested` (default) reuses prefixes. `shared_by_size` and `independent` draw separately for each size. |
| `risk_data_seed` | Unsigned 64-bit seed for shared simulated data |
| `risk_invalid_policy` | `error` or `redraw_baseline_proper` for NIG bootstrap sampling |
| `risk_max_redraws` | Redraw limit, default `1000` |

Use `priorlens risk-summary` to compare mean and median aggregation on the same simulated risks.

#### Clarke

| Key | Meaning |
| --- | --- |
| `truncated` | Select full KL (`false`) or common-region truncated KL (`true`) |
| `clarke_variant` | `full`, `baseline_only` or `each_own` for `clarke_empirical_exact` |
| `region` | `hdr` or `central` for common-region presets, optionally by target |
| `alpha` | Region tail probability, default `0.05` |
| `density_engine` | `exact_density` or `kde` |
| `max_candidates` | Limit on exhaustive enumeration |
| `central_tkl_orders` | Increasing integration orders |
| `central_tkl_tolerance` | Integration tolerance, default `1e-6` |
| `quantile_rule` | `weighted_cdf` or `numpy_linear` for central regions |

#### Curvature (Morita)

The [model-specific presets](methods.md#curvature) construct the weak prior from `epsilon_c`. Use `morita_curvature_v2` for generic curvature with an explicit weak prior.

| Key | Meaning |
| --- | --- |
| `epsilon_prior` | Explicit weak prior for generic curvature |
| `hessian_step` | Finite-difference step for generic curvature |
| `prior_predictive_reps` | Monte Carlo replicates for prior predictive simulation |
| `epsilon_c` | Required for model-specific presets. A finite factor greater than 1 inflates variance or reduces concentration, depending on the prior family. |
| `morita_design` | Eight Schools Case 2 requires `new_schools_empirical_s` |
| `moment_tolerance` | Numerical tolerance for the Eight Schools covariance calculation, default `1e-4` |

</details>

# General mode: custom models

Use `epss()` with a Stan model when each observation is one row. Add a [Python adapter](#adapter) if you need to resample groups, customize predictions or check posterior propriety before redrawing a path. See [Preset API](preset.md) for shared options such as candidate sizes, paths and output files.

[Model and data](#model-and-data) · [Priors and targets](#priors-and-targets) · [Posterior fitting](#posterior-fitting) · [Method requirements](#method-requirements) · [Check the result](#check-the-result)

## Compare two priors for a slope

After [setting up BridgeStan](installation.md#bridgestan-importance-sampling), run this example from the repository root. It fits a [linear regression](../examples/general/linear.stan) to [six observations](../examples/general/data.json) with known observation SD 1. The target prior puts a normal distribution with mean 1 and SD 1 on the slope. The baseline uses mean 0 and SD 5.

```python
from priorlens import epss

result = epss(
    data="examples/general/data.json",
    stan="examples/general/linear.stan",
    row_fields=["y", "x"],
    target="beta[2]",
    interest={"prior_loc": [0, 1], "prior_sd": [2, 1]},
    baseline={"prior_loc": [0, 0], "prior_sd": [5, 5]},
    field="prior_loc.1",
    method="coverage",
    candidates=[0, 1, 2, 3, 4, 5],
    reps=24,
    seed=42,
)
print(result[["target", "location", "epss", "mean_min_loss"]])
```

In the example run, the signed EPSS was **+1.00**. Across the 24 paths, the best coverage match used one fewer observation on average under the target prior. Both the slope and intercept priors change in this comparison.

The [short YAML example](../examples/general/linear.yaml) uses the same data and priors with only three paths and deletion sizes 0 and 1. Run it with `epss(config="examples/general/linear.yaml")` to check your setup. Paths in YAML are relative to the file. Explicit Python arguments override the configuration.

## Model and data

### `stan`

Pass a self-contained `.stan` file. For direct Stan, omit `model` and supply `data`, `stan`, `target` (or `targets`), `interest`, `baseline` and `field`. Curvature alone uses [`epsilon_prior`](#epsilon_prior) in place of `baseline`. Keep the names and dimensions of the parameters fixed as the number of observations changes.

### `row_fields`

List all observation-level arrays, including `y`. PriorLens applies the same row indices to each array and supplies `N` for each fit. If `data` includes `N`, it must equal the original length of `y`.

| Input in the [regression example](../examples/general/linear.stan) | Where it belongs |
| --- | --- |
| Response `y` and predictor `x` | Include both in `data` and `row_fields`. Add any other aligned predictors to both. |
| Known observation SD `sigma` | Include it in `data` only. It stays fixed across subsets. |
| `prior_loc` and `prior_sd` | Supply them in the prior dictionaries. Keep these keys separate from `data`. |

The default is `["y", "x"]` when `x` is present and `["y"]` otherwise. Use `workers=1` for direct Stan.

### `adapter`

Pass the path to a trusted Python file alongside `stan`. PriorLens calls `create_model(registration)` and uses the returned object's row operations and densities. The [regression adapter](../examples/advanced/adapter.py) implements the same regression in Python. Run `epss(config="examples/advanced/adapter.yaml")` with its [configuration](../examples/advanced/adapter.yaml).

<details>
<summary>What a Python adapter must implement</summary>

| Operation | Attributes and methods |
| --- | --- |
| Model and data | `name`, `variables`, `dimension`, `unit`, `validate_data`, `validate_prior` |
| Rows and densities | `subset`, `simulate(theta, count, rng, design)`, `loglik`, `logprior` |
| Posterior fitting | `append`, `logkernel`, `to_unconstrained`, `from_unconstrained`, `stan_data`, `stan_draws`, `stan_parameters` |
| Wasserstein or moment matching | `check_target_moments(data, prior, target, order)` must certify the requested moments. |
| Whole-path redraws | `check_posterior_admissibility(data, prior)` must identify inadmissible subsets deterministically. |
| Curvature | `prior_mean`, `draw_prior` and `curvature_design_fields`. A curvature-only adapter can omit the posterior fitting methods. |

See the [adapter loader](../priorlens/inference/provider.py) and [batch regression example](architecture.md#running-a-configuration).

</details>

### `model_options`

A mapping passed to the adapter as `registration["options"]`. For example, the regression adapter reads `model_options={"sigma": 1.0}`. In direct Stan, pass fixed inputs such as `sigma` in `data`.

## Priors and targets

### `interest`

For direct Stan, use the hyperparameter names in the Stan `data` block. With an adapter, use the names it accepts. The [`target`](preset.md#target) selects the posterior quantity to compare. The [`field`](preset.md#field) selects the prior hyperparameter to vary and is required even for a single setting.

| Argument | Direct Stan | Regression adapter |
| --- | --- | --- |
| Prior means for intercept and slope | `"prior_loc": [0, 1]` | `"loc": [0, 1]` |
| Slope as the posterior target | `target="beta[2]"` | `target="beta1"` |
| Prior mean of the slope | `field="prior_loc.1"` | `field="loc.1"` |
| Three prior means to compare | `location_grid=[-1, 0, 1]` | `location_grid=[-1, 0, 1]` |

Stan parameter indices start at **1**. Indices in `field` start at **0**. Both `beta[2]` and `prior_loc.1` refer to the slope in the example.

For a joint posterior, the [cubic regression example](../examples/general/joint3.yaml) uses `target=["beta[4]", "beta[1]", "beta[2]"]`. The fit includes all four coefficients and compares the cubic term, intercept and slope jointly. Use [`targets`](preset.md#targets) for separate estimates with coverage, Wasserstein or moment matching.

### `baseline`

Supply the comparison prior with the same hyperparameter keys as `interest`. To isolate the slope prior's effect in the opening example, change the baseline to `{"prior_loc": [0, 0], "prior_sd": [2, 5]}`. This gives both intercept priors mean 0 and SD 2.

### `truncation`

For direct Stan, narrow the support of named scalar `real` parameters for both priors and all fits. For example, `{"alpha": [-12, 12]}` works for `real alpha;`. Bounds must be finite and can only narrow literal Stan bounds. Vector entries such as `beta[2]` are unsupported. Check propriety under the resulting model.

## Posterior fitting

### `stan_backend`

Choose the backend for direct Stan calls. In the [installation guide](installation.md#stan-toolchain), complete the compiler setup and the steps for each required tool.

| `stan_backend` | Required tools | Example or usage |
| --- | --- | --- |
| `"importance"` (default) | BridgeStan | [Joint comparison](../examples/general/joint3.yaml) |
| `"nuts"` with coverage alone | CmdStan and CmdStanPy | [Same comparison with NUTS](../examples/general/joint3_nuts.yaml) |
| `"nuts"` with any other method | CmdStan, CmdStanPy and BridgeStan | BridgeStan supplies parameter names and, as needed, predictions or densities. |

When switching to NUTS, remove `sobol_power` from the YAML. The two joint configurations above use only two paths to check the interface. For an adapter, omit `stan_backend` and `nuts_options`. The compact adapter interface uses importance sampling for posterior fits.

### `sobol_power`

For importance sampling, an integer from 5 to 24 sets the number of nodes per fit to `2**sobol_power`. The defaults are 12 for direct Stan and 15 for adapters. Increase it if a few nodes carry most of the weight.

### `nuts_options`

Pass a dictionary with `stan_backend="nuts"`. For example, `nuts_options={"chains": 4, "parallel_chains": 2}` runs two chains at a time within each fit. Keep `workers=1`.

<details>
<summary>NUTS defaults and constraints</summary>

| Option | Default | Meaning |
| --- | ---: | --- |
| `chains` | 4 | At least two chains per fit |
| `parallel_chains` | 1 | Concurrent chains, up to `chains` |
| `warmup` | 500 | Warmup iterations per chain |
| `sampling` | 1000 | Post-warmup iterations per chain |
| `adapt_delta` | 0.95 | Target acceptance probability strictly between 0 and 1 |
| `max_treedepth` | 12 | Maximum tree depth |
| `stan_min_ess` | 400 | Minimum bulk and tail effective sample sizes |
| `thin` | 1 | Keep every nth draw per chain after diagnostics, with n at most `sampling` |

</details>

## Method requirements

Start with [coverage](methods.md#coverage) to check the model and data. The table below applies to direct Stan. With an adapter, implement prediction and moment checks in Python and omit the `stan_*` options. See [shared options](preset.md#method-options) for estimators and matching rules.

| `method` | What the model needs | Additional settings |
| --- | --- | --- |
| `coverage` | Posteriors on observed subsets. No predictive generator is needed. | Use the default central regions or set [`cp_region`](preset.md#cp_region). |
| `wasserstein` | [Generated responses](#stan_response) and finite second moments | [`stan_finite_moments=2`](#stan_finite_moments) and optional [`projections`](#projections) for joint targets |
| `moment` | Finite moments. Likelihood sampling also needs generated responses. | `stan_finite_moments=2` for posterior MSE or at least `1` for squared mean error |
| `lin` | Generated responses and a continuous, full-dimensional target | `lin_estimator="knn"` |
| `clarke` | A proper target prior at `N=0` and a continuous, full-dimensional target | `clarke_estimator="knn"` and positive sizes such as `candidates=[1, 2]`. Enumeration grows quickly. |
| `curvature` | Generated responses, a proper prior at `N=0` and a known full prior mean | [`stan_prior_mean_field`](#stan_prior_mean_field) and [`epsilon_prior`](#epsilon_prior) |

### `stan_response`

Name the vector or array in `generated quantities` that produces one new response per row. The default is `"y_rep"`. PriorLens resamples complete predictor rows with replacement and asks Stan to simulate responses given the parameters. The generator must be independent of the supplied `y` values. See [linear.stan](../examples/general/linear.stan).

### `stan_response_placeholder`

Dummy value for `y` during prediction, default `0`. Choose a legal value if the response declaration excludes zero.

### `stan_finite_moments`

Declare the highest order you can justify for every required posterior target across the candidate datasets. Use `0` (default) for no declaration, `1` for finite first moments or `2` for finite second moments. Sampling diagnostics cannot establish moment existence.

### `projections`

A positive integer controlling the number of directions for joint sliced Wasserstein distance, default 64. Increase it to check whether closely ranked candidates change order.

### `stan_prior_mean_field`

For direct Stan curvature, name the field containing the exact prior mean of **all** parameters in natural-coordinate order. In the regression example, use `stan_prior_mean_field="prior_loc"`. Choose natural or linearly scaled target coordinates. Curvature evaluates the selected block with nuisance parameters fixed at their prior means.

### `epsilon_prior`

Supply a proper weak prior as a dictionary or a JSON/YAML file for custom curvature. It must share the full finite mean of `interest`. The [adapter example](../examples/advanced/curvature.yaml) keeps the same intercept and slope means and increases both prior SDs.

### `epsilon_field`

During a sweep, vary this weak-prior field alongside `field` to keep the two means aligned. Use `"prior_loc.1"` for the direct regression or `"loc.1"` for the adapter.

### `curvature_step`

Positive finite-difference spacing on the natural scale. Supply one number or one per full model parameter. The default scales with the prior mean of each parameter. Check sensitivity to both the spacing and `reps`.

## Check the result

For the opening direct Stan example, inspect the fit diagnostics and the sample sizes actually searched.

```python
settings = result.attrs["settings"]
print(settings["stan_fit_diagnostics"])
print(settings["candidates"])
```

- **Importance sampling.** Check `min_importance_ess`, `max_importance_weight` and `max_split_mean_sd_error` across fits.
- **NUTS.** Check `max_rhat`, `min_ess_bulk`, `min_ess_tail`, `divergences` and `max_treedepth_hits`.
- **EPSS stability.** Increase [`reps`](preset.md#reps) to check path variability. Vary [`posterior_draws`](preset.md#posterior_draws) where the comparison uses sampled points. [Save candidate losses](preset.md#details) to inspect near ties or frequent selections at the search boundary.

Check posterior propriety separately, especially for small or empty datasets. To fit a model without calculating EPSS, see [posterior fitting](architecture.md#posterior-fitting).

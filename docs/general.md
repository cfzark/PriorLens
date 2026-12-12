# General mode: custom models

Use the same `epss()` interface with your own Stan model. Install [BridgeStan or CmdStan](installation.md) first. This example compares the intercept, linear and cubic coefficients as one joint target. It uses two coverage paths as an interface check.

```python
from priorlens import epss

result = epss(config="examples/general/joint3.yaml")
print(result[["target", "epss", "mean_min_loss"]])
```

The [joint example](../examples/general/joint3.yaml) uses BridgeStan. Switch to [NUTS](../examples/general/joint3_nuts.yaml) to fit the same cubic model with CmdStan.

For a single slope, use the [linear regression configuration](../examples/general/linear.yaml). It pairs the [Stan model](../examples/general/linear.stan) with the [data](../examples/general/data.json) and sets `row_fields: [y, x]` to keep each response and predictor together during resampling.

The [shared parameter reference](preset.md) covers data/config, targets, prior sweeps, candidate sizes, method options and output. The headings below cover settings specific to custom models.

## `stan`

Path to a self-contained `.stan` file. Use fixed-dimensional parameters, including when the number of observations changes. With the direct row interface, `data` includes `y` and the aligned covariates, and PriorLens passes `N` for the candidate data size. Use [`row_fields`](#row_fields) for any other per-row arrays.

## `adapter`

Optional path to a trusted Python file. For independent rows, `row_fields` is usually enough. Use an adapter to resample groups, customize predictive simulation or check posterior propriety before redrawing a path.

The [advanced regression example](../examples/advanced/adapter.yaml) uses a [Python adapter](../examples/advanced/adapter.py) with the same linear model and data. The adapter calls the slope `beta1`, which corresponds to Stan's `beta[2]`. You can also reuse it for [curvature matching](../examples/advanced/curvature.yaml) or [joint and marginal targets](architecture.md#running-a-configuration).

For a fit, the adapter exposes model identity and natural parameter names, row operations (`subset`, `append`), densities and parameter transformations. Predictive methods also use `simulate(theta, count, rng, design)`; moment methods need `check_target_moments`. A deterministic `check_posterior_admissibility` lets the path planner reject a whole inadmissible sequence. For curvature alone, the adapter supplies prior means, prior draws, log likelihood, log prior, and a pre-outcome design. The [loader](../priorlens/inference/provider.py) checks the appropriate contract.

## `model_options`

A mapping passed to a custom adapter, with keys defined by that adapter. See the [built-in options](preset.md#model_options) when using a preset.

## `interest`

The target hyperparameters named in the Stan `data` block, for example `prior_loc` and `prior_sd`. Their keys must be separate from observed data. If sweeping one field, use the [shared `field` option](preset.md#field). Stan target indices such as `beta[2]` are one-based; hyperparameter array fields such as `prior_loc.1` are zero-based.

## `baseline`

The comparison prior, with the same hyperparameter field names as `interest`. For curvature alone, the comparison is to [`epsilon_prior`](#epsilon_prior).

## `row_fields`

List all data arrays indexed by observation, including `y`. The default is `["y", "x"]` when `x` is present and `["y"]` otherwise. Each candidate subsets or resamples these arrays together. Constants and hyperparameters stay fixed.

## `stan_backend`

`"importance"` (default) uses BridgeStan and PriorLens importance sampling. `"nuts"` calls CmdStan NUTS. Applies to direct Stan without an adapter. Coverage-only NUTS uses CmdStan alone; other method calls may also use BridgeStan for parameter information, generated responses or density evaluation.

## `nuts_options`

Mapping used with `stan_backend="nuts"`. Defaults are `chains=4`, `parallel_chains=1`, `warmup=500`, `sampling=1000`, `adapt_delta=0.95`, `max_treedepth=12`, `stan_min_ess=400`, and `thin=1`. Use at least two chains and inspect the fit diagnostics before interpreting the EPSS.

## `sobol_power`

Importance-sampling budget: integer 5–24 specifying `2**sobol_power` nodes. The compact default is 12 for direct Stan and 15 for an adapter. A larger budget can help when weights concentrate. [`posterior_draws`](preset.md#posterior_draws) controls comparison points separately.

## `projections`

Positive number of projection directions for custom-model sliced Wasserstein matching (default 64). Vary this budget when the best candidate losses are close.

## `stan_response`

Name of a vector or array in `generated quantities`; default `"y_rep"`. When a method needs predictions, PriorLens resamples a whole predictor row, then requests a fresh scalar response conditional on that row and the supplied parameter. The generator must not depend on observed `y`. Observed-row deletion and Clarke enumeration do not use this generator.

## `stan_response_placeholder`

Dummy response supplied in `y` during predictive generation, default 0. Use a legal placeholder when the response data block excludes zero.

## `stan_finite_moments`

Declare moment existence for the target on every relevant candidate dataset. Use `2` for Wasserstein or losses that need second moments, and `1` only when the rule needs first moments alone. With the default `0`, no moments are asserted. The declaration is a modeling assumption; sampler diagnostics do not establish it.

## `stan_prior_mean_field`

For direct Stan curvature, name the hyperparameter field containing the exact full prior mean in natural-coordinate order. The target and weak priors must share that finite mean. The model must also allow `N=0` with the proper prior kernel.

## `epsilon_prior`

Required for custom curvature. Supply a proper weak prior as a mapping or JSON/YAML file. It must have the same finite full mean as `interest`. Supply this separately from any posterior-matching baseline.

## `epsilon_field`

The weak-prior field to vary alongside the target prior in a location sweep, for example `"loc.1"`. Use it to keep the two full prior means aligned across the sweep.

## `curvature_step`

Positive finite-difference spacing on the natural scale. Pass one number or one per full model parameter. The default uses a parameter-scale-dependent step. Check sensitivity to the spacing and `reps` before interpreting a custom curvature estimate.

## `truncation`

Map scalar Stan parameters to fixed finite natural-scale bounds, for example `{"beta1": [-12, 12]}`. This changes the Stan parameter declarations for both priors and all subsets before fitting. It supports unrestricted or literal-bounded scalar `real` declarations in direct Stan. Check that the resulting prior and required posteriors are proper.

## Check the result

Read posterior diagnostic summaries and the resolved settings in `result.attrs["settings"]`. For importance sampling, inspect importance ESS, largest weight and split-sample diagnostics. For NUTS, check R-hat, bulk/tail ESS and divergences. Separately vary match budgets such as paths, cloud size or projections, and compare the leading candidate losses. Successful fits do not establish posterior propriety, especially on small or empty retained samples.

To fit a model without calculating EPSS, see [posterior fitting](architecture.md#posterior-fitting).

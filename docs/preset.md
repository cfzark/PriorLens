# Preset mode: built-in models

Start here if one of the built-in models matches your data. This page is also the reference for options shared with [General mode](general.md). Each heading names a Python or compact YAML parameter. Consult `priorlens epss --help` for the CLI flags.

```python
from priorlens import epss

result = epss(
    "examples/preset/gaussian.json",
    model="normal_known",
    method="coverage",
    location_grid=[-1, 0, 1],
    candidates=[0, 1, 2],
    reps=100,
    seed=42,
)
print(result[["location", "epss", "mean_min_loss"]])
```

The result is a pandas DataFrame with one row per method, target and prior setting. Read the resolved settings in `result.attrs["settings"]`. In coverage matching, positive EPSS means fewer observations were retained under the target prior. An average near zero can come from opposing signed selections. Check `mean_min_loss` for how closely the selected posteriors matched. See [comparisons and signs](methods.md).

[Data and model](#data-and-model) · [Priors and grids](#priors-and-grids) · [Search and budget](#search-and-budget) · [Result files](#result-files) · [Method options](#method-options)

## Data and model

### `data`

Supply a Python mapping or a JSON file. In compact YAML, use an inline mapping such as `data: {y: [1, 2, 3]}` or a path such as `data: data.json`. Gaussian, Poisson, binomial and NIG presets take `y`. Eight Schools also takes aligned standard errors `s`, and Lupus takes aligned, preprocessed `x`. A row is a school in Eight Schools and one observation in the other built-ins. See [the three observed datasets](../examples/preset/).

### `config`

Pass a compact YAML file. Keys use the same names as Python and paths inside the YAML are relative to that file. Explicit Python arguments or CLI options override YAML. Run `priorlens epss --config FILE` or `epss(config=FILE)`. See the [observed-data YAMLs](../examples/preset/) and the [General example](general.md).

### `model`

Choose one of these preset names. You can override its priors or target independently.

| `model` | Default target | Target prior versus baseline |
|---|---|---|
| `normal_known` | `mu` | Normal mean 0, variance 0.2, versus flat on the default bounded interval. Observation SD 1. |
| `beta_binomial` | `p` | Beta(3,3) versus uniform. One trial per row by default. |
| `poisson_gamma` | `lambda` | Gamma(shape 4, rate 2) versus flat on the default bounded interval. |
| `nig` | `mu` | Normal–inverse-gamma with `mu0=1.9`, `tau0_sq=1`, `kappa=0.5`, `eta=0.005` versus density proportional to 1/variance before bounding. |
| `gaussian_scale` | `log_sigma` = log(sigma/10) | IG(epsilon,epsilon), epsilon=1, on variance versus half-t(4, scale 1000) on SD. Both use an independent Normal(0,25²) mean prior. |
| `eight_schools` | `log_tau` = log(tau/10) | Half-t(4) on tau with scale 6 versus 25. Both use an independent Normal(0,25²) prior on mu. |
| `lupus_logistic` | `beta1` | Independent t(7) priors. Both intercept priors have location 0 and scale 10. The slope uses location 3 and scale 2.5 versus location 0 and scale 1000. |

### `model_options`

For `normal_known`, set `{"sigma": 2}` to use a known observation SD of 2. For `beta_binomial`, set `{"trials": 20}` for 20 binomial trials per row. Other built-in settings belong in the prior dictionaries.

### `method`

Use `coverage` (default), `wasserstein`, `moment`, `curvature`, `clarke`, or `lin`. A list compares several methods in the supplied order. Check [method applicability, candidate meanings and ties](methods.md).

### `target`

A string selects a marginal (`"mu"`). A list selects one joint posterior (`["mu", "sigma2"]`). A dictionary such as `{"id": "log_sd", "coordinates": [{"variable": "sigma2", "transform": "log", "reference": 1, "scale": 2}]}` names a transformed target. Transforms are `identity`, `log`, `square`, and `logit`. `scale` divides the transformed coordinate, and `reference` is the reference inside the log. Joint distances and risk depend on these scales. For the marginal effect of a specific school, such as `theta[1]`, use the [school-specific manifest](architecture.md#school-specific-effects).

### `targets`

A list of separate targets, for example `["mu", "sigma2", ["mu", "sigma2"]]`. Use this or `target`. Grouping is available for coverage, Wasserstein and moment matching. Targets share eligible fits, while losses and EPSS remain target-specific. Grouped moment matching uses the baseline-mean reference.

If separate targets would use different automatic candidate grids, the call reports each grid and stops. Run the targets separately to keep their defaults, or pass an explicit `candidates` grid valid for all of them. This differs from `target=["mu", "sigma2"]`, a single joint target whose candidates must satisfy both coordinates' requirements.

---

## Priors and grids

### `interest`

The target prior mapping. The preset supplies this when omitted. Supported dictionary forms include:

| Preset | Prior fields |
|---|---|
| Normal known variance | `family: normal` with `mean`, `sd`; also `flat` or `jeffreys`. |
| Poisson | `family: gamma` with `shape`, `rate`; also `flat` or `jeffreys`. |
| Binomial | `family: beta` with `a`, `b`; also `flat` (uniform) or `jeffreys` (Beta(0.5,0.5)). |
| NIG | `family: nig` with `mu0`, `tau0_sq`, `kappa`, `eta`. The conditional mean variance is `tau0_sq * sigma2`. Alternatives include `flat_mu_ig` with `kappa`, `eta` and `jeffreys`. |
| Eight Schools | `family: schools` with `mu_mean`, `mu_sd`, `tau_kind`, `tau_scale`. Choose `half_t` (add `tau_df`), `half_cauchy`, `lognormal` (add `tau_log_sd`) or `bounded_uniform`. The scale comparison also accepts `ig_epsilon`. |
| Gaussian scale | `family: ig_epsilon` with `epsilon` or `family: half_t` with `df`, `scale`. Both accept `mu_mean`, `mu_sd`. |
| Lupus | `family: student_t` with `loc=[intercept,slope]`, `scale=[intercept_scale,slope_scale]`, `df`. Use predictors on the scale of your prior. |

For custom Stan, supply [model-specific hyperparameters](general.md#interest).

### `baseline`

The prior to compare against. Use the same dictionary schema as [`interest`](#interest). The preset supplies a baseline when omitted. Check [`baseline_truncation`](#baseline_truncation) for recognized improper built-in baselines.

### `baseline_truncation`

Default `"auto"` puts fixed finite bounds on known improper built-in baselines. Bounds are in natural units: Normal flat or Jeffreys bounds `mu` to [−1e6, 1e6]; Poisson flat or Jeffreys bounds `lambda` to [1e−6, 1e6]; NIG Jeffreys uses those respective bounds for `mu` and `sigma2`. NIG `flat_mu_ig` bounds only `mu`.

Supply a mapping such as `{"mu": [-5, 5]}` to override named bounds. To keep the bounded baseline with Lin or full-KL Clarke, use `lin_estimator="knn"` or `clarke_estimator="knn"`; start Clarke with a small positive candidate grid. The region-restricted Clarke variants have no bounded-baseline estimator. For analytic KL, specify a supported proper conjugate baseline, or set `baseline_truncation=False` to use the original prior on an admissible grid. Turning truncation off changes the prior, not just how KL is evaluated. Custom Stan instead uses [`truncation`](general.md#truncation).

### `field`

The target-prior input to change, such as `mu0` or the zero-based vector entry `loc.1`. Preset defaults, in table order, are `mean`, `beta_mean`, `gamma_mean`, `mu0`, `epsilon`, `tau_scale`, `loc.1`. Beta mean varies at fixed concentration and Gamma mean varies at fixed rate.

### `location`

One number gives one prior setting. A pair such as `(-2, 2)` gives an inclusive range. Omit this to evaluate the supplied prior at its current setting. Use [`field`](#field) to choose the hyperparameter to vary.

### `step`

Positive spacing for a `location` range. It defaults to a hundred equal intervals. Both endpoints are included, so the last interval can be shorter when the width is not divisible by `step`.

### `location_grid`

Explicit list of distinct finite values, in output order. This replaces `location` and `step`. It controls prior settings, while [`candidates`](#candidates) controls sample sizes.

---

## Search and budget

### `candidates`

Increasing distinct integers, or a dictionary keyed by method. Include zero except for Clarke. With `N` observed units, the ordinary defaults are inclusive:

| Method | Candidates | What varies |
|---|---|---|
| Coverage | 0 to min(20, N) | Observed units deleted on either side |
| Wasserstein | 0 to 20 | Predictive units added on either side |
| Moment, baseline side (Reimherr default) | −N to 20 | Baseline uses N+m units |
| Moment, target side (Wiesenfarth default) | −20 to N | Target uses N−m units |
| Lin | −20 to N | Target uses N−m fresh predictive units |
| Clarke | 2 to 8 for the Gaussian known-variance preset, otherwise 1 to 8 | Pseudo-sample size |
| Curvature | 0 to 400 | Hypothetical sample size |

Zero retained units means the prior alone, not a fitted posterior based on the original data. Automatic ranges exclude sizes known to be inadmissible or lacking a required moment, and exclude empty samples when the backend cannot verify them. Coverage must support the same size in both arms. Actual subset and path checks still apply. Explicit grids are validated, not silently shortened. See `result.attrs["settings"]["candidates"]` for the resolved grid and [method definitions](methods.md#candidate-grids) for signs and aggregation.

### `reps`

Number of paths or risk repetitions per prior setting. Default 100. Give one positive integer for every method or a list in method order. `posterior_draws` controls numerical comparison points separately.

### `posterior_draws`

Comparison-point budget where the selected method uses sampled target representations, default 4096. It does not set the number of paths, NUTS iterations, or IS nodes. Repeat near-tied comparisons at a higher budget.

### `seed`

Unsigned 32-bit seed for the run (default `20260312`). The runner derives path and fit streams from this seed. Hold it fixed when comparing numerical budgets on paired paths.

### `workers`

Number of local workers (default 1). The runner divides eligible method and prior settings into blocks. A single cell runs serially, and direct Stan calls require one worker. The settings record the effective worker count.

### `invalid_path_policy`

`"error"` or `"redraw_whole_path"` for coverage and supported nested moment matching. Redraw replaces the complete path for all arms, candidates and prior settings if it contains a mathematically inadmissible subset. The result then conditions on path admissibility. Some built-in bootstrap runs default to conditional paths. Numerical fit and moment-certification failures still raise errors. Inspect `settings.json` under `path_admissibility`.

### `max_path_redraws`

Maximum replacement proposals per path, default 1000. A higher cap cannot make an inadmissible grid valid.

---

## Result files

### `output`

A new directory for `epss.csv` and `settings.json`. Omit it to return the DataFrame without writing a directory. On failure, check `failure.json` before reading partial archives.

From the repository root, fit the [Midge example](../examples/preset/midge.yaml) and [plot the saved estimates](../examples/plot_epss.py) as PDF and PNG. Use fresh output directories for both commands.

```bash
python -m priorlens epss --config examples/preset/midge.yaml --output results/demo
python examples/plot_epss.py --input results/demo/epss.csv --output figures/demo
```

### `details`

`"summary"` (default) writes the summary and settings when `output` is supplied. `"paths"` adds `paths.csv.gz` for methods with pathwise selections. `"candidates"` adds `candidates.csv.gz` and paths where applicable. Both detail levels require `output`. A CP split tie can have `best_m=0` and `best_abs_m>0`; use `float_precision="round_trip"` when re-reading candidate CSVs for exact tie checks.

---

## Method options

### `cp_region`

Coverage region: `"central"` (default, 95% interval or jointly calibrated rectangle) or `"knn_hdr"` (sample-based highest-density region for continuous full-dimensional targets). See [coverage matching](methods.md#coverage).

### `knn_k`

Neighbour order for kNN KL or HDR, default 5. Check sensitivity to this setting and to the cloud size. Use continuous, full-dimensional targets and keep the cloud large enough for separate HDR training, calibration and evaluation.

### `lin_estimator`

`"analytic"` for supported scalar conjugate targets, or `"knn"` for continuous targets with a predictive model. The default analytic route applies to existing scalar calls; higher-dimensional targets above dimension two default to kNN.

### `lin_aggregation`

Try both orders with the [Poisson example](../examples/preset/poisson.yaml).

`"select_then_average"` (default) selects the signed candidate with the smallest KL on each path, then averages the selected candidates. `"average_then_select"` minimizes the mean KL curve. The result reports both; this option chooses which appears in `epss`.

### `clarke_estimator`

`"analytic"` for the Gaussian and Poisson presets, or `"knn"` for full KL on a supported continuous target. Joint targets above dimension two default to kNN.

### `clarke_variant`

`"full"` (default), `"baseline_only"` or `"each_own"`. The latter two are Gaussian analytic comparisons using HDRs. Poisson and kNN use full KL. See [Clarke](methods.md#clarke).

### `clarke_alpha`

Excluded probability mass for analytic Clarke HDRs, default 0.05. Specifies the KL comparison region.

### `clarke_max_fits`

Maximum number of numerical baseline fits for compact Clarke kNN search across the requested grid, default 5000. Reduce the candidate sizes before increasing the guard on a large problem.

### `moment_style`

`"reimherr"` (default) sets bootstrap, posterior MSE and varying baseline size. `"wiesenfarth"` sets likelihood sampling, squared posterior-mean error and varying target size. The next five options override individual choices.

### `reference`

Moment loss reference, `"baseline_mean"` or numeric value(s) in target coordinates. Likelihood sampling with an explicit reference may need a separate full-model [`theta_star`](#theta_star).

### `sampling`

Moment pseudo-data law: `"bootstrap"` resamples observed rows; `"likelihood"` generates fresh responses at the plug-in parameter. Nested sample sizes reuse prefixes.

### `loss`

Moment loss: `"posterior_mse"` includes posterior variance plus squared mean error; `"squared_mean"` uses only squared posterior-mean error.

### `varying_side`

`"baseline"` compares N target observations with N+m baseline observations. `"target"` compares N baseline observations with N−m target observations. Check validity at each implied sample size.

### `theta_star`

The full natural-parameter vector for moment likelihood sampling. This specifies where responses are generated; `reference` specifies the target-space point used in the loss.

### `epsilon_c`

Built-in curvature weak-prior inflation factor, finite and greater than 1 (default 10000). Only applicable to the built-in curvature presets that expose this factor.

---

<details>
<summary>Risk summaries, saved bootstrap paths and optional fit caches</summary>

### `risk_aggregation`

Reduce the moment-based risks before comparing sample sizes: `mean` or `median`. The logistic preset defaults to median; the other presets and custom models default to mean.

### `bootstrap_orders`

A bank of accepted zero-based observed-row index sequences for nested bootstrap moment matching. Supply one row per replicate, covering all retained sample sizes and satisfying the same admissibility rules.

### `lupus_count_cache`

Lupus-only boolean, off by default. Reuses bounded-cache IS18 fits for identical grouped predictor/response counts. Uses a count-keyed scramble and leaves each path's contribution in the calculation.

### `school_batch`

Off by default. Set `school_batch=True` to fit multiple Eight Schools subsets together on an 801-node grid. See the [log heterogeneity example](../examples/preset/eight_schools.yaml). The independent-scale prior pair does not support batching.

</details>

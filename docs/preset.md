# Preset mode: built-in models

Use `epss()` with one of seven built-in models. Python and compact YAML use the same parameter names. [General mode](general.md) shares many of these options. For command-line flags, run `priorlens epss --help`.

[Data and model](#data-and-model) · [Priors and grids](#priors-and-grids) · [Search and budget](#search-and-budget) · [Result files](#result-files) · [Method options](#method-options)

From the repository root, compare three prior means on the same eight [Gaussian observations](../examples/preset/gaussian.json). The prior variance stays fixed at 0.2.

```python
from priorlens import epss

result = epss(
    "examples/preset/gaussian.json",
    model="normal_known",
    method="coverage",
    location_grid=[-1, 0, 1],
    reps=100,
    seed=42,
)
print(result[["location", "epss", "mean_min_loss"]])
```

The returned pandas DataFrame has one row per method, target and prior setting. At `location=0`, the estimated EPSS is **+4.96**. Across 100 deletion paths, the best coverage match used 4.96 fewer observations on average under the target prior than under the baseline.

Smaller `mean_min_loss` indicates a closer coverage match. Opposite signs can cancel in the average. See [how to interpret each method](methods.md) and inspect `result.attrs["settings"]` for the resolved settings.

## Data and model

### `data`

Supply a Python mapping or a JSON file. In compact YAML, use an inline mapping such as `data: {y: [1, 2, 3]}` or a path such as `data: data.json`. Gaussian, Poisson, binomial and NIG presets take `y`. Eight Schools also takes aligned standard errors `s`, and Lupus takes aligned, preprocessed `x`. A row is a school in Eight Schools and one observation in the other built-ins. See [the three observed datasets](../examples/preset/).

### `config`

Pass a compact YAML file. Keys use the same names as Python and paths inside the YAML are relative to that file. Explicit Python arguments or CLI options override YAML. Run `priorlens epss --config FILE` or `epss(config=FILE)`. See the [observed-data YAMLs](../examples/preset/) and the [General example](general.md).

### `model`

Choose a preset, then override its priors or target as needed. The [target](#target) identifies the posterior quantity to compare. The [field](#field) identifies the prior parameter that changes with `location`.

| `model` | Default target | Default field | Target prior versus baseline |
| --- | --- | --- | --- |
| `normal_known` | `mu` | `mean` | Normal with mean 0 and variance 0.2 versus bounded flat. Observation SD 1. |
| `beta_binomial` | `p` | `beta_mean` | Beta(3, 3) versus uniform. One trial per row. |
| `poisson_gamma` | `lambda` | `gamma_mean` | Gamma(shape 4, rate 2) versus bounded flat. |
| `nig` | `mu` | `mu0` | Normal–inverse-gamma with `mu0=1.9`, `tau0_sq=1`, `kappa=0.5`, `eta=0.005` versus density proportional to 1/variance before bounding. |
| `gaussian_scale` | `log_sigma` = log(sigma/10) | `epsilon` | IG(1, 1) on variance versus half-t(4, scale 1000) on SD. Both use an independent Normal(0, 25²) mean prior. |
| `eight_schools` | `log_tau` = log(tau/10) | `tau_scale` | Half-t(4) on tau with scale 6 versus 25. Both use an independent Normal(0, 25²) prior on mu. |
| `lupus_logistic` | `beta1` | `loc.1` | Independent t(7) priors. Both intercept priors have location 0 and scale 10. The slope uses location 3 and scale 2.5 versus location 0 and scale 1000. |

### `model_options`

For `normal_known`, set `{"sigma": 2}` to use a known observation SD of 2. For `beta_binomial`, set `{"trials": 20}` for 20 binomial trials per row. Other built-in settings belong in the prior dictionaries.

### `method`

The default is `"coverage"`. Pass a list such as `method=["coverage", "wasserstein"]` to compare methods in the supplied order. See [EPSS methods](methods.md) for signs, candidate meanings and ties.

**Method availability**

| Method | What to check before running |
| --- | --- |
| `coverage`, `wasserstein`, `moment` | All seven presets support these methods. They also support [multiple targets](#targets) when the model allows them. Wasserstein requires finite second moments. |
| `lin` | Analytic KL supports the natural scalar parameter in `normal_known`, `beta_binomial` and `poisson_gamma`. See [Lin options](#lin) for kNN estimation. |
| `clarke` | Analytic KL supports the natural scalar parameter in `normal_known` and `poisson_gamma`. The [kNN estimator](#clarke_estimator) supports full KL only. |
| `curvature` | Use a conjugate prior for `normal_known`, `beta_binomial` or `poisson_gamma`, or use the [Lupus preset](../examples/preset/lupus.yaml). For `nig`, supply a joint mean and variance target and an NIG prior with `kappa > 2`. |

**Lin and Clarke.** The default bounded baselines for `normal_known` and `poisson_gamma` are incompatible with analytic KL. Choose a [baseline and estimator](#baseline_truncation) together.

**Scale comparisons.** For `gaussian_scale`, use coverage with central regions, Wasserstein or moment matching on the marginal log standard deviation. The same restrictions apply to `eight_schools` when either prior uses `ig_epsilon`.

### `target`

Use `target` for one posterior comparison. A string selects a marginal and a list selects one joint target. For `model="nig"`, the following calls give these row counts per method and prior setting.

| Python argument | Posterior comparison | EPSS estimates |
| --- | --- | ---: |
| `target="mu"` | Marginal posterior of the mean | 1 |
| `target=["mu", "sigma2"]` | Joint posterior of the mean and variance | 1 |
| `targets=["mu", "sigma2"]` | Separate marginal posteriors of the mean and variance | 2 |
| `targets=["mu", "sigma2", ["mu", "sigma2"]]` | Both marginals and the joint target | 3 |

For a transformed target, use a dictionary such as `{"id": "log_sd", "coordinates": [{"variable": "sigma2", "transform": "log", "reference": 1, "scale": 2}]}`. This computes log(sigma²)/2, the log standard deviation. Choose `identity`, `log`, `square` or `logit`. The log transform computes log(x/reference) and all transforms divide the result by `scale`. These scales affect joint distances and risks.

### `targets`

Use `targets` instead of `target` for several comparisons in one call. Coverage, Wasserstein and moment matching can share posterior fits while computing a separate loss and EPSS for each target. Grouped moment matching uses the baseline-mean reference.

If the automatic grids differ across targets, the call reports each grid and stops. Run the targets separately or pass a common [candidate grid](#candidates) valid for every target.

---

## Priors and grids

### `interest`

Supply the target prior as a dictionary or omit it to use the [model default](#model). For example, compare two priors for the Gaussian mean, both centered at zero, with SDs of 1 and 10.

```python
from priorlens import epss

result = epss(
    "examples/preset/gaussian.json",
    model="normal_known",
    method="coverage",
    interest={"family": "normal", "mean": 0, "sd": 1},
    baseline={"family": "normal", "mean": 0, "sd": 10},
    seed=42,
)
print(result[["target", "epss"]])
```

| Preset | Prior fields |
|---|---|
| `normal_known` | `family: normal` with `mean`, `sd`. Also accepts `flat` or `jeffreys`. |
| `beta_binomial` | `family: beta` with `a`, `b`. Also accepts `flat` (uniform) or `jeffreys` (Beta(0.5, 0.5)). |
| `poisson_gamma` | `family: gamma` with `shape`, `rate`. Also accepts `flat` or `jeffreys`. |
| `nig` | `family: nig` with `mu0`, `tau0_sq`, `kappa`, `eta`. The conditional variance of the mean is `tau0_sq * sigma2`. Alternatives include `flat_mu_ig` with `kappa`, `eta` and `jeffreys`. |
| `gaussian_scale` | `family: ig_epsilon` with `epsilon` or `family: half_t` with `df`, `scale`. Both accept `mu_mean`, `mu_sd`. |
| `eight_schools` | `family: schools` with `mu_mean`, `mu_sd`, `tau_kind`, `tau_scale`. Choose `half_t` (add `tau_df`), `half_cauchy`, `lognormal` (add `tau_log_sd`) or `bounded_uniform`. The scale comparison also accepts `ig_epsilon`. |
| `lupus_logistic` | `family: student_t` with `loc=[intercept,slope]`, `scale=[intercept_scale,slope_scale]`, `df`. Use predictors on the scale of your prior. |

For custom Stan, supply [model-specific hyperparameters](general.md#interest).

### `baseline`

The prior to compare against. Use the same dictionary schema as [`interest`](#interest). The preset supplies a baseline when omitted. Check [`baseline_truncation`](#baseline_truncation) for recognized improper built-in baselines. Built-in curvature matching constructs its own weak prior using [`epsilon_c`](#epsilon_c).

### `baseline_truncation`

The default `"auto"` bounds recognized improper baselines in natural units. Normal flat and Jeffreys baselines restrict `mu` to [−1e6, 1e6]. Poisson flat and Jeffreys baselines restrict `lambda` to [1e−6, 1e6]. NIG Jeffreys uses those respective bounds for `mu` and `sigma2`. NIG `flat_mu_ig` bounds only `mu`.

Override bounds with a mapping such as `{"mu": [-5, 5]}`. For custom Stan, use [`truncation`](general.md#truncation).

- **Bounded baseline.** Use `lin_estimator="knn"` or `clarke_estimator="knn"` for full KL. Start Clarke with a small positive candidate grid. Its region-restricted variants do not support bounded baselines.
- **Analytic KL.** Specify a supported proper conjugate baseline, or set `baseline_truncation=False` to use the original improper prior on an admissible grid. Turning truncation off changes the baseline prior.

### `field`

Select the target-prior parameter to vary. See the [model table](#model) for defaults. Vector indices start at zero, so `loc.1` selects the Lupus slope. `beta_mean` varies the mean at fixed concentration and `gamma_mean` varies it at fixed rate.

**Changing prior families.** Choose a field that exists in the new prior, even for a single setting. For example, switching `gaussian_scale` from an inverse-gamma prior on variance to a half-t prior on SD replaces `epsilon` with `scale`.

```python
from priorlens import epss

result = epss(
    "examples/preset/gaussian.json",
    model="gaussian_scale",
    interest={"family": "half_t", "df": 4, "scale": 2},
    field="scale",
    seed=42,
)
print(result[["target", "location", "epss"]])
```

For `interest={"family": "flat"}` or `{"family": "jeffreys"}`, omit `location`, `step` and `location_grid`.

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

With zero retained units the posterior equals the prior. Automatic ranges exclude sizes known to be inadmissible or lacking a required moment, and exclude empty samples when the backend cannot verify them. Coverage must support the same size in both arms. Actual subset and path checks still apply. Invalid explicit grids raise an error.

For NIG coverage with a Jeffreys prior, each nonempty subset needs at least two distinct values. By default the automatic grid excludes sizes that could leave only identical values. In [Midge](../examples/preset/midge.json), three observations equal 1.82, so the grid skips deletions of 6, 7 and 8 out of 9. Deleting all 9 remains valid with the default bounded baseline. With [whole-path redraw](#invalid_path_policy), the grid also allows 6 and 7 deletions and the estimate conditions on admissible paths.

Inspect `result.attrs["settings"]["candidates"]` for the resolved grid. If many paths select the largest size, try a wider admissible range. See [method definitions](methods.md#methods-at-a-glance) for signs and aggregation.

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

[Coverage](#coverage) · [Nearest neighbors](#nearest-neighbors) · [Lin](#lin) · [Clarke](#clarke) · [Moment](#moment) · [Curvature](#curvature)

### Coverage

#### `cp_region`

The default `"central"` uses a 95% interval or a jointly calibrated rectangle. Choose `"knn_hdr"` for a sample-based highest-density region (HDR) on a continuous, full-dimensional target. See [coverage matching](methods.md#coverage).

### Nearest neighbors

#### `knn_k`

Neighbor order for kNN estimation in coverage, Lin and Clarke. The default is 5. Use continuous, full-dimensional targets. Check sensitivity to both `knn_k` and [`posterior_draws`](#posterior_draws). HDR estimation splits the sample into training, calibration and evaluation sets.

### Lin

#### `lin_estimator`

Use `"analytic"` for supported scalar conjugate targets or `"knn"` for continuous targets with a predictive model. For a two-dimensional target, specify `"knn"` explicitly. Targets above dimension two default to kNN.

#### `lin_aggregation`

`"select_then_average"` (default) selects the signed candidate with the smallest KL on each path, then averages the selected candidates. `"average_then_select"` minimizes the mean KL curve. The result reports both values. This option chooses which appears in `epss`. Try the [Poisson example](../examples/preset/poisson.yaml).

### Clarke

#### `clarke_estimator`

Use `"analytic"` for `normal_known` and `poisson_gamma`, or `"knn"` for full KL on a supported continuous target. For a two-dimensional target, specify `"knn"` explicitly. Targets above dimension two default to kNN.

#### `clarke_variant`

`"full"` (default), `"baseline_only"` or `"each_own"`. The latter two are Gaussian analytic comparisons using HDRs. Poisson and kNN use full KL. See [Clarke](methods.md#clarke).

#### `clarke_alpha`

Excluded probability mass for analytic Clarke HDRs, default 0.05. Specifies the KL comparison region.

#### `clarke_max_fits`

Maximum number of numerical baseline fits for compact Clarke kNN search across the requested grid, default 5000. Reduce the candidate sizes before increasing the guard on a large problem.

### Moment

#### `moment_style`

`"reimherr"` (default) uses bootstrap sampling, posterior MSE and a varying baseline size. `"wiesenfarth"` uses likelihood sampling, squared posterior-mean error and a varying target size. Override individual choices with the options below.

#### `reference`

Moment loss reference, `"baseline_mean"` or numeric value(s) in target coordinates. Likelihood sampling with an explicit reference may need a separate full-model [`theta_star`](#theta_star).

#### `sampling`

`"bootstrap"` resamples observed rows. `"likelihood"` generates fresh responses at the plug-in parameter. Nested sample sizes reuse prefixes.

#### `loss`

`"posterior_mse"` includes posterior variance plus squared mean error. `"squared_mean"` uses only squared posterior-mean error.

#### `varying_side`

`"baseline"` compares N target observations with N+m baseline observations. `"target"` compares N baseline observations with N−m target observations. Check validity at each implied sample size.

#### `theta_star`

The full natural-parameter vector for moment likelihood sampling. This specifies where responses are generated; `reference` specifies the target-space point used in the loss.

#### `risk_aggregation`

Summarize risks at each sample size before matching. Choose `"mean"` or `"median"`. The default is `"median"` for `lupus_logistic` and `"mean"` for other presets and custom models.

### Curvature

#### `epsilon_c`

Weak-prior inflation factor for built-in curvature matching. Supply a finite number greater than 1 (default 10000). See the [Lupus example](../examples/preset/lupus.yaml).

---

<details>
<summary>Advanced options for saved bootstrap paths and faster fitting</summary>

### `bootstrap_orders`

A bank of accepted zero-based observed-row index sequences for nested bootstrap moment matching. Supply one row per replicate, covering all retained sample sizes and satisfying the same admissibility rules.

### `lupus_count_cache`

Lupus-only boolean, off by default. Reuses bounded-cache IS18 fits for identical grouped predictor/response counts. Uses a count-keyed scramble and leaves each path's contribution in the calculation.

### `school_batch`

Off by default. Set `school_batch=True` to fit multiple Eight Schools subsets together on an 801-node grid. See the [log heterogeneity example](../examples/preset/eight_schools.yaml). The independent-scale prior pair does not support batching.

</details>

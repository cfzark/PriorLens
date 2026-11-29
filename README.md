![PriorLens — Quantify Bayesian prior impact.](docs/assets/priorlens-readme.svg)

**How many observations does this prior represent for my data?** Give PriorLens
your observations, choose a matching method and tell it where to center the
prior. You get one EPSS estimate per prior setting. From this source directory
install with `python -m pip install .` (Python 3.10+). None of the six built-ins
needs a compiler when using standard NumPy/SciPy wheels. PriorLens ships no
native extension; executing a user-supplied Stan model still requires Stan's toolchain.

### Gaussian mean in one line

```bash
priorlens epss examples/easy/gaussian.json --model normal_known --method coverage --location -2 2
```

The JSON contains just `{"y":[-1.1,-0.7,-0.2,0,0.3,0.5,0.8,1.2]}`. This
compares a normal prior of variance 0.2 with a flat baseline for a mean with
known observation variance 1. A range includes both endpoints: by default it has
**100 intervals (101 locations)**. Add `--step 0.5` for nine locations, or use
`--location 0` for **one prior pair**. A step that does not divide the range
produces a shorter last interval.

To compare several methods on the same data and prior grid, list their keys
after `--method`. Put the data filename before the list:

```bash
priorlens epss examples/easy/gaussian.json --model normal_known --method coverage moment wasserstein curvature --location 0
```

This returns one row per method at location 0. In Python, pass
`method=["coverage", "moment"]`; in YAML, use `method: [coverage, moment]`.

### Logistic slope: design or observed outcomes?

```python
from priorlens import epss

table = epss("examples/lupus/data.json", model="lupus_logistic",
             method="curvature", location=(3, 11), step=8)
print(table[["location", "epss"]])   # about 6.88 and 90.24 patients
```

This compares local slope curvature at the prior center, using the 55 fixed
predictor values, **not** observed outcomes. To match slope posteriors instead,
use `method="coverage", location=3, reps=5, candidates=[0,1,2]` for a quick
example. The supplied predictor is already standardized. For new logistic data,
pass the predictor on the scale of your slope prior; do not standardize it
again on each subset.

### A model outside the six presets

[This Stan model](examples/custom_2d/model.stan) is a **two-coefficient Gaussian
regression**, not the built-in Gaussian mean or logistic model. We compare
priors on its slope with six observations, one prior location, three paths and
two candidates. Choose either command:

```bash
# Fast portable demo: the supplied Python adapter evaluates the same density by IS.
priorlens epss --config examples/easy/regression/portable.yaml
# Execute the actual Stan density; requires the bridge extra and configured BridgeStan.
priorlens epss --config examples/easy/regression/stan.yaml
```

The [Stan YAML](examples/easy/regression/stan.yaml) names the two priors, the
slope, the prior field to vary, and which arrays must be subset together. Stan
parameter indices are one-based (`beta[2]`); JSON prior array indices are
zero-based (`prior_loc.1`). The known `sigma` stays fixed; `N` is the retained
row count. This route compiles the standalone Stan file once per call, then
uses checked importance sampling. First-time compilation can dominate this
example. See [toolchain setup](docs/stan_posterior.md). The portable demo
evaluates a supplied adapter, **not** the Stan compiler.

### Pick a method, not a variant

| Key | Paper name | Rule |
|---|---|---|
| `coverage` (default) | Coverage-based matching | Two-arm deletion without replacement; same retained subset, central 95% regions, uncapped reciprocal-coverage loss. Select on each path, then average. |
| `wasserstein` | Wasserstein-based matching | Jones: both arms retain the observations. One target-posterior parameter per path; fresh conditional data for every size and arm. Select per path and average. Joint targets use sliced Wasserstein distance. |
| `moment` | Moment-based matching | Reimherr-style bootstrap and posterior MSE about the baseline posterior mean. Aggregate risks before selecting (mean, or median for lupus). |
| `curvature` | Pre-data curvature matching | Morita-style local information relative to a diffuse version of the target prior; the posterior-matching baseline and observed responses do not enter the comparison. |

The only method variant is `moment_style="wiesenfarth"`: generate observations
at the baseline posterior-mean plug-in, compare squared errors of posterior
means and vary the target-side sample size. Clarke and Lin KL are not options
in this interface. Historical experiments remain in the [legacy guide](LEGACY.md).

### Built-in models

| Model | JSON fields | Default target; prior quantity varied |
|---|---|---|
| `normal_known` | y | Mean; normal prior mean (known SD 1; change with `model_options={"sigma":2}`) |
| `beta_binomial` | y | Success probability; beta mean at fixed concentration (Beta(3,3) vs uniform; one trial per row unless `trials` is set in model_options) |
| `poisson_gamma` | y | Rate; gamma mean at fixed rate (shape 4, rate 2 vs flat) |
| `nig` | y | Mean; Midge prior location (conditional mean variance equals observation variance, IG(0.5,0.005) vs reference baseline) |
| `eight_schools` | y, s | Log heterogeneity, log(tau/10); half-t4 **scale** vs baseline scale 25, not a location shift |
| `lupus_logistic` | y, x | Slope; t7 slope location (scale 2.5 vs baseline scale 1000) |

Use `interest` and `baseline` to supply explicit [prior parameters](docs/models.md).
All six support the observed-data matching families when the required posteriors
and moments exist. Curvature is registered for the three scalar conjugates and
logistic coefficients; NIG requires a joint target and finite variance for the
variance parameter (not the Midge default). No pre-data curvature rule is
assumed for Eight Schools or arbitrary Stan. A Stan-only model supports
observed-row coverage. For predictive or moment matching, provide a trusted
[model adapter](docs/general_tutorial.md): a posterior density alone does not
say how to simulate a new patient or school or certify its target moments.

### Configure once, run once

```yaml
data: gaussian.json                 # paths relative to this YAML
model: normal_known
method: [coverage, moment]          # or one name
location: [-2, 2]                   # omit to evaluate the supplied prior
step: 0.5
seed: 42
```

Run `priorlens epss --config job.yaml --output my-run` or
`epss(config="job.yaml", output="my-run")`. Explicit arguments override YAML.
Python returns a DataFrame; CLI prints the same rows. A fresh output directory
saves `epss.csv` and `settings.json` (priors, locations, candidates, target,
seed and data checksum), or a failure record. Existing directories are never
overwritten. Use a scalar parameter name for a marginal target or two names
for a joint target. Coordinate units matter for joint distances.

Defaults are 100 paths or risk replications and a size search based on the
observed sample (curvature: 0–400). Override `reps` and `candidates` for a
timing or precision study; for several methods you can give candidates keyed by
method. Small examples are not precision-certified. For coverage deletion,
positive EPSS means the target posterior matched best using fewer observed
units. Inspect `mean_min_loss` too: zero signed EPSS does not imply good matching.
For NIG moment matching the automatic search excludes sample sizes with
undefined required moments. Its Reimherr bootstrap redraws inadmissible
baseline samples; coverage deletion never redraws a troublesome subset to
make the match look better. A failed empirical fit is not evidence that an
arbitrary Stan posterior is improper.

**Notebook:** [Three conjugate models, one EPSS interface](notebooks/conjugate_epss.ipynb).
If needed, install the teaching extra with `python -m pip install '.[teaching]'`,
then run `jupyter lab notebooks/conjugate_epss.ipynb` from this directory.

![PriorLens — Quantify Bayesian prior impact.](docs/assets/priorlens-readme.svg)

**How many observations does this prior represent for my data?** Give PriorLens
your observations, choose a matching method and tell it where to center the
prior. You get one EPSS estimate per prior setting. From this source directory
install with `python -m pip install .` (Python 3.10+). None of the built-ins
needs a compiler when using standard NumPy/SciPy wheels. PriorLens ships no
native extension; executing a user-supplied Stan model still requires Stan's toolchain.

All runtime code lives under [priorlens/](priorlens/). Use
`from priorlens import epss` in Python or `priorlens epss` on the command line.
The [source layout](docs/architecture.md) is organized by responsibility, not by
research version; the separate research checkout is not required.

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

One number (e.g. `reps=500`) applies to every method. A list follows
**method order**, not grid order: with `method=["coverage","wasserstein","moment"]`,
`reps=[500,500,1000]` means 500 deletion paths, 500 predictive paths,
and 1,000 bootstrap replications **at each** prior setting. Use
`location_grid=[1.80,1.90,2.30]` to evaluate just those points, in order;
no interpolation or sorting. The CLI equivalents are `--reps 500 500 1000`
and `--location-grid 1.80 1.90 2.30`. A legacy two-value `location` is
still a range; an explicit two-point `location_grid` is exactly two analyses.

For a Section 5 replay, pass the **matching dataset** and `paper_rep`
(`-1` for observed data, otherwise its zero-based simulation ID).
This sets the archived method-specific random streams and candidate grids;
you need not look up individual seeds. Different priors share the same path
random inputs where the production design pairs them. This is not a data
generator: specify the paper's prior pair, targets, locations and path budgets.
A shorter candidate list or fewer paths can be used for a spot check.
The compact interface uses the production 64-bit seed scheme by default.
For pre-change compact runs outside paper mode, the previous scheme is
available as `seed_scheme="sha256_32_v1"`.

`posterior_draws=4096` (CLI: `--posterior-draws 4096`) controls the number
of sampled posterior points used to compare targets, for example the Midge
joint CP regions and sliced Wasserstein distances. It is **not** the path
count, the number of marginal quadrature quantiles, or the number of IS
nodes. Analytic marginals do not need these sampled points; the Lupus slope
comparison retains the full weighted IS support (`2^18` nodes).

To fix all hyperparameters except one, pass a prior template and the field
to vary. For example, the following moves only the Midge prior mean;
`tau0_sq`, `kappa`, `eta` and the baseline remain fixed:

```python
epss("examples/nig/data.json", model="nig", method="coverage",
     interest={"family":"nig","mu0":1.9,"tau0_sq":1,"kappa":0.5,"eta":0.005},
     field="mu0", location_grid=[1.80,1.90,2.30])
```

For a vector, `field="loc.1"` varies only its second entry (the Lupus slope).
For **linked** shape and scale use `interest={"family":"ig_epsilon"}` with
a grid, or add `"epsilon":0.01` for a single pair. This means
`s² ~ InverseGamma(shape=epsilon, scale=epsilon)`; the independent mean
prior defaults to Normal(0,25²). See the runnable
[Section 5.1 example](examples/easy/realdata/ig_scale.yaml) and
[scale-model details](docs/models.md#independent-scale-comparison-section-51).
On the corresponding Section 5.1 dataset, set `ig_paper_rep=0` through
`49` to replay the archived streams. Small `reps` values fit only that
many paths. The RNG still advances over the original candidate sizes or
draws the original block of cheap random inputs where required, so a
two-path check really compares the first two *published* paths.
For the paper's Gaussian Reimherr settings this also replays the production
quadrature for the baseline reference and each bootstrap risk. Without
`ig_paper_rep`, the ordinary scale-model quadrature is unchanged.

For built-in curvature matching, `epsilon_c` controls how diffuse the weak
prior is (default `10000`). Use `epss(..., method="curvature", epsilon_c=5e6)`
or set the same key in YAML. The [Gaussian Figure 1](examples/easy/morita/figure1_gaussian.yaml)
and [Poisson Figure 3(b)](examples/easy/morita/figure3b_poisson.yaml) configurations
give the paper's curvature series. The latter sweeps rates; all Gamma shapes
give the same curve.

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

In the public Lupus preset, coverage, Wasserstein and moment matching all fit
posteriors with exactly 262,144 (`2**18`) scrambled Sobol importance points,
without a Gauss–Hermite fallback. The number of paths (`reps`) is separate.
Non-Pareto diagnostic failures stop the run; isolated Pareto-k warnings are
retained and recorded by method and location in `settings["lupus_is18_cells"]`.
The analytic pre-data curvature calculation does not fit a posterior.

### A model outside the presets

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

To measure **pre-data curvature** instead, run:

```bash
priorlens epss --config examples/easy/regression/curvature.yaml
```

This quick example gives about 1.16 observations for the slope. The YAML
specifies a weak `epsilon_prior`, not a posterior-matching baseline.
The adapter supplies log densities and simulates hypothetical data; PriorLens
computes the derivatives. No posterior fit or Stan compilation is needed.
See the [curvature adapter contract](docs/methods/morita.md#custom-models-in-the-public-epss-interface).

### Pick a method, not a variant

| Key | Paper name | Rule |
|---|---|---|
| `coverage` (default) | Coverage-based matching | Two-arm deletion without replacement; same retained subset, central 95% regions, uncapped reciprocal-coverage loss. Select on each path, then average. |
| `wasserstein` | Wasserstein-based matching | Jones: both arms retain the observations. One target-posterior parameter per path; fresh conditional data for every size and arm. Select per path and average. Joint targets use sliced Wasserstein distance. |
| `moment` | Moment-based matching | Reimherr-style bootstrap and posterior MSE about the baseline posterior mean. Aggregate risks before selecting (mean, or median for lupus). |
| `curvature` | Pre-data curvature matching | Morita-style local information relative to a diffuse version of the target prior; the posterior-matching baseline and observed responses do not enter the comparison. |
| `clarke` | KL-based prior matching | Empirical multisets with replacement; minimize KL over data and positive sample sizes. Gaussian: `full` (default), `baseline_only`, or `each_own`; Poisson: `full`. |
| `lin` | KL-based posterior matching | Fresh nested baseline-predictive samples; minimize baseline-to-target KL on each path, then average signed selections. Available for the three scalar conjugate models. |

Across prior locations, Wasserstein matching pairs the random inputs, not the
posterior parameters or future responses. Both moment styles use nested sample
sizes: each replication supplies one sequence, and each size uses its prefix.
Moment-risk and Lin KL ties choose the smallest absolute EPSS; if both
signs remain tied, report zero, even if zero itself is not a minimizer.

For `moment`, use the default Reimherr setup or select
`moment_style="wiesenfarth"` for likelihood sampling, squared error of the
posterior mean, and a varying target size. To change just one choice, set
`reference`, `sampling`, `loss`, or `varying_side` in Python or YAML (CLI:
`--reference`, `--sampling`, `--loss`, `--varying-side`).
For example, `epss(data, model="poisson_gamma", method="moment", reference=3,
sampling="likelihood")` both generates at rate 3 and measures error about 3.
See the [three Poisson configurations](docs/methods/risk.md#one-public-method-three-poisson-configurations)
for the paper's priors and both matching directions. For Lin, both aggregation
orders are returned from the same paths. See the [Lin example and definitions](docs/methods/lin.md).
For Clarke, see the [paper choices and reproduction command](docs/methods/clarke.md).
For manifest jobs and Stan posterior fits see [installation and execution](docs/installation.md).

### Built-in models

| Model | JSON fields | Default target; prior quantity varied |
|---|---|---|
| `normal_known` | y | Mean; normal prior mean (known SD 1; change with `model_options={"sigma":2}`) |
| `beta_binomial` | y | Success probability; beta mean at fixed concentration (Beta(3,3) vs uniform; one trial per row unless `trials` is set in model_options) |
| `poisson_gamma` | y | Rate; gamma mean at fixed rate (shape 4, rate 2 vs flat) |
| `nig` | y | Mean; Midge prior location (conditional mean variance equals observation variance, IG(0.5,0.005) vs reference baseline) |
| `gaussian_scale` | y | Log observation SD; independent Normal mean prior and IG(epsilon,epsilon) on variance vs half-t on SD |
| `eight_schools` | y, s | Log heterogeneity, log(tau/10); half-t4 **scale** vs baseline scale 25, not a location shift |
| `lupus_logistic` | y, x | Slope; t7 slope location (scale 2.5 vs baseline scale 1000) |

Use `interest` and `baseline` to supply explicit [prior parameters](docs/models.md).
The presets support the observed-data matching families when the required posteriors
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

For runnable [Midge, Eight Schools and Lupus examples](docs/cases.md), use the small YAMLs in `examples/easy/realdata/`. Plot a new run directly from its saved summary:
`python plotting/plot_epss.py --input my-run/epss.csv --output figures/my-run`.
The three [observed datasets](data/README.md) are included; no precomputed EPSS tables are needed.

### Use several cores for one dataset

Pass `workers=4` to `epss(...)`, set `workers: 4` in YAML, or use the CLI:

```bash
priorlens epss examples/nig/data.json --model nig --method wasserstein --location 1.7 2.1 --step 0.05 --workers 4
```

Workers are **local processes on one machine**. Each computes a block of prior
locations for one method, with all candidate sizes and paths kept together.
Every block uses the full prior grid for admissibility checks and the original
seeds for shared paths. Different blocks can rebuild the same path bank;
they do not draw independent datasets or count shared rejections twice.
Detailed archives retain serial order. A single method at a single prior
setting runs serially, as does the default (`workers=1`). Direct Stan-only
fits require one worker; trusted Python adapters can run in parallel.

For a short run, process startup can take longer than the calculation. For a
larger sweep start with 2–4 workers, allowing memory for each worker's posterior
fits. The pool limits inner BLAS threads to one and caps workers by detected CPU
capacity, available work and (inside Slurm) `SLURM_CPUS_PER_TASK` or one if unset.
No Slurm job is submitted. The `execution` entry in the result settings records
the requested and effective worker limits and elapsed compute/merge time;
per-cell `cpu_seconds` are not wall time.

### Match marginals and a joint target in one call

```python
from priorlens import epss

table = epss("examples/nig/data.json", model="nig",
             method=["coverage", "wasserstein", "moment"],
             targets=["mu", "sigma2", ["mu", "sigma2"]],
             location=(1.7, 2.1), step=0.1,
             candidates={"coverage": [0, 1, 2], "wasserstein": [0, 1, 2],
                         "moment": [-2, 0, 1]}, reps=20)
```

`target=["mu","sigma2"]` still means **one joint target**. The plural
`targets` above requests three outputs per method and location. Entries can
also be named target specifications with transformed coordinates; IDs must
be distinct. YAML accepts the same list; the CLI accepts it as JSON via
`--targets '["mu","sigma2",["mu","sigma2"]]'`.

CP and Jones evaluate the same candidate posterior on each requested
target; moment matching reuses identical fits but computes risks about
each target's own reference. Grids, region definitions, projection seeds,
losses and selection are as in separate calls. Do not pool loss across
targets. Grouped moment matching uses the baseline-mean reference; for
different automatic moment grids, supply an explicit grid admissible for
all targets or run them separately. Each grouped row reports the **same**
`cell_cpu_seconds` for its method/location; do not sum it across targets.

Single-target runs also benefit: within a worker's prior-grid block, moment
matching reuses baseline risks on the **same accepted nested paths**. For
Reimherr these are the baseline risks at each `N+m`; for Wiesenfarth it is
the baseline risk at `N`. Median matching and candidate archives retain raw
replicate risks. No posterior fitted to new Jones outcomes is reused simply
because two locations use the same random numbers. These optimizations do
not change the posterior backend.

For Lupus only, opt into `lupus_count_cache=True` to give identical
predictor/response counts a common IS18 fit within a method/worker (four
posterior clouds in its bounded cache). This option uses a deterministic
count-based scramble, **not** the default row/path-based numerical seed.
It never collapses the matching paths or their weights. The per-cell audit
reports fits and cache hits. Different workers do not share memory.
To replay the *published slope experiment*, instead set
`lupus_paper_rep=-1` (observed; 0--24 for the corresponding simulated data).
This enables the cache and reconstructs the original count-keyed scrambles,
anchor seeds, joint posterior slope-rank draws, design/response streams and
nested bootstrap row order. Supply the corresponding dataset; a replication
ID is not a data generator. The unified `paper_rep` entry point also replays
the separate anchored-deletion scramble schedule for Lupus CP.

To replay an archive, `method_seeds` may map method keys to recorded
unsigned 64-bit seeds; the existing `seed` is the fallback. Set
`seed_scheme="sha256_64_v2"` for runs that used that hash. For nested
bootstrap risk, optional `bootstrap_orders` supplies already accepted,
zero-based observation indices (one row per replication). Rows must cover
the largest candidate size and pass the same admissibility checks. Replaying
orders tests the risk calculations, not the historical bootstrap RNG.
For the published Midge risk stream use `bootstrap_stream="midge_prefix"`
instead of supplied orders: it draws the shortest acceptable bootstrap prefix
before consuming the rest of the sequence. For the Section 5.3 half-t school
comparison, `school_batch=True` batches deterministic fits on the 801-node
grid and reuses identical subsets. Neither setting changes default runs.

### Keep the evidence behind an EPSS estimate

The default, `details="summary"`, writes no path archive. To inspect selections
or change a tie rule later without refitting, use a **fresh** output directory:

```bash
priorlens epss examples/easy/gaussian.json --model normal_known --method coverage wasserstein --location 0 --details candidates --output gaussian-audit
```

Python and YAML accept the same `details` and `output` settings. All levels
return the same summary DataFrame and write `epss.csv`. With `paths` or
`candidates`, rows are streamed to compressed CSV files; no posterior draws
are archived. Use `pandas.read_csv(path, float_precision="round_trip")` when
reselecting **exact** ties.

| Level | Additional output |
|---|---|
| `paths` | `paths.csv.gz`: method key, target, location, zero-based path ID, signed `best_m`, winning magnitude `best_abs_m`, direction, and minimum discrepancy for CP, Jones, and Lin. For a split tie at nonzero magnitude, `best_m=0` and `best_abs_m>0`. |
| `candidates` | The above for methods with pathwise optima, plus `candidates.csv.gz`. CP and Jones have two arm rows at every size (including zero); Lin has one row per signed candidate. CP also records `r1` (fixed full posterior's mass in the varying posterior's region) and `r2` (reverse). |

For Lin with `average_then_select`, path optima are diagnostics; average
candidate discrepancies **before** selection to recover the reported EPSS.
R/W have no pathwise optimum: `candidates` saves each replicate's fixed and
varying risks, plus one row per candidate with a blank path and the actual
mean- or median-based discrepancy. Clarke and Morita likewise have no
pathwise selections; their candidate discrepancies have a blank path (Morita's
reported EPSS can be interpolated). Aggregate-only methods produce no
rows in `paths.csv.gz`. Discard partial archives if the run has `failure.json`.

### When a retained sample cannot give a proper posterior

For `coverage` and nested `moment`, the public Python, YAML and CLI interfaces
accept `invalid_path_policy: error` or `redraw_whole_path`. The default is
`error`, except that the existing NIG moment preset with bootstrap sampling
and a varying baseline keeps its historical conditional bootstrap. An explicit
policy overrides this default. For example, to use the Midge deletion grid:

```bash
priorlens epss examples/nig/data.json --model nig --method coverage --location 1.9 --candidates 0 1 2 3 4 5 6 7 --invalid-path-policy redraw_whole_path --max-path-redraws 100 --output midge-cp
```

Each proposed sequence is checked against the priors and sizes actually used
across the entire location grid. If any required subset is mathematically
inadmissible, redraw the **whole sequence for everyone**, not just one arm,
candidate, or location. This estimates EPSS conditional on path admissibility.
Changing the prior grid can change that conditioning event. The replacement
limit is per path (default 1000). Inspect `settings.json → path_admissibility`
for the resolved policy, accepted/rejected counts and rejection records.
On failure the same audit is available in `failure.json`. A numerical fit or
moment-certification failure is not an invitation to redraw.

The automatic grids remain conservative. Explicit grids can include full CP
deletion when both priors give proper empty-data posteriors and the model can
evaluate them. For R/W the limit is on the implied data size (baseline
`N+m` or target `N-m`), not on `abs(m)`; the required moments must exist.
An impossible candidate is not fixed by retrying. A trusted Python adapter can
define its own [mathematical rejection condition](docs/general_tutorial.md#custom-whole-path-rejection);
a Stan density alone does not establish propriety.

**Notebook:** [Three conjugate models, one EPSS interface](notebooks/conjugate_epss.ipynb).
If needed, install the teaching extra with `python -m pip install '.[teaching]'`,
then run `jupyter lab notebooks/conjugate_epss.ipynb` from this directory.

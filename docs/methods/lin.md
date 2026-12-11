# Lin: one-sided fresh-data matching

## KL-based posterior matching

[Lin matching](../../priorlens/methods/lin_kl.py) builds one loss matrix (paths × signed candidates). Both aggregation orders below use that same matrix. The analytic route shares [scalar conjugate updates](../../priorlens/models/scalar_conjugacy.py) with CP; the kNN route shares the [KL estimator](../../priorlens/matching/neighbors.py) with Clarke, not Clarke's candidate data.

`method="lin"` (manifest preset: `lin_kl_predictive`) uses analytic KL for
normal-known, Poisson–Gamma, and beta–binomial models. Fix the observed
baseline posterior P. In each replication draw one parameter from P and
generate a fresh, conditionally iid sequence of length 2N−1. For each signed
candidate m, fit the target posterior Q on the first N−m observations only.
Score KL(P || Q). The default grid is 1−N through N−1; positive m means the
target used fewer new observations. The baseline path bank is paired across
target-prior settings.

- `select_then_average` (default): minimize KL on each path, then average the selected signed m.
- `average_then_select`: average each candidate's KL over paths, then select one m.

Both columns are returned for the same dataset and paths; `lin_aggregation`
selects which one is called `epss`. Among exact minimizers take the smallest
|m|; report 0 if both signs remain, even when 0 is not optimal. The Gaussian paper illustration pools the paths across
datasets for the mean-loss curve; averaging dataset-specific minimizers is
not the same calculation. For the Poisson paper example explicitly use the
Jeffreys baseline and disable automatic baseline truncation, as in this YAML.
The analytic KL implementation does not accept a boxed baseline:

```python
from priorlens import epss
result = epss(config="examples/easy/lin/poisson.yaml")
```

## Continuous targets without a known density (compact entry)

Set `lin_estimator="knn"` (CLI: `--lin-estimator knn`); the analytic option
remains the default for existing scalar and two-coordinate calls. For a
target of three or more coordinates the default is kNN. This changes the KL computation, not its direction,
the signed candidates, predictive law, selection rule or aggregation options.
The generic generator draws one **full** parameter per path under the observed
baseline posterior. The model's `simulate` generates the fresh data; all sizes
use prefixes, and all target prior locations reuse this bank. For regression
the default Stan row interface draws design rows with replacement and simulates
fresh responses via `y_rep` (or the name specified by `stan_response`).
A Python adapter is optional. A density without a response RNG is insufficient.
The generic and closed-form generators do not promise identical RNG realizations.

For n baseline and m target points in the declared d-dimensional coordinates,
use the [Wang–Kulkarni–Verdú estimator](https://doi.org/10.1109/TIT.2009.2016060):
`d * mean(log(nu_k/rho_k)) + log(m/(n-1))`, in nats. At each baseline point,
rho is the within-baseline kth-neighbour radius excluding itself, and nu is
the kth-neighbour radius in the separately generated target cloud.
Finite-sample estimates can be negative; we keep the raw scores rather than
create artificial zero-loss ties. A finite estimate does **not** establish
overlap of the true supports or finiteness of the population KL.

`posterior_draws` caps the comparison cloud size; `knn_k` defaults to 5.
Weighted IS nodes are independently retained with probability w/max(w),
shuffled, then capped, rather than resampled with replacement. Thus cloud sizes
can differ and IS results approximate a continuous posterior; the iid theorem
is not a precision guarantee for a finite Sobol cloud. Duplicated points,
rank-deficient clouds and insufficient neighbours are rejected. Inspect
stability to k, cloud budget, coordinates/scales and seed before interpreting
close minima. Supports one scalar or joint target per call with built-in
predictive models, row-wise Stan models and trusted adapters, excluding the specialized independent-scale
IG workflow and focal-school targets. The kNN route uses the actual fitted
baseline (including a supported bounded baseline); it does not use the
unbounded analytic formula.

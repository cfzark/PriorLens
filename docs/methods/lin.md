# Lin: one-sided fresh-data matching

## Paper implementation: KL-based posterior matching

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
Jeffreys baseline (the public Poisson default is flat):

```python
from priorlens import epss
result = epss(config="examples/easy/lin/poisson.yaml")
```

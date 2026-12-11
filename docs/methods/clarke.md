# Clarke: KL and truncated KL

[Clarke search](../../priorlens/methods/clarke_exact.py) contains the analytic paper curves, compact kNN comparisons and the advanced manifest search. The [registry](../../priorlens/methods/registry.py) dispatches these methods; it does not calculate the divergence.

## Public paper modes

```python
from priorlens import epss
epss({"y": [-1, 0, 1]}, model="normal_known", method="clarke", baseline_truncation=False,
     clarke_variant="each_own", location=2)
epss({"y": [0, 2, 5]}, model="poisson_gamma", method="clarke", baseline_truncation=False,
     baseline={"family": "jeffreys"}, interest={"family":"gamma","shape":4,"rate":2})
```

These examples retain the original improper baseline, with positive sample sizes
that yield proper posteriors. The HDR restrictions below are part of the KL
discrepancy; they do not truncate or normalize an improper baseline prior.
The CLI and YAML accept the same choices (CLI: `--clarke-variant` and
`--clarke-alpha`). Let P be the baseline posterior on a candidate multiset,
Q the unupdated target prior, and A and B their own 95% HDRs (default
`clarke_alpha=0.05`). All modes minimize over multisets before choosing
the smallest sample size attaining the global minimum.

| Figure | clarke_variant | Distributions compared |
|---|---|---|
| 2(a), 3(a) | full | P vs Q, no truncation |
| 2(b) | baseline_only | P conditional on A vs untruncated Q |
| 2(c) | each_own | P conditional on A vs Q conditional on B |

Default sizes are 2 through 8 for Gaussian and 1 through 8 for Poisson;
positive sizes may exceed the observed sample size. For Figure 3(a), specify
the Jeffreys baseline explicitly (the package-wide Poisson default is flat).
Only full KL is implemented in the public Poisson route. These algorithms
use attainable sufficient statistics; the input dataset, not just its seed,
must match for a paired reproduction. The advanced preset is
`clarke_empirical_exact` with the same `clarke_variant` and `alpha`.

In the both-truncated case, any positive P mass outside B gives infinite KL.
When no candidate has finite KL the raw EPSS is missing, min_kl is infinite,
and status is all_infinite_kl. **Only in the Figure 2 display**, that replicate
counts as 8 before averaging. A true optimum at 8 has status ok. Other missing
estimates are omitted; cells without eligible replicates appear gray.
Numerical errors are not converted to 8.

To compute the three-panel PDF and raw and averaged tables for Figures 2
and 3(a), starting from the collaborator's saved observed data, run from
this package directory:

```bash
python plotting/reproduce_clarke.py --simulations ../PriorEffect/simulations --output clarke-replay
```

The script checks selected sizes, status, minimum loss and displayed means
against the reference tables and requires a fresh output directory.

## Exhaustive numerical KL (compact entry)

The compact entry also supports `clarke_estimator="knn"` for **full KL only**.
This is the default when a caller explicitly selects three or more target
coordinates. The research central-truncated KL tensor quadrature is restricted
to one or two coordinates; it does not silently fall back to full KL.
This uses exactly the same nearest-neighbour KL estimator as Lin, but P
is now the baseline posterior on an observed-row multiset, and Q is the
**unupdated proper target prior**, evaluated at N=0. There is no predictive
path or averaging over paths. Numerical failures stop the search; they are
not the paper's infinite-KL display convention. Mathematically inadmissible
multisets identified by the model are excluded and counted. A limitation of
a bounded-posterior sampler does not qualify as a mathematical exclusion.

**Nonconjugate exhaustive search can be very time consuming.** With n rows
and candidate size m there are binom(n+m-1,m) multiset fits per prior
setting, even when rows have the same response. Predictors and outcomes stay
together. A preflight warns and refuses a request over `clarke_max_fits`
(default 5000 baseline fits summed across sizes and prior settings). Specify
a small positive grid first. The reported minimum is the smallest *estimated*
KL: searching many noisy values favors downward fluctuations. Check the
winner against a larger cloud budget or independent seed. A finite kNN
estimate cannot establish absolute continuity. CP-HDR uses neighbour radii
for a coverage region, **not** this KL objective.

## Retained common-region research presets (advanced manifest)

For each candidate size m, enumerate observed-row multisets with replacement.
Construct the baseline posterior P and compare it with informative prior Q in
the declared target. Select the minimum divergence over datasets and sizes.
The feasible set consists of candidates with proper baseline posteriors;
excluded counts are recorded.

| Preset | Objective |
|---|---|
| clarke_kl_v2 | Full KL |
| clarke_tkl_v2 | HDR-truncated KL |
| clarke_central_tkl_v2 | Central-region-truncated KL |

For truncation, construct a region R from P and normalize both distributions
on that common region:

KL(P|R || Q|R) = integral_R p log(p/q) / P(R) + log(Q(R)/P(R)).

Central uses scalar equal tails or a joint-mass-calibrated rectangle.
density_engine: exact_density uses normalized target densities;
kde uses a weighted Gaussian density estimate.

alpha sets region mass. central_tkl_orders and central_tkl_tolerance specify
integration refinement. max_candidates bounds exhaustive enumeration.
Candidates use meaning: pseudo_sample_size.

The central preset fixes central truncation. Conditional focal-school Clarke
uses the fixed-observed-anchor protocol. Numerical fit failures are recorded
separately from improper-candidate exclusions.

Run the example with the common CLI:
`configs/clarke_central_smoke.yaml`.

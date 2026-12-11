# Cost and method characteristics

Let G denote prior cells, T targets, K sizes, S matching paths, B risk datasets,
L posterior points, D projections and C(n) the cost of a posterior fit.

| Method | Fitting work | Reuse |
|---|---|---|
| R/W | O(G T B K C(n)) for per-target tasks | Shared baseline and size-indexed risk data |
| Jones/CP | O(G T S K C(n)), up to two directions | Shared path banks and posterior caches |
| Lin–KL | O(G S K) scalar analytic KL evaluations after path generation | Shared baseline-predictive paths and prefix statistics |
| Clarke | sum_m binomial(n+m-1,m) candidate comparisons | Sufficient statistics / repeated candidates |
| Morita | Analytic formulas or O(B K) information calculations | Shared predictive prefixes and prior-only calculations |

These are rough work counts, not CPU-time promises. Compact grouped targets can share fits and then pay separately for the discrepancies. The analytic Lin row does not describe kNN Lin: the latter needs candidate fits, target clouds and neighbour queries. Clarke kNN can need a separate fit for each retained multiset; use the explicit fit-count guard before increasing its grid.

## Posterior costs

NIG updates are constant-time after sufficient statistics; forming statistics
is O(n). Schools quadrature is roughly proportional to node count times school
count, with analytic conditional moments. Logistic GH/IS kernel evaluations
cost roughly O(nL), plus mode fitting. NUTS cost depends on gradient evaluation,
leapfrog steps, warmup and chain efficiency.

Scalar empirical W2 sorting costs O(L log L); sliced W2 repeats projection and
sorting over D directions. Central regions use quantiles and membership
probabilities. PDF-HDR adds density ranking. KDE cross-evaluation may be
quadratic in cloud size. Fixed-anchor region caching reduces repeated work.

## Method characteristics

| Method | Emphasis | Main numerical/design controls |
|---|---|---|
| R/W | Posterior moments and risk | Target coordinates, reference, moment existence, risk budget |
| Jones | Distributional location/spread | Geometry, W2 quantiles, projection count |
| CP | Cross-region probabilities | Region definition, mass accuracy, objective and adequacy rule |
| Lin–KL | One-sided observed anchor and nested signed sizes | Analytic KL, candidate grid and aggregation order |
| Clarke | Prior/posterior KL comparison | Density representation, truncation and enumeration size |
| Morita | Prior information | Epsilon construction, information metric and experimental unit |

# EPSS methods

PriorLens compares a target prior and a baseline for a specified model, observed dataset and posterior target. A target can be one marginal or a joint set of coordinates. Keep the target transformation, candidate grid and comparison rule visible when interpreting an EPSS. The same prior pair can produce different curves because the methods compare different objects.

<a name="candidate-grids"></a>

## Methods at a glance

| Key | Discrepancy and compared objects | Meaning of candidate m | EPSS |
|---|---|---|---|
| `coverage` | Reciprocal 95% credible-region coverage between two posteriors. | Delete m observed units from one arm. | Signed |
| `wasserstein` | Scalar W2 or joint sliced W2 between two posteriors. | Add m predictive units to one arm. | Signed |
| `moment` | Difference between risks about a common reference. | Reimherr: baseline size N+m. Wiesenfarth: target size N−m. | Signed |
| `lin` | KL from the observed baseline posterior to a target posterior based on fresh data. | Signed m, with fresh target size N−m. | Signed |
| `clarke` | KL from a candidate baseline posterior to the unupdated target prior. | Positive size of a multiset of observed rows. | Positive |
| `curvature` | Difference between curvature information under the target prior and expected curvature under a weak-prior posterior. | Nonnegative size of a hypothetical dataset. | Nonnegative |

For user options, see [Preset parameters](preset.md) and [General parameters](general.md). A finite-grid endpoint is the best available candidate in that grid. Reporting a small signed mean also leaves open whether individual paths selected large values with opposite signs.

## Coverage

Both arms share nested subsets from a random permutation of the observed rows. The positive arm deletes rows on the target side, and the negative arm deletes on the baseline side. At $m=0$ both posteriors use the full dataset.

For a posterior pair $P,Q$, let $\mathcal C_c(P)$ and $\mathcal C_c(Q)$ be their credible regions at the same level $c=1-\alpha$ (default $0.95$). The reciprocal coverages are $r_1=P\{\mathcal C_c(Q)\}$ and $r_2=Q\{\mathcal C_c(P)\}$. Neither probability is capped at $c$. The loss is

$$
L_c(P,Q)=(r_1-r_2)^2+\bigl[c-\min\{r_1,r_2\}\bigr]^2.
$$

In the compact deletion output, `r1` is the probability the **full-data posterior** assigns to the retained-subset posterior's region; `r2` is the reverse. The full-data side is the baseline for positive deletions and the target for negative deletions. Exchanging the order of the two probabilities leaves the loss unchanged.

The default regions are central 95% intervals or rectangles calibrated for joint mass. The optional kNN HDR uses separate points for training, calibration and cross-coverage evaluation.

Select the smallest loss on each path and then average signed m. Exact ties prefer the smallest |m|, and opposite signs at the same magnitude contribute zero. With identical paths and the same mathematical priors, interchanging the priors reverses the signed CP result. See [implementation](../priorlens/methods/coverage.py).

## Wasserstein

Draw one parameter per path from the full target posterior. Conditional on it, generate fresh additions for each candidate size and arm. Both sides retain the observed data. The positive arm adds to the baseline and compares it to the full target posterior. The negative arm adds to the target and compares it to the full baseline posterior.

Select the smaller scalar W2 or joint sliced W2 on each path, and average signed m. Source-style ties prefer the positive direction and then the smallest addition. Prior swaps can change the predictive data law. Large EPSS can reflect substantial prior impact under conflict. See [implementation](../priorlens/methods/wasserstein.py).

## Moment

Reimherr-style matching uses nested bootstrap prefixes and posterior MSE about the baseline posterior target mean by default. Compare target risk at N to baseline risk at N+m. Wiesenfarth-style matching uses nested likelihood draws at a plug-in parameter and squared posterior-mean error. Compare baseline risk at N to target risk at N−m.

For each candidate, summarize risks across replications before selecting the size with the closest risks. Both the compact and manifest interfaces default to the median for `lupus_logistic` and the mean otherwise. Set [`risk_aggregation`](preset.md#risk_aggregation) to override this choice. Exact ties prefer the smallest |m|, with opposing equal magnitudes reported as zero. See [implementation](../priorlens/methods/moment.py).

## Lin

Keep the observed baseline posterior fixed. Each path draws one parameter from that posterior and generates a fresh nested dataset. Evaluate full KL from the fixed baseline posterior to the target posterior at size N−m. Even m=0 uses fresh target data.

The default selects the minimum on each path and then averages signed m. The alternative first averages candidate losses. Both use the same loss bank. Exact ties prefer the smallest |m|. Opposite signs at the same magnitude give zero. Analytic KL is available for supported scalar conjugate targets. The kNN route needs continuous full-dimensional target samples. See [implementation](../priorlens/methods/lin.py).

## Clarke

For each size, enumerate attainable multisets of observed rows with replacement, then compare their baseline posteriors with the target prior using KL. Choose the smallest size attaining the global minimum. The analytic Gaussian modes compare full distributions, truncate only the baseline posterior to its HDR, or truncate each distribution to its own HDR. The analytic Poisson and compact kNN routes use full KL. An all-infinite candidate bank is reported separately from a finite optimum at the search limit. See [implementation](../priorlens/methods/clarke.py).

## Curvature

Compare the target prior's information with weak-prior posterior information across pseudo-sample sizes. In general block curvature, use a proper weak prior with the same full mean, generate hypothetical data from the target prior predictive and evaluate derivatives at that mean, holding nuisance coordinates fixed. Average likelihood information before matching sample size. This block calculation differs from the curvature of an integrated marginal density. The built-in lupus calculation uses the fixed predictor design and no observed responses. See [implementation](../priorlens/methods/curvature.py) and [preset formulas](../priorlens/methods/morita_presets.py).

## Sources

- Wasserstein: Jones, Trangucci and Chen (2022).
- Moment matching: Reimherr, Meng and Nicolae (2021) and Wiesenfarth and Calderazzo (2020).
- KL matching: Lin et al. (2007) and Clarke (1996).
- Curvature: Morita and colleagues (2008, 2010, 2012).

# Coverage-probability matching

For posterior distributions P,Q and their nominal-c regions R_P,R_Q, define
c1=P(R_Q), c2=Q(R_P), c=1-alpha. CP compares these cross-posterior probabilities.

## Choosing a region

For `epss()`, use `cp_region="central"` (default) or `"knn_hdr"`. The [deletion evaluator](../../priorlens/methods/coverage.py) uses the same paired subsets, [coverage loss](../../priorlens/matching/losses.py) and signed selection rule for both. Choosing an HDR does not switch the public method to bootstrap or predictive sampling.

The table below lists **advanced manifest** region names. Do not pass `pdf_hdr`, `kde` or `exact_density` as compact `cp_region` values.

| region | Definition | Input |
|---|---|---|
| equal_tail | Scalar equal-tail interval | PPF/CDF or weighted support |
| central | Scalar interval; joint rectangle calibrated to posterior mass >=c | Marginal quantiles and joint weighted support |
| pdf_hdr | Rank actual log density and accumulate mass to c, including boundary ties | Target logpdf/kernel and posterior weights |
| exact_density | Density threshold at an interpolated alpha-quantile of log density | Target logpdf/kernel |
| kde | Density threshold using weighted Gaussian KDE | Nonsingular posterior support |

The joint central rectangle uses a common marginal-tail probability calibrated
against joint mass, preserving posterior dependence. PDF-HDR records its cutoff,
strict mass, boundary mass and total own mass. Density evaluation uses target
coordinates and their Jacobians; marginal HDR requires the marginal density.

Lupus joint PDF-HDR uses affine coefficient coordinates; its marginal examples
use central intervals. numpy_linear quantiles use uniform weights. PDF-HDR uses
weighted density ranks. KDE uses SciPy's default bandwidth.

## Loss, paths and signs

The public method uses the uncapped loss (c1−c2)² + (c−min(c1,c2))² at c=0.95. Both arms use the same nested subsets of the observed data, without replacement. At zero deletion both posteriors use all the original observations. Positive m deletes from the target side; negative m deletes from the baseline side. Choose the smallest loss on each path, breaking ties by smallest |m|, then splitting opposite signs equally. The EPSS estimate averages those signed selections.

In an advanced manifest, use `cp_subsample_deletion_v2` and `meaning: number_deleted`. Permutations are paired across prior locations; posterior-fit seeds are separate. For whole-path admissibility controls in the compact interface see [sampling](../sampling.md).

## Sample-estimated HDR (compact entry)

Opt in with `cp_region="knn_hdr"` (CLI: `--cp-region knn_hdr`). No density or
normalizing constant is needed. For each fitted posterior and target we split
the randomly ordered comparison points into three disjoint parts. Build a
nearest-neighbour tree from the first; use the second to select the smallest
kth-neighbour radius cutoff containing at least 95% of the calibration points.
Short radii indicate high estimated density. To estimate P(C_Q), test P's
third part against **Q's** tree and cutoff, and conversely for Q(C_P).
This estimates an HDR; it is not the analytic PDF-HDR and its true posterior
mass is not exactly 95%. The deletion paths, reciprocal loss and ties are unchanged.

Use continuous targets with full-dimensional support. IS nodes use the same thinning as
[Lin kNN](lin.md); at least max(20,k+1) points per split must remain.
Check numerical sensitivity to `knn_k` and `posterior_draws`, particularly
in the tails or near support boundaries. Unlike Lin, CP does not generate new
outcomes, so Stan-only observed-row deletion does not need a predictive adapter.

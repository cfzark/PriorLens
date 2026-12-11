# Method presets

For the six public method names and their matching rules, see the [methods overview](../methods.md#candidate-grids). In the advanced manifest, a preset selects a method definition. model.name selects the likelihood and
prior interface; inference.backend selects posterior computation. These three
fields are independent configuration layers. See [model names](../models.md).

## Posterior matching

| Public key | Manifest preset | Data and selection |
|---|---|---|
| `coverage` | `cp_subsample_deletion_v2` | Paired deletion without replacement; minimize reciprocal-coverage loss per path, then average. |
| `wasserstein` | `jones_source_faithful` (scalar conjugates), `jones_source_adaptation_v2` (other models) | Same Jones augmentation law: one target posterior draw per path; fresh data for each candidate and arm. |
| `lin` | `lin_kl_predictive` | Baseline-predictive nested samples and full KL on scalar conjugate models. |

See [coverage](cp.md), [Wasserstein](jones.md) and [Lin KL](lin.md).

## Risk, Clarke and Morita presets

| Preset | Defining defaults and distinction |
|---|---|
| reimherr_project_bootstrap_v2 | Bootstrap data; posterior variance plus squared posterior-mean error; informative risk at N vs baseline risk at N+m |
| wiesenfarth_project_plugin_v2 | Likelihood data at baseline posterior-mean parameters; squared posterior-mean error; baseline risk at N vs informative risk at N-m |
| clarke_kl_v2 | Enumerate observed-row multisets, compare each baseline posterior with the informative prior using full KL |
| clarke_tkl_v2 | Same enumeration; use a baseline-posterior HDR and normalize both distributions on that region before KL |
| clarke_central_tkl_v2 | Same enumeration and normalization, with a central interval or calibrated rectangle |
| morita_curvature_v2 | Numerical log-density curvature with a user-specified epsilon prior |
| morita_2008_conjugate_1d_v2 | Analytic expected-curvature formulas for the three scalar conjugate models; epsilon_c controls prior variance inflation |
| morita_nig_joint_trace_project_v2 | NIG joint trace-curvature formula and canonical variance-inflated epsilon prior; kappa>2 |
| morita_2012_case2_schools_mc_v2 | Match prior precision determinant to expected epsilon-posterior precision determinant; lognormal tau, nested new-school data at fixed prior-mean hyperparameters |

R/W default to baseline posterior target means as the risk reference,
coordinate-wise posterior moments and nested prefixes of one pseudo-dataset per replication.
Both accept bootstrap or likelihood sampling and alternative risk components.
The common runner reduces mean risk before selection; `risk-summary` computes
paired mean and median reductions. See [risk](risk.md), [Clarke](clarke.md)
and [Morita](morita.md) for formulas and configurable components.

## Candidate-grid meanings

| Preset family / path | candidates.meaning | Interpretation of grid value m |
|---|---|---|
| Jones augmentation | number_augmented | Append m rows; direction supplies the EPSS sign |
| CP deletion | number_deleted | Retain N-m rows; direction supplies the EPSS sign |
| Lin | informative_fresh_size_reduction | Generate a fresh informative dataset of size N-m; m itself is signed |
| Reimherr | baseline_size_offset | Baseline pseudo-dataset size N+m |
| Wiesenfarth | informative_size_reduction | Informative pseudo-dataset size N-m |
| Clarke / Morita | pseudo_sample_size | Candidate pseudo-dataset size m |

In mixed-method configurations, set `candidates` inside each method entry
when meanings or values differ. `unit` is observation for NIG/Lupus and school
for the Schools new-unit design. The [option catalog](../options.md) documents
component overrides; resolved task files store the actual settings used.

## Required posterior capabilities

| Family | Posterior / prior representation | Target support |
|---|---|---|
| R/W | Certified coordinate moments | Scalar/joint; mean or median raw-risk reduction |
| Jones | PPFs or samples/weighted points, finite second moments | Scalar W2 / joint sliced W2 |
| CP central | Quantiles/CDFs or weighted support | Scalar intervals / joint rectangles |
| CP kNN-HDR (compact) | Continuous, full-dimensional comparison points | Scalar or joint; separate training, calibration and cross-coverage subsets |
| CP PDF-HDR | Target density/kernel and posterior support | Targets with an available density in their own coordinates |
| CP KDE-HDR | Nonsingular weighted support | Scalar/joint KDE regions |
| Lin–KL | Baseline joint predictive generator and analytic KL; compact entry also offers kNN KL | Analytic: three scalar conjugates. Compact kNN: continuous scalar or full-dimensional joint targets with a predictive model. |
| Clarke | Informative prior and candidate baseline posteriors | Analytic paper presets; compact full kNN KL for continuous targets with proper prior draws; advanced density-based comparisons include a specified focal protocol |
| Morita | Epsilon prior and information construction | Version-specific model/prior/target combinations |

The named manifest presets above run through `priorlens run`; compact-only choices such as kNN KL/HDR use `priorlens epss`. `risk-summary` additionally reports
paired mean/median R/W results from a shared raw-risk bank.
The [method option catalog](../options.md) describes configurable components.

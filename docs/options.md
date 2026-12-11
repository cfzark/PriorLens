# Method option catalog

This is the advanced manifest schema. For public Python/YAML/CLI arguments see the [compact API reference](compact_api.md). Options below belong in each methods entry. The [preset catalog](methods/index.md)
identifies the relevant family; [posterior settings](posterior.md) belong under
inference. Production configurations declare their method budgets explicitly.

The [manifest resolver](../priorlens/methods/registry.py) checks these keys. Compact names such as `moment_style`, `cp_region` and `stan_backend` are not manifest preset keys. In particular, compact `stan_backend: nuts` is not the spelling of a manifest `inference.backend`.

## Identity and scope

| Keys | Meaning |
|---|---|
| `preset` | Registered method preset |
| `id` | Unique configured-method identifier |
| `name` | Family populated by the preset |
| `targets` | Target IDs evaluated by this method |
| `candidates` | Method-local values, unit and meaning |
| `paths` | Jones/CP/Lin path count |
| `posterior_draws` | Draw count for sampled target representations |
| `path_group` | Shared path-bank identity for compatible generic constructions |
| `focal_protocol` | fixed_observed_anchor_v1 for focal Schools |

## Jones/CP paths and selection

| Keys | Values / meaning |
|---|---|
| `scheme` | Fixed by the method: Jones augments, CP deletes observed units without replacement. |
| `tie` | Fixed by the method: Jones prefers the positive arm on equal minima; CP splits opposite signs after minimizing absolute size. |
| `invalid_path_policy` | In the compact interface use error or redraw_whole_path; see the one-call guide. The advanced subsample runner uses error. |
| `max_path_redraws` | Maximum whole-path attempts |

## Jones distance

| Keys | Values / meaning |
|---|---|
| `quantile_grid_size` | Analytic-PPF integration points, default2000; cloud calculations use their fixed256 grid |
| `integration_rule` | quantile / empirical_sort (equal-size uniform clouds) |
| `squared` | Square the calculated distance |
| `projections` | Joint sliced-W2 direction count, manifest default 32; compact default 64 |
| `projection_rule` | random (unit sphere) / nig (2D half-step angles) / auto (nig in 2D, random above 2D) |
| `projection_seed` | Random-direction seed |

## CP regions and objectives

| Keys | Values / meaning |
|---|---|
| `region` | equal_tail / central / pdf_hdr / exact_density / kde; a target-ID mapping is also accepted |
| `alphas` | Tail-probability vector, usually [.05] |
| `alpha_weights` | Nonnegative level weights, normalized in the objective |
| `quantile_rule` | weighted_cdf / numpy_linear (uniform weights) |
| `loss_family` | Fixed to historical (H1) for CP |
| `gap_weight` | Fixed to 1 for CP |
| `cap_nominal` | Fixed to false for CP; use uncapped coverages |
| `cache_regions` | Reuse prepared regions |
| `delta` | Absolute-adequacy tolerance |
| `delta_artifact` | Setting-matched no-conflict calibration file |
| `secondary` | gap / min_m among adequate candidates |

H1 uses historical, gap_weight=1, cap_nominal=false.
See [CP](methods/cp.md) for formulas and region definitions.

## Lin

`lin_aggregation`: `select_then_average` (paper default) or
`average_then_select` for `lin_kl_predictive`. Its numeric budget is `paths`;
the signed grid must lie strictly between −N and N.

Candidate meaning: informative_fresh_size_reduction. See [Lin](methods/lin.md).

## R/W components

| Keys | Values / meaning |
|---|---|
| `risk` | posterior_mse / squared_mean / posterior_variance |
| `risk_reps` | Risk pseudo-datasets per size |
| `sampling` | bootstrap / likelihood |
| `reference_rule` | baseline_posterior_mean / legacy_plugin |
| `theta_star` | Natural-parameter plug-in vector |
| `target_reference` | Reference vector in target coordinates |
| `risk_moments` | marginal / legacy_joint |
| `risk_coupling` | nested (default): prefixes; shared_by_size / independent: historical non-nested streams |
| `risk_data_seed` | Unsigned64-bit shared-data seed |
| `risk_invalid_policy` | error / redraw_baseline_proper (NIG bootstrap) |
| `risk_max_redraws` | Redraw cap, default1000 |

risk-summary reduces the same raw bank by mean and median before matching.

## Clarke

| Keys | Values / meaning |
|---|---|
| `truncated` | Full KL / common-region truncated KL |
| `clarke_variant` | Paper-specific `clarke_empirical_exact` preset: full, baseline_only, or each_own; independent of legacy common-region presets |
| `region` | hdr / central, optionally by target |
| `alpha` | Region tail probability, default.05; also used by Lin |
| `density_engine` | exact_density / kde |
| `max_candidates` | Exhaustive-enumeration bound |
| `central_tkl_orders` | Increasing integration orders |
| `central_tkl_tolerance` | Integration tolerance, default1e-6 |
| `quantile_rule` | weighted_cdf / numpy_linear for central regions |

The feasible candidate set and exclusions are recorded.

## Morita

| Keys | Values / meaning |
|---|---|
| `epsilon_prior` | Explicit epsilon prior for generic curvature |
| `hessian_step` | Finite-difference step for generic curvature |
| `prior_predictive_reps` | Monte Carlo budget for the applicable information construction |
| `epsilon_c` | Versioned epsilon variance inflation |
| `morita_design` | new_schools_empirical_s for Schools Case2 |
| `moment_tolerance` | Schools covariance numerical tolerance |

Versioned presets construct their epsilon priors from epsilon_c.
See [Morita](methods/morita.md) for model/target definitions.

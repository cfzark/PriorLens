# How the public methods generate data

One observed dataset is the unit of analysis. Internal replications are not independent observed datasets, and posterior draws are not pseudo-observations.

| Public method | Data within one replication | Across candidate sizes and prior settings |
|---|---|---|
| Coverage | Randomly permute observed rows without replacement; compare the same retained subset in both arms. At zero deletion both posteriors use the original sample. | Nested subsets; reuse the permutation across the prior grid. |
| Moment, Reimherr default | Sample observed rows with replacement; target size N, baseline size N+m. | Nested prefixes; reuse compatible banks across prior settings. Reduce risks before selecting m. |
| Moment, Wiesenfarth style | Generate fresh responses from the likelihood at the plug-in parameter; baseline size N, target size N−m. | Nested prefixes under the same generating law. Changing the generating parameter changes the law. |
| Wasserstein | Draw one parameter vector from the full target posterior. Conditional on it, generate fresh additions independently for each size and arm. Keep the observed sample on both sides. | No nested prefixes. Reuse random inputs across the prior grid, not necessarily the resulting parameter draws or responses. |
| Lin–KL | Draw one baseline posterior parameter per path and generate fresh responses conditional on it. The target receives only the first N−m responses. | Nested prefixes of a length-(2N−1) sequence, shared across target priors; even m=0 uses fresh target data. |

Within a predictive path, responses can be dependent after integrating out the shared parameter. For models with design variables the prediction rule also specifies the design of a new unit; it does not follow from a posterior draw alone.

In the compact runner, [path setup](../priorlens/execution/compact_paths.py) pairs deletion permutations or nested risk banks across the complete grid. A worker that runs only a block of locations still checks admissibility against the full grid. For Jones, the shared inputs are random numbers: different target posteriors need not yield the same parameter or response.

For coverage and nested moment matching, `invalid_path_policy: redraw_whole_path` conditions the path bank on every required prefix being admissible across the grid. See the [defaults and audit records](compact_api.md#when-a-retained-sample-cannot-give-a-proper-posterior). A numerical failure is not evidence of an improper posterior.

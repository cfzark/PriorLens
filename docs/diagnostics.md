# Results and diagnostics

## Public `epss` output

A successful run with an output directory writes `epss.csv` and `settings.json`. Optional `details: paths` and `details: candidates` add compressed archives. CP candidate rows include both reciprocal coverages. R/W reduce risks before selecting, so they have no per-path winning m. Read the [archive columns and redraw diagnostics](compact_api.md#keep-the-evidence-behind-an-epss-estimate) before reselecting. These files describe one observed dataset, not between-dataset uncertainty. A CP split tie can give `best_m=0` with `best_abs_m>0`: zero is the signed contribution, not the location of the attained minimum. `settings.json` records baseline support and path admissibility separately. For an unchecked custom Stan posterior, successful fits do not upgrade `posterior_propriety` from `not verified`.

## Advanced manifest output

The following layout applies to `priorlens run`, not `priorlens epss`:

| File / directory | Contents |
|---|---|
| resolved_spec.json | Resolved configuration and numerical runtime fingerprint |
| manifest.tsv | Task IDs, keys and definition files |
| tasks/ | Individual task definitions |
| leaves/<task_key>/result.json | EPSS, target/method identity and summary diagnostics |
| leaves/<task_key>/curves.json | Candidate objective values |
| leaves/<task_key>/paths.json | Pathwise selections |
| leaves/<task_key>/posterior_accuracy.json | Posterior numerical diagnostics |
| leaves/<task_key>/done.json | Completed-leaf artifact hashes |
| selected.csv | Merged results |
| validation.json | Merge completeness and integrity |

R/W risk-summary additionally saves the full raw-risk bank and mean/median
reductions in its own output directory.

## Status and interpretation

| Field / status | Meaning |
|---|---|
| matched | A candidate was selected |
| unmatched | No eligible match under the applicable advanced rule; for CP with an adequacy gate no candidate passed the gate. Not the compact default. |
| inadmissible | A requested posterior is improper |
| undefined_moment | A loss requires a moment that does not exist |
| uncertified_moment | The method requires a moment whose existence could not be certified; this does not establish nonexistence |
| numerical_failure | The posterior or loss calculation failed its numerical checks |
| boundary_rate | Fraction of selections on the candidate boundary |
| match_rate | Fraction of paths satisfying the selection rule |
| path_checksum | Identity of the generated path bank |
| tie_count / runner_up_gap | Exact ties and separation from the next candidate |

With an optional research CP adequacy gate, EPSS averages the matched paths and match_rate gives
their fraction.

Posterior accuracy, matching adequacy and file integrity have separate outputs.
IS weight ESS measures sampler efficiency; EPSS measures the prior comparison.
Between-dataset SD describes outer-replication variation; within-path summaries
describe internal Monte Carlo variation.

## Resume

```bash
priorlens run --spec configs/risk_components_smoke.yaml --output results/risk --resume
```

The runner checks completed leaves and schedules missing tasks from the same
configuration. Failed attempts remain recorded under each leaf's failures/.
Completed merged experiments use a new output directory for subsequent runs.

## Numerical review

For a few fixed observed and candidate datasets, compare moments, quantiles,
cross-region probabilities and distances across numerical budgets. Replay the
same paths to measure selection changes. [Posterior computation](posterior.md)
lists the backend-specific diagnostics; [configuration](configuration.md)
defines data units and target coordinates.

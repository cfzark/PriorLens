# Contributor and agent instructions

Read README.md, docs/methods.md and the relevant parameter guide in
docs/preset.md or docs/general.md before editing. Keep the package portable and standalone.

- Preserve statistical definitions, target scales, data laws, seeds, candidate
  grids and ties unless a requested change explicitly covers them.
- Reuse numerical kernels through adapters. For kernel changes, compare full
  curves and selections in paired tests. The release inventory covers runtime sources.
- Keep region/sampler/risk variants explicit. Describe bivariate Jones as sliced W2.
- Preserve every failed-path record and distinguish numerical failure from
  the CP unmatched outcome.
- Keep the compact `epss` API separate from the advanced manifest runner. Lin uses KL only. Jones uses target-predictive augmentation; CP uses paired subsample deletion. Both use the same risk reducer: median for the logistic preset and mean otherwise unless explicitly requested. Public EPSS YAML and Python calls share one request; keep legacy versioned manifests explicit.
- Distinguish posterior computation from pseudo-data generation.
- The Stan-only posterior command takes Stan/JSON/YAML; general is NUTS and
  importance is BridgeStan IS. Keep its schema distinct from the EPSS runner,
  which uses built-ins or explicit adapters; the compact entry can instead
  resample aligned design rows and execute the Stan response RNG directly.
- Preserve aligned row IDs/design metadata and the declared EPSS unit.
- Use fresh outputs for new runs and the common missing-task recovery workflow
  for resumption. Preserve completed results and failed-attempt evidence.
- Run tests with python -m unittest discover -s tests, integrity checks with
  python tools/check_release.py, and plots into a fresh output directory.
- Refresh release_manifest.json with tools/update_manifest.py after reviewing
  shipped-file changes. Keep generated build/results/cache files out of the repo.
- Obtain explicit authorization for production batches, scheduler submissions,
  public uploads and software downloads.
- Keep runtime paths configurable and distribute source/configuration/compact
  data rather than machine-specific binaries, accounts or credentials.
- On shared HPC login nodes use small checks; schedule substantive work through
  the site's scheduler and follow its monitoring limits.

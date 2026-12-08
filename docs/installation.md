# Installation and execution

Create a virtual environment and install from the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Use `pip install -e .` for editable development. The checkout includes runnable
examples and tools. The wheel includes the Python package, the built-in Stan
source, and the three observed JSON datasets under `share/priorlens/data/` in
the installation. It does not ship precomputed EPSS tables.

## Stan/NUTS

```bash
python -m pip install '.[stan]'
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
```

Select the installation with CMDSTAN or inference.cmdstan. Compiled models are
cached under XDG_CACHE_HOME/priorlens, or the default user cache directory.
Compilation uses a POSIX file lock. The package's Stan installation command
above applies to both the public and advanced interfaces.

## Built-in models

PriorLens implements its kernels in Python, including the grouped lupus
calculation in NumPy/SciPy. No local extension build is required. The optional
Stan workflows are separate: executing a Stan model still uses its own toolchain.

## Batch execution (advanced manifest specifications)

```bash
sbatch --account=YOUR_ACCOUNT --cpus-per-task=1 --mem=4G --time=00:20:00 \
  --export=ALL,SPEC=configs/risk_components_smoke.yaml,OUTPUT=results/nig_batch \
  tools/run_slurm.sh
```

Use an immutable installed version for each batch. The common runner verifies
the planned numerical runtime when executing tasks.

For task-level scheduling:

```bash
priorlens plan --spec configs/risk_components_smoke.yaml
priorlens run-task-group --manifest results/fixtures/risk_components_smoke/manifest.tsv --group-index 0 --group-size 10
priorlens merge --root results/fixtures/risk_components_smoke
```

The group command executes one chunk; schedule the remaining group indices to
cover the complete manifest before merging.
Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 for independent serial workers.
Use `run --resume` to continue a partially completed experiment.

## Stan-only posterior workflow

The Lupus walkthrough uses a Stan model, JSON data and YAML settings:

```bash
priorlens posterior --spec examples/lupus_stan/posterior.yaml --output results/lupus_posterior
```

For IS using the same Stan density, install the BridgeStan interface:

```bash
python -m pip install '.[bridge]'
priorlens posterior --spec examples/lupus_stan/posterior.yaml --backend importance --output results/lupus_posterior_is
```

BridgeStan obtains its C++ sources on first use and compiles the model. On
offline systems, supply an existing source installation through BRIDGESTAN or
inference.bridgestan. Both backends need a C++ toolchain. Each posterior run
builds in its output directory and reuses that build across the prior grid.

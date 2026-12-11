![PriorLens — Quantify Bayesian prior impact.](docs/assets/priorlens-readme.svg)

PriorLens measures the effect of a target prior relative to a baseline. It reports that effect in units of observations as an effective prior sample size (EPSS).

## Install

Use Python 3.10 or later. If you do not already have a checkout, clone it with
`git clone https://github.com/cfzark/PriorLens.git` and enter it with
`cd PriorLens`. Run the commands below from that directory.

**Linux, macOS, or WSL**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m priorlens epss --help
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m priorlens epss --help
```

Use the PowerShell interpreter above for the built-in `epss()` examples. For the advanced task runner or custom Stan, see [Windows limitations](docs/installation.md#windows-limitations).

## Quick start

Generate 20 observations and compare two priors for their mean. The preset assumes a known observation SD of 1. At `location=0`, the target prior is normal with mean 0 and variance 0.2; the baseline is flat on [−10⁶, 10⁶].

```python
import numpy as np
from priorlens import epss

y = np.random.default_rng(42).normal(0, 1, size=20)
result = epss({"y": y.tolist()}, model="normal_known", method="coverage", location=0, seed=42)
print(result[["location", "epss"]])
```

Here the EPSS is **+4.7 observations**: on average, the best coverage match used 4.7 fewer observations under the target prior than under the baseline.

Try changing one option at a time:

- Replace `location=0` with `location_grid=[-1, 0, 1]` to compare three prior means.
- Use `method=["coverage", "wasserstein"]` for one result per method and prior setting.
- Set `candidates=[0, 1, 2, 3]` to try deleting at most three observations with coverage matching; `reps=500` sets the number of deletion paths.

For three small [conjugate examples](examples/conjugate.py), run `python -m examples.conjugate`.
For grouped estimates or binary responses, the same public call takes a small configuration:

```python
from priorlens import epss

schools = epss(config="examples/easy/realdata/schools_coverage.yaml")  # marginal log heterogeneity
logistic = epss(config="examples/easy/realdata/logistic_curvature.yaml")  # marginal slope
```

At half-t prior scale 6, the observed schools give a marginal coverage EPSS of **+5.746 schools** (500 paired deletion paths). The logistic example gives **6.8812 patients** at slope prior location 3 by analytic curvature matching. These are individual observed-data results, not averages across simulated datasets.

## Use your own Stan model

The same function takes a YAML file. This cubic Gaussian regression example computes **one joint EPSS** for the intercept, linear and cubic coefficients. The quadratic coefficient remains in the fitted model.

After the [BridgeStan setup](docs/installation.md#bridgestan-importance-sampling), run this from the repository root:

```python
from priorlens import epss

result = epss(config="examples/easy/regression/joint3.yaml")
print(result[["epss"]])
```

The [YAML](examples/easy/regression/joint3.yaml) points to the [Stan model](examples/easy/regression/polynomial.stan) and [data](examples/easy/regression/data.json), defines both priors and names the three coefficients to match. It uses importance sampling and two deletion paths for a quick demonstration. Increase the number of paths for analysis.

## Documentation

- [Methods](docs/methods.md) explains what each EPSS method measures.
- [Preset parameters](docs/preset.md) covers built-in models and options shared by both modes.
- [General parameters](docs/general.md) covers custom Stan models and Python adapters.
- [Installation](docs/installation.md) covers the Python environment and optional Stan backends.
- [Architecture](docs/architecture.md) maps the implementation and advanced commands.

## Citation

If you use PriorLens, please cite the software version you used (see [CITATION.cff](CITATION.cff)). For the methods, cite:

> Soham Das, Fangzhou Cao, and Yang Chen. *Measuring Prior Impact Through Effective Sample Size*. Unpublished manuscript.

This is the public package (0.1.0). To reproduce the paper figures, use the separate paper snapshot (0.1.0+paper), which preserves the study-specific priors, candidate grids and random streams.

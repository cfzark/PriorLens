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

## Examples

Start with the [PriorLens tutorial](examples/priorlens_tutorial.ipynb). The saved plots show how moving a normal prior changes EPSS and how three methods compare on Eight Schools. [Run it locally](docs/installation.md#interactive-tutorial) in about 15 minutes on four cores. Only the optional last cell needs BridgeStan.

For a quick terminal demo, run `python -m examples.conjugate` to compare [Gaussian, binomial and Poisson models](examples/conjugate.py).

| Choose a starting point | What to try |
| --- | --- |
| [Preset](examples/preset/) | Fit [Midge](examples/preset/midge.yaml), [Eight Schools](examples/preset/eight_schools.yaml) or [Lupus](examples/preset/lupus.yaml) with a built-in model. |
| [General](examples/general/) | Match a [single slope](examples/general/linear.yaml) or [three coefficients jointly](examples/general/joint3.yaml) in Stan. |
| [Advanced](examples/advanced/) | Customize resampling with a [Python adapter](examples/advanced/adapter.py). Start with [one slope](examples/advanced/adapter.yaml) or [compare multiple targets](examples/advanced/regression.yaml). |

### Use a built-in model

```python
from priorlens import epss

schools = epss(config="examples/preset/eight_schools.yaml")  # marginal log heterogeneity
logistic = epss(config="examples/preset/lupus.yaml")  # marginal slope
```

At half-t scale 6, coverage matching gives **+5.746 schools** over 500 paired deletion paths. At slope prior location 3, analytic curvature matching gives **6.8812 patients**.

### Use your own Stan model

The same function takes a YAML file. This cubic Gaussian regression example computes **one joint EPSS** for the intercept, linear and cubic coefficients. The quadratic coefficient remains in the fitted model.

After the [BridgeStan setup](docs/installation.md#bridgestan-importance-sampling), run this from the repository root:

```python
from priorlens import epss

result = epss(config="examples/general/joint3.yaml")
print(result[["epss"]])
```

The [YAML](examples/general/joint3.yaml) points to the [Stan model](examples/general/polynomial.stan) and [data](examples/general/data.json), defines both priors and names the three coefficients to match. It uses importance sampling and two deletion paths for a quick demonstration. Increase the number of paths for analysis.

## Documentation

- [Methods](docs/methods.md) explains what each EPSS method measures.
- [Preset parameters](docs/preset.md) covers built-in models and options shared by both modes.
- [General parameters](docs/general.md) covers custom Stan models and Python adapters.
- [Installation](docs/installation.md) covers the Python environment and optional Stan backends.
- [Architecture](docs/architecture.md) maps the implementation and advanced commands.

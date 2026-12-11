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

On Windows, use `.\.venv\Scripts\python.exe` to run a Python example file.

### Optional Stan setup

The [quick start](#quick-start) and built-in models run with the base install.
For a custom Stan model, set up a C++ compiler and GNU Make using the
[toolchain instructions](docs/installation.md#stan-toolchain). On Windows,
we recommend using WSL and creating the virtual environment there.

**BridgeStan for importance sampling** (used in the regression example below)

```bash
python -m pip install ".[bridge]"
python -c "from bridgestan.compile import get_bridgestan_path; print(get_bridgestan_path())"
```

The path check downloads the BridgeStan source if needed. The example compiles
the Stan model on its first run.

**CmdStan for NUTS**

```bash
python -m pip install ".[stan]"
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
python -c "import cmdstanpy; print(cmdstanpy.cmdstan_path())"
```

The [installation guide](docs/installation.md#stan-toolchain) covers existing
Stan installations and workflows that use both backends.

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

## Use your own Stan model

The same function takes a YAML file. This cubic Gaussian regression example computes **one joint EPSS** for the intercept, linear and cubic coefficients. The quadratic coefficient remains in the fitted model.

After the [BridgeStan setup](#optional-stan-setup), run this from the repository root:

```python
from priorlens import epss

result = epss(config="examples/easy/regression/joint3.yaml")
print(result[["epss"]])
```

The [YAML](examples/easy/regression/joint3.yaml) points to the [Stan model](examples/easy/regression/polynomial.stan) and [data](examples/easy/regression/data.json), defines both priors and names the three coefficients to match. It uses importance sampling and two deletion paths for a quick demonstration. Increase the number of paths for analysis.

## Documentation

- **[Using `epss()`](docs/compact_api.md)** covers inputs, common arguments, outputs, and Python, CLI and YAML examples.
- [Matching methods](docs/methods/index.md) and [model presets](docs/models.md) explain what each method measures and which priors and targets you can use.
- [Real-data examples](docs/cases.md) walk through Midge, Eight Schools and Lupus.
- [Documentation index](docs/README.md) covers installation, diagnostics, and advanced workflows.

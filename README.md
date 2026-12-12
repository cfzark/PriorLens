![PriorLens — Quantify Bayesian prior impact.](docs/assets/priorlens-readme.svg)

# How many observations is a prior worth?

PriorLens measures the impact of a target prior relative to a baseline prior. It reports that impact in units of observations as an effective prior sample size (EPSS).

- Access **six matching methods** through one Python function, `epss()`.
- Choose from **seven built-in models**, including conjugate families and Eight Schools.
- Bring your own **Stan model** and fit it with importance sampling or MCMC.

[Interactive tutorial](examples/priorlens_tutorial.ipynb) · [Installation](docs/installation.md) · [Methods](docs/methods.md) · [Preset API](docs/preset.md) · [General API](docs/general.md)

**New to PriorLens?** The tutorial shows how shifting a prior mean changes EPSS and compares three methods on Eight Schools. Browse the saved results on GitHub or [run the notebook locally](docs/installation.md#interactive-tutorial) in about 15 minutes on four cores. Only the optional final cell needs BridgeStan.

## Install

PriorLens requires **Python 3.10 or later**. Clone the repository if you haven't already, then run the setup commands from its root.

```bash
git clone https://github.com/cfzark/PriorLens.git
cd PriorLens
```

Check `python3 --version` on Linux, macOS or WSL, or `python --version` in PowerShell. The virtual environment uses that interpreter. To select an installed Python 3.12, replace the first command below with `python3.12 -m venv .venv` on Unix or `py -3.12 -m venv .venv` on Windows with the Python launcher.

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

In PowerShell, use `.\.venv\Scripts\python.exe` for the examples below. See [Windows limitations](docs/installation.md#windows-limitations) for custom Stan models and advanced workflows.

## Quick start

How much does the prior mean matter if the prior variance stays fixed? Generate 20 standard normal observations and compare three normal priors for the population mean. Each has variance 0.2. The model assumes a known observation SD of 1 and uses a flat baseline prior on [−10⁶, 10⁶].

```python
import numpy as np
from priorlens import epss

y = np.random.default_rng(42).normal(size=20)
result = epss(
    {"y": y.tolist()},
    model="normal_known",
    method="coverage",
    location_grid=[-1, 0, 1],
    seed=42,
)
print(result[["location", "epss"]])
```

| Prior mean | EPSS (observations) |
| ---: | ---: |
| −1 | +2.75 |
| 0 | +4.70 |
| 1 | +2.43 |

For these data, the prior centered at zero has the largest EPSS of the three. **+4.70** means that, over 100 deletion paths, the best coverage match used 4.70 fewer observations on average under the target prior than under the baseline.

Try `method=["coverage", "wasserstein"]` to compare two methods at each prior mean. See [how the methods differ](docs/methods.md) for the sign conventions and matching rules.

## Examples

Run `python -m examples.conjugate` for a quick [Gaussian, binomial and Poisson demo](examples/conjugate.py).

| Starting point | What to try |
| --- | --- |
| [Preset](examples/preset/) | Compare three methods on [Midge](examples/preset/midge.yaml), measure the effect of a scale prior in [Eight Schools](examples/preset/eight_schools.yaml), or match slope curvature in [Lupus](examples/preset/lupus.yaml). |
| [General](examples/general/) | Use Stan to match [one slope](examples/general/linear.yaml) or [three coefficients jointly](examples/general/joint3.yaml). |
| [Advanced](examples/advanced/) | Customize resampling with a [Python adapter](examples/advanced/adapter.py) or compare [multiple targets](examples/advanced/regression.yaml). |

### Use your own Stan model

After [setting up BridgeStan](docs/installation.md#bridgestan-importance-sampling), try `epss(config="examples/general/linear.yaml")`. Adapt the [Stan model](examples/general/linear.stan), [data](examples/general/data.json) and [prior settings](examples/general/linear.yaml) to your regression.

## Documentation

- [Methods](docs/methods.md) explains what each EPSS estimate measures.
- [Preset API](docs/preset.md) and [General API](docs/general.md) cover built-in and custom models.
- [Architecture](docs/architecture.md) describes the implementation and advanced workflows.

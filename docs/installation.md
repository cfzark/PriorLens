# Installation

## Python environment

From the repository directory, with Python 3.10 or later:

```bash
python3 -m venv .venv && source .venv/bin/activate && python -m pip install .
```

On Windows PowerShell, this equivalent command works without activation:

```powershell
cmd.exe /d /c "python -m venv .venv && .venv\Scripts\python.exe -m pip install ."
```

The base install is enough for the [quick start](../README.md#quick-start) and
the built-in models. In PowerShell, use `.\.venv\Scripts\python.exe` to run
examples.

## Stan toolchain

For a custom Stan model, set up a C++ compiler and GNU Make first. On Ubuntu,
Debian or WSL with Ubuntu, run `sudo apt update && sudo apt install build-essential`.
On macOS, run `xcode-select --install`. On Windows, use WSL for the Stan examples
below and create the virtual environment there. See the
[Stan toolchain guide](https://mc-stan.org/docs/cmdstan-guide/installation.html).

## BridgeStan importance sampling

For the [Stan regression example](../README.md#use-your-own-stan-model), run
this in the active virtual environment:

```bash
python -m pip install ".[bridge]"
```

BridgeStan downloads its source when it first compiles a model. For an existing
source installation, set `BRIDGESTAN` to its top-level directory. See the
[BridgeStan installation guide](https://roualdes.us/bridgestan/v2.8.0/languages/python.html).

## Stan/NUTS

For NUTS, run this in the active virtual environment:

```bash
python -m pip install ".[stan]" && install_cmdstan
```

If you already have CmdStan, install the `.[stan]` extra and set `CMDSTAN` to
its location. See the [NUTS example](../examples/easy/regression/joint3_nuts.yaml)
and the [CmdStanPy installation guide](https://mc-stan.org/cmdstanpy/installation.html).

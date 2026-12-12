# Installation

## Python environment

Use Python 3.10 or later. Run the commands from the repository directory.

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

The base install is enough for the [quick start](../README.md#quick-start) and
the built-in models. In PowerShell, use `.\.venv\Scripts\python.exe` to run
examples.

## Interactive tutorial

From the repository root, use the virtual environment above. The teaching extra installs PriorLens, JupyterLab and an IPython kernel together.

**Linux, macOS, or WSL**

```bash
python -m pip install ".[teaching]"
python -m jupyterlab examples/priorlens_tutorial.ipynb
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m pip install ".[teaching]"
.\.venv\Scripts\python.exe -m jupyterlab examples/priorlens_tutorial.ipynb
```

In the [tutorial](../examples/priorlens_tutorial.ipynb), select **Restart Kernel and Run All Cells**. The main analysis runs offline with up to four workers and includes the data. To run the optional slope comparison, complete the [BridgeStan setup](#bridgestan-importance-sampling) in the same environment, then set `RUN_STAN = True` in the final cell.

## Windows limitations

- **Native Windows:** the base install and built-in `epss()` examples do not require Unix file locks. The advanced manifest worker (`priorlens run`, `run-task` and `run-task-group`) and the advanced provider's shared CmdStan compilation cache use `fcntl`, which is not available on native Windows. These paths can fail even with a single worker.
- **Custom Stan:** the compact Stan interface uses a different compilation path. Native Windows is not verified for that workflow; we recommend running the Stan examples in WSL. Install Python and the Stan toolchain *inside* WSL.

## Stan toolchain

For a custom Stan model, set up a C++ compiler and GNU Make first. On Windows,
use WSL for the Stan examples below and create the virtual environment there.
On Ubuntu, Debian, or WSL with Ubuntu, run these commands.

```bash
sudo apt update
sudo apt install build-essential
```

On macOS, run `xcode-select --install`. See the
[Stan toolchain guide](https://mc-stan.org/docs/cmdstan-guide/installation.html).

## BridgeStan importance sampling

For the [Stan regression example](../README.md#use-your-own-stan-model), run
this in the active virtual environment:

```bash
python -m pip install ".[bridge]"
python -c "from bridgestan.compile import get_bridgestan_path; print(get_bridgestan_path())"
```

The path check downloads the BridgeStan source if needed. The example compiles
the Stan model on its first run. To reuse an existing source installation, set
`BRIDGESTAN` to its top-level directory before running the path check. See the
[BridgeStan installation guide](https://roualdes.us/bridgestan/v2.8.0/languages/python.html).

## CmdStan for NUTS

For NUTS, run this in the active virtual environment:

```bash
python -m pip install ".[stan]"
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
python -c "import cmdstanpy; print(cmdstanpy.cmdstan_path())"
```

To reuse an existing CmdStan installation, install the `.[stan]` extra, set
`CMDSTAN` to the installation directory, and run the path check. See the
[NUTS example](../examples/general/joint3_nuts.yaml) and the
[CmdStanPy installation guide](https://mc-stan.org/cmdstanpy/installation.html).

To use both backends, run both setups in the same virtual environment. Some
NUTS workflows also use BridgeStan for parameter information, predictive
responses, or density evaluation.

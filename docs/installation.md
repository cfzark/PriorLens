# Installation

## Choose your installation

Each option includes PriorLens. In the [environment setup](#python-environment) below, use the install command for your goal. You can also run it later in the same environment to add features.

| What you want to do | Install command |
| --- | --- |
| Run the [quick start](../README.md#quick-start) or use built-in models | `python -m pip install .` |
| Run the [interactive tutorial](#interactive-tutorial) | `python -m pip install ".[teaching]"` |
| Use Stan with importance sampling | `python -m pip install ".[bridge]"` |
| Use Stan with NUTS across all six methods | `python -m pip install ".[bridge,stan]"` |

For either Stan option, also set up the [Stan toolchain](#stan-toolchain). On Windows, we recommend using [WSL](#windows-limitations) from the start for Stan.

## Python environment

PriorLens requires **Python 3.10 or later**. We recommend **Python 3.12**. [Clone the repository](../README.md#install) and run the commands from its root.

Check `python3 --version` on Linux, macOS or WSL, or `python --version` in PowerShell. To select an installed Python 3.12, replace the first command in your block with `python3.12 -m venv .venv` on Unix or `py -3.12 -m venv .venv` on Windows with the Python launcher.

**Linux, macOS, or WSL**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m priorlens epss --help
```

**Windows PowerShell**

In the table above, replace `python` with `.\.venv\Scripts\python.exe` to use the virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m priorlens epss --help
```

## Interactive tutorial

From the repository root, launch JupyterLab in your [Python environment](#python-environment). If you already installed `.[teaching]`, skip the first line in your block.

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

In the [notebook](../examples/priorlens_tutorial.ipynb), select **Restart Kernel and Run All Cells**. The main analysis runs offline with the included data and uses up to four workers by default.

**Optional Stan example.** Complete the [BridgeStan setup](#bridgestan-importance-sampling) in the same environment. Run the first code cell to load the imports and settings, then set `RUN_STAN = True` in the final cell and run it.

## Stan toolchain

Both Stan backends require a C++ compiler and GNU Make. On Ubuntu, Debian or Ubuntu in WSL, run the following commands.

```bash
sudo apt update
sudo apt install build-essential
```

On macOS, run `xcode-select --install`. See the [Stan toolchain guide](https://mc-stan.org/docs/cmdstan-guide/installation.html).

For importance sampling, complete the BridgeStan step below. For NUTS across all six methods, complete both steps in the same environment.

### BridgeStan importance sampling

The [Stan regression example](../README.md#use-your-own-stan-model) and the optional tutorial cell use BridgeStan. After installing the [build tools](#stan-toolchain), run the commands below in your active environment. Skip the first line if you already installed `.[bridge]` or `.[bridge,stan]`.

```bash
python -m pip install ".[bridge]"
python -c "from bridgestan.compile import get_bridgestan_path; print(get_bridgestan_path())"
```

The path check downloads the BridgeStan source if needed. To reuse an existing copy, set `BRIDGESTAN` to its top-level directory before running the check. PriorLens compiles the Stan model when you run the example. See the [BridgeStan installation guide](https://roualdes.us/bridgestan/v2.8.0/languages/python.html).

### CmdStan for NUTS

CmdStan draws posterior samples with NUTS. When you use methods beyond `coverage`, PriorLens also uses BridgeStan to read model parameters, generate predictions or evaluate densities.

Skip the first line if you already installed `.[bridge,stan]`. If you already have CmdStan, set `CMDSTAN` to its installation directory and skip the second line.

```bash
python -m pip install ".[bridge,stan]"
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
python -c "import cmdstanpy; print(cmdstanpy.cmdstan_path())"
```

See the [NUTS example](../examples/general/joint3_nuts.yaml) and the [CmdStanPy installation guide](https://mc-stan.org/cmdstanpy/installation.html).

## Windows limitations

The built-in `epss()` examples do not require Unix file locks. For custom Stan models, we recommend installing Python and the Stan toolchain inside WSL and creating a separate virtual environment there. We have not verified this workflow on native Windows.

Advanced manifest workers (`priorlens run`, `run-task` and `run-task-group`) and the advanced provider's shared CmdStan compilation cache use `fcntl`, which is unavailable on native Windows. These workflows can fail even with one worker.

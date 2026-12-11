"""Smoke-test an installed wheel, not the source checkout (run with python -I)."""
from importlib.metadata import distribution
from importlib.resources import files
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    import priorlens

    dist = distribution("priorlens-science")
    installed = Path(dist.locate_file("priorlens/__init__.py")).resolve()
    assert Path(priorlens.__file__).resolve() == installed
    assert not installed.is_relative_to(Path(__file__).resolve().parents[1] / "priorlens"), "checkout shadows wheel"
    modules = {p.parts[0] for p in dist.files if p.suffix == ".py"}
    assert modules == {"priorlens"}, modules
    assert not any("_legacy" in p.parts or p.name in {"predictive_coverage.py", "nig_cp.py", "lin_runner.py"} for p in dist.files)
    inputs = {p.name for p in dist.files if p.as_posix().endswith((".json", ".csv")) and "data" in p.parts}
    assert not inputs, inputs
    assert not any("replay" in p.parts for p in dist.files)
    assert "parameters" in files("priorlens.inference").joinpath("stan", "builtin.stan").read_text()
    assert all(hasattr(priorlens, name) for name in priorlens.__all__)
    with tempfile.TemporaryDirectory() as outside:
        subprocess.run([sys.executable, "-I", "-m", "priorlens", "epss", "--help"],
                       check=True, cwd=outside, stdout=subprocess.DEVNULL)
        result = priorlens.epss({"y": [-1., 0., 1., 2.]}, model="normal_known",
                                method=["coverage", "wasserstein", "moment"],
                                candidates=[0, 1], reps=2, workers=1)
        assert len(result) == 3 and result.epss.notna().all()
    print("Installed wheel: one namespace; public API, CLI, Stan resource and three methods OK.")


if __name__ == "__main__":
    main()

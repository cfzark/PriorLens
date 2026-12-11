"""Public compact Python/YAML interface for EPSS."""
from pathlib import Path
import yaml

from priorlens.execution.compact import _run


def epss(data=None, *, config=None, **options):
    """Estimate EPSS for one observed dataset across the requested methods and priors.

    Pass a data mapping or JSON path, or supply a compact YAML via `config`.
    Paths written in YAML are relative to that file. Explicit keyword options
    override YAML. `target` names one marginal or one joint target;
    `location_grid` lists exact prior settings, not candidate sample sizes.

    Return a pandas DataFrame with one row per method, target and prior
    setting. Resolved settings are available in `frame.attrs["settings"]`.
    Use a fresh `output` directory and `details="candidates"` to keep the
    evidence behind selections. This is not the advanced manifest runner.
    """
    settings = {}
    if config:
        path = Path(config).resolve()
        settings = yaml.safe_load(path.read_text())
        if not isinstance(settings, dict):
            raise ValueError("Expected a YAML mapping")
        for key in ("data","stan","adapter","output"):
            if key in settings:
                settings[key] = path.parent/settings[key]
        if isinstance(settings.get("epsilon_prior"),str):
            settings["epsilon_prior"]=path.parent/settings["epsilon_prior"]
    if data is not None:
        options["data"] = data
    if "targets" in options and "target" not in options:
        settings.pop("target", None)
    if "target" in options and "targets" not in options:
        settings.pop("targets", None)
    if "location_grid" in options and "location" not in options:
        settings.pop("location", None)
        settings.pop("step", None)
    if "location" in options and "location_grid" not in options:
        settings.pop("location_grid", None)
    settings.update(options)
    if isinstance(settings.get("epsilon_prior"),(str,Path)):
        settings["epsilon_prior"]=yaml.safe_load(Path(settings["epsilon_prior"]).read_text())
    if settings.get("paper_rep") is not None:
        if settings.get("seed_scheme","sha256_64_v2")!="sha256_64_v2":
            raise ValueError("paper_rep uses the production 64-bit seed scheme")
        settings["seed_scheme"]="sha256_64_v2"
    if any(str(k).startswith("_") for k in settings):
        raise ValueError("Private execution options cannot be supplied")
    return _run(**settings, _request=settings)

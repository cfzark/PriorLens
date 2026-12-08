"""Public moment options, translated to the existing nested-risk engine."""
import numpy as np


def _vector(value, size, name):
    a = np.atleast_1d(value)
    if a.shape != (size,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain {size} finite numeric value(s)")
    return a.astype(float).tolist()


def moment_options(style, model, target, reference, sampling, loss, varying_side, theta_star):
    rh = style == "reimherr"
    defaults = ("bootstrap", "posterior_mse", "baseline") if rh else ("likelihood", "squared_mean", "target")
    sampling, loss, side = (d if v is None else v for d, v in zip(defaults, (sampling, loss, varying_side)))
    for key, value, allowed in (("sampling", sampling, ("bootstrap", "likelihood")),
                                ("loss", loss, ("posterior_mse", "squared_mean")),
                                ("varying_side", side, ("baseline", "target"))):
        if value not in allowed:
            raise ValueError(f"{key} must be one of {allowed}")
    preset = "reimherr_project_bootstrap_v2" if side == "baseline" else "wiesenfarth_project_plugin_v2"
    spec = dict(preset=preset, sampling=sampling, risk=loss)
    if isinstance(reference, str) and reference != "baseline_mean":
        raise ValueError("reference must be baseline_mean or a value in target coordinates")
    if reference is not None and not isinstance(reference, str):
        spec["target_reference"] = _vector(reference, target.dimension, "reference")
        if sampling == "likelihood" and theta_star is None:
            if ([c.variable for c in target.coordinates] != list(model.variables)
                    or any(c.transform != "identity" or c.scale != 1 for c in target.coordinates)):
                raise ValueError("Also supply theta_star in full model coordinates for likelihood sampling with this reference")
            theta_star = spec["target_reference"]
    if theta_star is not None:
        if sampling != "likelihood":
            raise ValueError("theta_star is used only with likelihood sampling")
        spec["theta_star"] = _vector(theta_star, model.dimension, "theta_star")
    if model.name == "nig" and sampling == "bootstrap" and side == "baseline":
        spec["risk_invalid_policy"] = "redraw_baseline_proper"
    return spec

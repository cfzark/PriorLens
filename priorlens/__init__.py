"""Public PriorLens API. Numerical backends load on first use."""

from importlib import import_module

from priorlens.api import epss, run, validate

__version__ = "0.1.0"

_LAZY_EXPORTS = {
    "TargetSpec": "core",
    "Coordinate": "core",
    "Measure": "core",
    "DefinitionError": "core",
    "NumericalFailure": "core",
    "InadmissiblePosterior": "core",
    "BuiltinModel": "models.builtin",
    "PosteriorProvider": "inference.provider",
    "Wasserstein": "matching.losses",
    "Coverage": "matching.losses",
    "posterior": "inference.stan_posterior",
    "validate_posterior": "inference.stan_posterior",
}
__all__ = ["epss", "run", "validate", *_LAZY_EXPORTS]


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{_LAZY_EXPORTS[name]}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))

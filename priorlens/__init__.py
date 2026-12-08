"""Public PriorLens API. Import epss here for a one-call analysis."""
from priorlens.core import TargetSpec, Coordinate, Measure, DefinitionError, NumericalFailure, InadmissiblePosterior
from priorlens.models.builtin import BuiltinModel
from priorlens.inference.provider import PosteriorProvider
from priorlens.matching.losses import Wasserstein, Coverage
from priorlens.api import validate, run
from priorlens.easy import epss
from priorlens.inference.stan_posterior import posterior, validate_posterior

__version__ = "0.1.0"
__all__ = ["TargetSpec", "Coordinate", "Measure", "DefinitionError", "NumericalFailure",
           "BuiltinModel", "PosteriorProvider", "Wasserstein", "Coverage", "validate", "run",
           "posterior", "validate_posterior", "epss", "InadmissiblePosterior"]

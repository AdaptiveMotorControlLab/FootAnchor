"""FootAnchor for quadrupeds: causal camera-scale refinement from planted paws."""

from .body import PAW_ORDER, DogBody, run_footanchor
from .observer import ObserverConfig, QuadrupedFootAnchor
from .stance import StanceConfig, StanceDetector

__version__ = "0.1.0"
__all__ = ["PAW_ORDER", "DogBody", "ObserverConfig", "QuadrupedFootAnchor", "StanceConfig", "StanceDetector",
           "run_footanchor"]

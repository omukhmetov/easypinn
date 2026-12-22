"""easypinn: physics simulations with neural networks in a few lines."""

from .geometry import Geometry
from .messages import EasyPinnError, set_language
from .poisson import Poisson2D
from .rod import Heat1D, Wave1D
from .shape import Flux, PoissonShape

__all__ = ["Heat1D", "Wave1D", "Poisson2D", "PoissonShape", "Geometry", "Flux", "set_language", "EasyPinnError"]
__version__ = "0.2.0.dev0"

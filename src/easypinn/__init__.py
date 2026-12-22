"""easypinn: physics simulations with neural networks in a few lines."""

from .messages import EasyPinnError, set_language
from .poisson import Poisson2D
from .rod import Heat1D, Wave1D

__all__ = ["Heat1D", "Wave1D", "Poisson2D", "set_language", "EasyPinnError"]
__version__ = "0.1.0.dev0"

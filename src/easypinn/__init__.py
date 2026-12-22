"""easypinn: heat transfer with neural networks in a few lines."""

from .geometry import Geometry
from .messages import EasyPinnError, set_language
from .poisson import Poisson2D
from .rod import Heat1D
from .shape import Flux, PoissonShape
from .template import make_template

__all__ = ["Heat1D", "Poisson2D", "PoissonShape", "Geometry", "Flux", "make_template", "set_language", "EasyPinnError"]
__version__ = "0.3.0.dev0"

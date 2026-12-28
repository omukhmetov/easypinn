"""easypinn: heat transfer with neural networks in a few lines."""

from .flow import FlowShape
from .geometry import Geometry
from .messages import EasyPinnError, set_language
from .poisson import Poisson2D
from .rod import Heat1D
from .shape import Flux, PoissonShape
from .template import make_channel_template, make_convection_template, make_flow_template, make_sensor_template, make_template

__all__ = [
    "Heat1D", "Poisson2D", "PoissonShape", "FlowShape", "Geometry", "Flux",
    "make_template", "make_channel_template", "make_flow_template", "make_convection_template", "make_sensor_template",
    "set_language", "EasyPinnError",
]
__version__ = "0.17.0"

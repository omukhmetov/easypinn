"""Poisson2D: steady state on a rectangle, for example a heated plate."""

import math

import numpy as np
import torch
from scipy.sparse import diags, identity, kron
from scipy.sparse.linalg import spsolve

from .inputs import DTYPE, field, number, require_finite
from .messages import fail
from .problem import Problem
from .result import PlaneResult


class Poisson2D(Problem):
    """Steady state on a rectangle: -conductivity * (u_xx + u_yy) = source.

    A positive source heats the plate.
    source: a number or a string with x and y.
    edges: value on all four edges. Or give left and right (strings with y)
    and top and bottom (strings with x) separately.
    conductivity: thermal conductivity of the material, a number.
    """

    _hints = ("hint_smoother",)
    _result_type = PlaneResult

    def __init__(self, width, height, source, edges=None, *, left=None, right=None, top=None, bottom=None,
                 conductivity=1):
        self.width = number("width", width, positive=True)
        self.height = number("height", height, positive=True)
        self.conductivity = number("conductivity", conductivity, positive=True)
        sides = {"left": left, "right": right, "top": top, "bottom": bottom}
        given = [value is not None for value in sides.values()]
        if (edges is None and not all(given)) or (edges is not None and any(given)):
            fail("edges")
        if edges is not None:
            number("edges", edges)
            sides = dict.fromkeys(sides, edges)
        self._source = field("source", source, ("x", "y"))
        self._sides = {
            name: field(name, value, ("y",) if name in ("left", "right") else ("x",))
            for name, value in sides.items()
        }

        line = torch.linspace(0, 1, 201, dtype=DTYPE)
        values = {name: require_finite(name, self._side(name, line)) for name in self._sides}
        x, y = (part.reshape(-1) for part in torch.meshgrid(line[::4], line[::4], indexing="ij"))
        source = require_finite("source", self._heating(x * self.width, y * self.height))
        self._short = min(self.width, self.height)
        everything = torch.cat(list(values.values()))
        size = float(everything.abs().max())
        spread = float(everything.max() - everything.min())
        spread = spread if spread > 1e-9 * size else 0.0
        self._scale = max(spread, float(source.abs().max()) * self._short**2 / 8) or size or 1.0

        # Corner (cx, cy): how much the upright edge differs from the flat edge there.
        self._jumps = []
        for cx, upright in ((0, "left"), (1, "right")):
            for cy, flat in ((0, "bottom"), (1, "top")):
                jump = float(values[upright][-cy] - values[flat][-cx])
                if abs(jump) > 1e-9 * self._scale:
                    self._jumps.append((cx, cy, jump))

    def _heating(self, x, y):
        return self._source(x, y) / self.conductivity

    def _side(self, name, place):
        return self._sides[name](place * (self.height if name in ("left", "right") else self.width))

    def _to_unit(self, x, y):
        return x / self.width, y / self.height

    @property
    def _equation(self):
        # -(u_xx + u_yy) = source, multiplied by the shorter side squared
        return (0.0, 0.0, (self._short / self.width) ** 2, (self._short / self.height) ** 2)

    def _load(self, x, y):
        return self._heating(x * self.width, y * self.height) * self._short**2

    def _points(self, a, b):
        return a, b

    def _network_inputs(self, x, y):
        return x, y

    def _factor(self, x, y):
        return 16 * x * (1 - x) * y * (1 - y) * self._scale

    def _corners(self, x, y, upright=False):
        """Where two edges meet at different values the answer jumps. The angle
        around the corner satisfies the equation exactly and carries that jump.
        Exactly at a corner both edge values are possible; upright picks the edge."""
        total = torch.zeros_like(x)
        for cx, cy, jump in self._jumps:
            across = (x - cx).abs() * self.width
            along = (y - cy).abs() * self.height
            if upright:
                along = along.clamp_min(1e-300)
            if upright:
                along = along.clamp_min(1e-300)
            total = total + jump * (2 / math.pi) * torch.atan2(along, across)
        return total

    def _known(self, x, y):
        """A smooth surface that takes the right values on all four edges."""
        zero, one = torch.zeros_like(x), torch.ones_like(x)

        def rest(name, px, py):
            upright = name in ("left", "right")
            return self._side(name, py if upright else px) - self._corners(px, py, upright)

        surface = (
            (1 - x) * rest("left", zero, y)
            + x * rest("right", one, y)
            + (1 - y) * rest("bottom", x, zero)
            + y * rest("top", x, one)
        )
        for cx, wx in ((zero, 1 - x), (one, x)):
            for cy, wy, flat in ((zero, 1 - y, "bottom"), (one, y, "top")):
                surface = surface - wx * wy * rest(flat, cx, cy)
        return surface + self._corners(x, y)

    def _reference(self, cells=160):
        """The classical five-point finite difference scheme."""
        line = np.linspace(0, 1, cells + 1)
        inner = line[1:-1]
        places = torch.tensor(inner, dtype=DTYPE)
        n = cells - 1
        second = diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n))
        hx, hy = self.width / cells, self.height / cells
        # Rows of the grid are y, columns are x.
        matrix = kron(identity(n), second) / hx**2 + kron(second, identity(n)) / hy**2
        px, py = np.meshgrid(inner * self.width, inner * self.height)
        right_side = -self._heating(torch.tensor(px.ravel()), torch.tensor(py.ravel())).numpy().reshape(n, n).copy()
        right_side[:, 0] -= self._side("left", places).numpy() / hx**2
        right_side[:, -1] -= self._side("right", places).numpy() / hx**2
        right_side[0] -= self._side("bottom", places).numpy() / hy**2
        right_side[-1] -= self._side("top", places).numpy() / hy**2
        return px, py, spsolve(matrix.tocsc(), right_side.ravel()).reshape(n, n)

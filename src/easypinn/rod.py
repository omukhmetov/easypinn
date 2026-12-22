"""Heat1D: a rod with given temperatures at both ends.

Inside, x runs from 0 to 1 and time is dimensionless, so the user's units do
not affect training. Starting values and ends are built into the formula for
the answer, so the network only has to learn the equation itself.
"""

import math

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.sparse import diags

from .inputs import DTYPE, field, number, require_finite
from .problem import Problem
from .result import TimeResult


def _derivative(function, place, order=1):
    """Derivative of a one-variable function at one place."""
    with torch.enable_grad():
        place = torch.tensor([float(place)], dtype=DTYPE, requires_grad=True)
        value = function(place) + 0 * place**3
        for _ in range(order):
            value = torch.autograd.grad(value.sum(), place, create_graph=True)[0]
    return float(value.detach())


class Heat1D(Problem):
    """Temperature of a rod: u_t = diffusivity * u_xx.

    length, time: size of the rod and how long to simulate.
    left, right: temperatures of the ends, a number or a string with t.
    initial: starting temperature, a number or a string with x.
    """

    _hints = ("hint_time", "hint_smoother")
    _result_type = TimeResult

    def __init__(self, length, diffusivity, left, right, initial, time):
        self.diffusivity = number("diffusivity", diffusivity, positive=True)
        self._setup(length, left, right, initial, time, lambda L: self.diffusivity / L**2)
        # A finely waved start fades faster: compare its curvature with its size.
        rate = self._curvature(self._start_above_ends)
        self._waviness = (max(math.sqrt(rate) / math.pi, 1.0), 1.0)
        self._fade_time = 1 / min(max(rate, 10.0), 1e4)
        # How fast each end changes at first, minus the pace that the start asks for.
        self._pace_left, self._pace_right = (
            _derivative(end, 0) / self._pace - _derivative(self._initial, place, 2) * self.length**2
            for end, place in ((self._left, 0), (self._right, self.length))
        )

    # u_t - u_xx = 0
    _equation = (0.0, 1.0, -1.0, 0.0)

    def _points(self, a, b):
        # Heat changes fastest at the start: points and network use log time.
        span = math.log1p(self._end / self._fade_time)
        return a, self._fade_time * torch.expm1(b * span)

    def _network_inputs(self, x, t):
        return x, torch.log1p(t / self._fade_time) / math.log1p(self._end / self._fade_time)

    def _factor(self, x, t):
        return 4 * x * (1 - x) * t / (t + min(self._fade_time, self._end)) * self._scale

    def _known(self, x, t):
        """Ends and start, plus textbook solutions for what is sharp at the ends.

        When an end is suddenly heated the answer jumps at t = 0 (erf), and when
        its temperature starts to change at a wrong pace the slope jumps.
        """
        root = 2 * torch.sqrt(t.clamp_min(1e-300))
        sharp = 0.0
        for place, jump, pace in (
            (x, self._corner_left, self._pace_left),
            (1 - x, self._corner_right, self._pace_right),
        ):
            far = 1 / root
            sharp = sharp + jump * (torch.erf(place / root) - place * torch.erf(far))
            ramp = self._ramp(place / root) - place * self._ramp(far) - (1 - place)
            sharp = sharp + pace * t * ramp
        fade = self._fade_time / (self._fade_time + t)
        return self._between_ends(x, t) + sharp + fade * self._start_above_ends(x)

    @staticmethod
    def _ramp(z):
        """Heat entering from an end whose temperature grows evenly with time."""
        z = z.clamp_max(1e3)
        return (1 + 2 * z**2) * torch.erfc(z) - 2 / math.sqrt(math.pi) * z * torch.exp(-(z**2))

    def _reference(self):
        """Finite differences in space, an adaptive stiff solver in time."""
        x, t = self._grid()
        step = x[1] - x[0]
        inner = len(x) - 2
        matrix = diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(inner, inner), format="csc") / step**2

        def rate(moment, u):
            out = matrix @ u
            out[0] += self._numpy_end(self._left, moment)[0] / step**2
            out[-1] += self._numpy_end(self._right, moment)[0] / step**2
            return out

        start = self._initial(torch.tensor(x * self.length, dtype=DTYPE)).numpy()
        solved = solve_ivp(
            rate, (0, self._end), start[1:-1], method="BDF", t_eval=t, jac=matrix,
            rtol=1e-6, atol=1e-8 * self._scale,
        )
        # The start is kept: it sets the scale when everything later fades to zero.
        return x[None, 1:-1] * self.length, t[:, None] / self._pace, solved.y.T

    def _setup(self, length, left, right, initial, time, pace):
        """pace: how much dimensionless time passes per unit of the user's time."""
        self.length = number("length", length, positive=True)
        self.time = number("time", time, positive=True)
        self._pace = pace(self.length)
        self._end = self.time * self._pace
        self._left = field("left", left, ("t",))
        self._right = field("right", right, ("t",))
        self._initial = field("initial", initial, ("x",))

        x = torch.linspace(0, 1, 401, dtype=DTYPE)
        start = require_finite("initial", self._initial(x * self.length))
        moments = x * self.time
        ends = [
            require_finite("left", self._left(moments)),
            require_finite("right", self._right(moments)),
        ]
        zero = torch.zeros(1, dtype=DTYPE)
        self._corner_left = float(start[0] - self._left(zero))
        self._corner_right = float(start[-1] - self._right(zero))
        everything = torch.cat([start, *ends])
        size = float(everything.abs().max())
        spread = float(everything.max() - everything.min())
        # A constant 300 K everywhere has no spread; fall back to its size.
        self._scale = spread if spread > 1e-9 * size else (size or 1.0)

    def _to_unit(self, x, t):
        return x / self.length, t * self._pace

    def _between_ends(self, x, t):
        moment = t / self._pace
        return self._left(moment) * (1 - x) + self._right(moment) * x

    def _start_above_ends(self, x):
        """Starting values minus the straight line between the ends; zero at both ends."""
        zero = torch.zeros_like(x)
        line = self._between_ends(x, zero)
        jump = self._corner_left * (1 - x) + self._corner_right * x
        return self._initial(x * self.length) - line - jump

    def _curvature(self, shape):
        """Size of the second derivative relative to the shape itself: (pi*k)**2 for sin(pi*k*x)."""
        x = torch.linspace(0, 1, 401, dtype=DTYPE)
        values = shape(x)
        size = float(values.norm())
        if size <= 1e-9 * self._scale:
            return 0.0
        return float(torch.diff(values, n=2).norm()) / size / float(x[1] - x[0]) ** 2

    def _grid(self, nodes=401, moments=41):
        x = np.linspace(0, 1, nodes)
        t = np.linspace(0, self._end, moments)
        return x, t

    def _numpy_end(self, which, t):
        moments = torch.tensor(np.atleast_1d(t) / self._pace, dtype=DTYPE)
        return which(moments).numpy()

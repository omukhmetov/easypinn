"""Heat1D and Wave1D: problems on a segment, with values held at both ends.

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
from .messages import fail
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


class _Segment(Problem):
    _hints = ("hint_time", "hint_smoother")
    _result_type = TimeResult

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


class Heat1D(_Segment):
    """Temperature of a rod: u_t = diffusivity * u_xx.

    length, time: size of the rod and how long to simulate.
    left, right: temperatures of the ends, a number or a string with t.
    initial: starting temperature, a number or a string with x.
    """

    _quantity = "temperature"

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


class Wave1D(_Segment):
    """Motion of a string: u_tt = speed**2 * u_xx.

    speed: how fast waves run along the string.
    left, right: positions of the ends, a number or a string with t.
    initial, initial_velocity: starting shape and velocity, a number or a string with x.
    """

    _quantity = "displacement"

    def __init__(self, length, speed, left, right, initial, time, initial_velocity=0):
        self.speed = number("speed", speed, positive=True)
        self._setup(length, left, right, initial, time, lambda L: self.speed / L)
        self._velocity = field("initial_velocity", initial_velocity, ("x",))
        x = torch.linspace(0, 1, 401, dtype=DTYPE)
        velocity = require_finite("initial_velocity", self._velocity(x * self.length)) / self._pace
        self._scale = max(self._scale, float(velocity.abs().max()))

        zero = torch.zeros(1, dtype=DTYPE)
        ends = (
            ("left", self._left, 0.0, self._corner_left),
            ("right", self._right, 1.0, self._corner_right),
        )
        for side, end, place, corner in ends:
            if abs(corner) > 1e-6 * self._scale:
                wanted = float(end(zero))
                fail("ends_mismatch", name="initial", side=side,
                     got=f"{wanted + corner:.4g}", expected=f"{wanted:.4g}")
            wanted = _derivative(end, 0)
            got = float(self._velocity(torch.tensor([place * self.length], dtype=DTYPE)))
            if abs(got - wanted) > 1e-6 * self._scale * self._pace:
                fail("ends_mismatch", name="initial_velocity", side=side,
                     got=f"{got:.4g}", expected=f"{wanted:.4g}")

    @property
    def _waviness(self):
        # A shape sin(pi*k*x) also swings k*time half-waves in dimensionless time.
        rates = [self._curvature(self._start_above_ends), self._curvature(self._push)]
        tone = min(max(math.sqrt(max(rates)) / math.pi, 1.0), 40.0)
        return (tone, max(tone * self._end / 2, 1.0))

    # u_tt - u_xx = 0
    _equation = (0.0, 0.0, -1.0, 1.0)

    def _points(self, a, b):
        return a, b * self._end

    def _network_inputs(self, x, t):
        return x, t / self._end

    def _factor(self, x, t):
        return 4 * x * (1 - x) * self._swing(t) * self._scale

    def _known(self, x, t):
        moving = self._start_above_ends(x) + t * self._push(x)
        return self._between_ends(x, t) + moving * (1 - self._swing(t))

    def _swing(self, t):
        """Goes from 0 at the start to 1 within about one swing of the shortest wave."""
        phase = (self._waviness[0] * t) ** 2
        return phase / (1 + phase)

    def _push(self, x):
        """Starting velocity above that of the ends."""
        line_velocity = _derivative(self._left, 0) * (1 - x) + _derivative(self._right, 0) * x
        return (self._velocity(x * self.length) - line_velocity) / self._pace

    def _reference(self):
        """Leapfrog scheme; one cell per step, where it has almost no error of its own."""
        x, _ = self._grid()
        cell = x[1] - x[0]
        steps = max(int(np.ceil(self._end / cell - 1e-9)), 40)
        dt = self._end / steps
        ratio = (dt / cell) ** 2
        t = np.arange(steps + 1) * dt
        left, right = self._numpy_end(self._left, t), self._numpy_end(self._right, t)
        place = torch.tensor(x * self.length, dtype=DTYPE)
        velocity = self._velocity(place).numpy() / self._pace

        def bend(u):
            return ratio * (u[2:] - 2 * u[1:-1] + u[:-2])

        before = self._initial(place).numpy().copy()
        now = before + dt * velocity
        now[1:-1] += bend(before) / 2
        now[0], now[-1] = left[1], right[1]
        every = max(steps // 40, 1)
        rows, moments = [], []
        for step in range(1, steps + 1):
            if step % every == 0:
                rows.append(now)
                moments.append(t[step])
            if step < steps:
                after = np.empty_like(now)
                after[1:-1] = 2 * now[1:-1] - before[1:-1] + bend(now)
                after[0], after[-1] = left[step + 1], right[step + 1]
                before, now = now, after
        return x[None, :] * self.length, np.array(moments)[:, None] / self._pace, np.array(rows)

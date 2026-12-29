"""SeekingShape: an unknown number found from temperatures that were measured over time.

A number is tried, a network finds the temperature for it, and what the sensors say against that
gives a better number. It is the number for which the network agrees with the sensors best.
"""

import math
from dataclasses import replace
from functools import partial

import numpy as np

from . import mesh
from .geometry import Geometry
from .heating import _CHECKED, HeatingShape
from .inputs import number
from .messages import EasyPinnError, fail, text
from .shape import Flux, PoissonShape, _tensor, read_conditions, read_sensors


class Search:
    """The search itself, for whatever knows how to find what the sensors feel."""

    _tries = 7  # powers of ten around the first guess of the conductivity
    _rounds = 2  # so many networks one after another
    _refines = True  # whether the first steps can be done less exactly

    def _finish(self, problem, value, classical, margin):
        """Tell the problem that was solved last what was found."""
        real = math.exp if self.unknown == "conductivity" else float
        problem.unknown, problem.found, problem.classical = self.unknown, real(value), real(classical)
        problem.margin = margin if margin is None or self.unknown != "conductivity" else margin * problem.found
        problem._networks = self._networks

    unknown_words = PoissonShape.unknown_words

    def _better(self, missing, slope):
        return float(slope @ missing / (slope @ slope))

    @staticmethod
    def _miss(ways, value, measured):
        """How far from the sensors a value is; endlessly far if there is no answer for it, as when a thin fluid never comes to rest."""
        try:
            return ((ways(value) - measured) ** 2).sum()
        except EasyPinnError:
            return math.inf

    def _classical_search(self):
        """The unknown by least squares over a classical solver, how exactly the sensors fix it, and what they feel of it."""
        measured = self._measured[2]
        ways = partial(self._classical, levels=1) if self._refines else self._classical
        value = self._guess
        if self.unknown == "conductivity":
            tried = value + math.log(10) * np.linspace(-3, 3, self._tries)
            value = float(min(tried, key=lambda one: self._miss(ways, one, measured)))
        longest = math.log(3) if self.unknown == "conductivity" else math.inf
        step = 1e-2 * self._unit
        slope = None
        for turn in range(12):
            now = ways(value)
            if slope is None or self.unknown == "conductivity":  # a flux is felt the same, whatever its size
                slope = (ways(value + step) - now) / step
            if np.abs(slope).max() * self._unit < 1e-4 * self._felt_scale:
                fail("not_visible", name=self.unknown_words())
            change = float(np.clip(self._better(measured - now, slope), -longest, longest))
            value += change
            if abs(change) < 1e-4 * self._unit:
                if ways == self._classical:
                    break
                ways, slope = self._classical, None  # and now more exactly
        rest = measured - now - slope * change
        margin = 2 * float(np.sqrt(rest @ rest / (len(measured) - 1) / (slope @ slope))) if len(measured) > 2 else None
        return value, margin, slope


class SeekingShape(Search, HeatingShape):
    """What a PoissonShape becomes when it is given `time` and `sensors`."""

    def _seek(self, geometry, boundary, conductivity, sensors, **given):
        """Prepare. given: everything else that a PoissonShape is made of."""
        shape = geometry if isinstance(geometry, Geometry) else Geometry(geometry)
        boundary = read_conditions(boundary) if isinstance(boundary, str) or hasattr(boundary, "open") else dict(boundary or {})
        asked = [name for name, value in boundary.items() if isinstance(value, Flux) and is_unknown(value.value)]
        by_conductivity = is_unknown(conductivity)
        if len(asked) + by_conductivity > 1:
            fail("one_unknown")
        if not asked and not by_conductivity:
            fail("nothing_unknown")
        unknown = "conductivity" if by_conductivity else asked[0]
        time = number("time", given["time"], positive=True)
        places, measured, moments = read_sensors(sensors, shape, time)
        store = number("density", given["density"], positive=True) * number("heat_capacity", given["heat_capacity"], positive=True)
        width = shape.dimensions * mesh.measures(shape.nodes, shape.cells).sum() / mesh.face_sizes(shape.nodes, shape.faces).sum()

        def make(value):
            """The same problem with a number in place of the unknown."""
            if by_conductivity:
                return PoissonShape(shape, boundary, conductivity=math.exp(value), **given)
            return PoissonShape(shape, boundary | {unknown: Flux(value)}, conductivity=conductivity, **given)

        # The conductivity is looked for by its logarithm: it cannot become negative.
        self._guess = math.log(store * width**2 / time) if by_conductivity else 0.0
        # A flux that would make the whole shape as much hotter as the sensors differ.
        self._unit = 1.0 if by_conductivity else store * width / time * (float(np.ptp(measured)) or 1.0)
        draft = make(self._guess)
        self.__dict__ = draft.__dict__ | self.__dict__
        self._felt_scale = self._scale
        self._make, self._measured, self.unknown = make, (places, moments, measured), unknown
        if not by_conductivity:
            self._words[unknown] = text("show_unknown_flux")
        self._per_round = len(self._networks)
        self._networks = tuple(f"temperature@{k + 1}" for k in range(self._rounds * self._per_round))

    def solve(self, quality="normal", seed=0, quiet=False, **network_settings):
        """Find the number, and the temperature that belongs to it. The settings are those of a shape without sensors.

        A network is trained twice: once to correct the first guess, which is that of the
        classical method, and once with the corrected number.
        """
        settings, extra = self._read_settings(quality, network_settings)
        if not quiet:
            print(self._announce(settings), flush=True)
        places, moments, measured = self._measured
        classical, margin, slope = self._classical_search()
        value, names, histories = classical, iter(self._networks), {}
        for turn in range(self._rounds):
            problem, tried = self._make(value), value
            use = settings if turn == self._rounds - 1 else replace(settings, newton_steps=max(settings.newton_steps // 2, 1))
            _, function, trained = problem._train(use, extra, seed)
            histories |= {next(names): history for history in trained.values()}
            value = value + self._better(measured - function(*_tensor(places.T), _tensor(moments)).detach().numpy(), slope)
        *spots, reference = problem._reference()
        self._finish(problem, value, classical, margin)
        # The picture belongs to the number that was tried last.
        off = abs(value - classical) if self.unknown == "conductivity" else abs(value - classical) / max(abs(classical), 1e-3 * self._unit)
        late = abs(value - tried) if self.unknown == "conductivity" else abs(value - tried) / max(abs(classical), 1e-3 * self._unit)
        draft = self._result_type(problem, function, 0.0)
        result = self._result_type(problem, function, max(problem._miss(draft._evaluate(*spots), reference), off, late))
        result.history = histories
        if not quiet:
            print(result.message())
            for note in problem._notes() + result.stops():
                print(note)
        return result

    def _classical(self, value, levels=2):
        """What the sensors would show for this number, by the classical method."""
        problem, (places, moments, _) = self._make(value), self._measured
        starts = np.array([start for start, _ in problem._stages])
        stage = np.searchsorted(starts, moments, side="left") - 1
        stage = np.maximum(stage, 0)
        lengths = np.array([end - start for start, end in problem._stages])
        shares = np.unique(np.concatenate([_CHECKED, np.round((moments - starts[stage]) / lengths[stage], 12)]))
        shares = shares[(shares > 0) & (shares <= 1)]
        nodes, cells, found = problem._march(shares, levels)
        at = stage * len(shares) + np.searchsorted(shares, np.round((moments - starts[stage]) / lengths[stage], 12))
        out = np.empty(len(moments))
        for place in np.unique(places, axis=0):
            own = np.flatnonzero((places == place).all(1))
            line = mesh.interpolate(nodes, cells, found.T, place[None])[0]
            out[own] = line[np.minimum(at[own], len(line) - 1)]
        early = moments <= 0
        if early.any():
            out[early] = problem._initial(*_tensor(places[early].T)).numpy()
        return out


def is_unknown(value):
    return isinstance(value, str) and value.strip() == "?"

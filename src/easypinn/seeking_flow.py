"""A FlowShape with sensors: an unknown number found from temperatures that were measured in a flow.

As in seeking.py a number is tried, the networks find the flow and the temperature for it, and what the sensors
say against that gives a better number.
"""

import math
from functools import lru_cache

import numpy as np
import torch

from . import mesh
from .geometry import Geometry
from .inputs import number
from .messages import fail, text
from .seeking import Search, is_unknown
from .shape import read_sensors


class SeekingFlow(Search):
    """Goes before the class that the FlowShape has without sensors, whichever that is."""

    _tries = 5

    def solve(self, quality="normal", seed=0, quiet=False, **network_settings):
        """Find the number, and the flow and temperature that belong to it. The settings are those of a flow without sensors.

        The networks are trained twice: once to correct the first guess, which is that of the classical method,
        and once with the corrected number. A flow that the temperature does not change is found only once.
        """
        settings, _ = self._read_settings(quality, {name: value for name, value in network_settings.items() if name != "heat"})
        if not quiet:
            print(self._announce(settings), flush=True)
        classical, margin, slope = self._classical_search()
        value, histories, known, names = classical, {}, None, iter(self._networks)
        for turn in range(self._rounds):
            problem, tried = self._make(value), value
            problem._known_flow = known
            result = problem.solve(quality, seed, quiet=True, **network_settings)
            histories |= {next(names): history for name, history in result.history.items() if known is None or not name.startswith("flow")}
            known = None if self._rises_itself else problem._found_flow or known
            value += self._better(self._measured[2] - self._felt(result), slope)
        self._finish(problem, value, classical, margin)
        size = 1.0 if self.unknown == "conductivity" else max(abs(classical), 1e-3 * self._unit)
        errors = result.errors | {"temperature": max(result.errors["temperature"], abs(value - classical) / size, abs(value - tried) / size)}
        found = type(result)(problem, result._function, result._heat, errors)
        found.history = histories
        if not quiet:
            print(found.message())
            for note in problem._notes() + found.stops():
                print(note)
        return found

    def _felt(self, result):
        """What the network says at the sensors."""
        places, moments, _ = self._measured
        if moments is None:
            return result._fields(*places.T)["temperature"]
        out = np.empty(len(moments))
        for moment in np.unique(moments):
            own = moments == moment
            out[own] = result.moment(float(moment))._fields(*places[own].T)["temperature"]
        return out

    def _classical(self, value, levels=2):
        problem, (places, moments, _) = self._make(value), self._measured
        if moments is not None:
            asked = np.unique(moments[moments > 0])
            *_, last = problem.reference(moments=asked, levels=levels)
            _, _, _, count, _, _, warmth = last
            table = self._look_up(problem, count, warmth.T)
            start = problem._heated._initial(*(torch.as_tensor(part) for part in places.T)).numpy()
            return np.where(moments > 0, table[np.arange(len(places)), np.minimum(np.searchsorted(asked, moments), len(asked) - 1)], start)
        if self._rises_itself:
            count = problem._reference()[3]
            return self._look_up(problem, count, problem._reference_temperature[:, None])[:, 0]
        if self._carrier is None:  # the flow is the same for each number
            self._carrier = problem._reference()
        velocity, _, _, corners, _ = self._carrier
        warm = problem._heat_problem((0,) * self.geometry.dimensions)
        warm._reference_velocity = velocity
        warm._refinements = 2 if corners > len(self._shape.nodes) else 1
        warm._reference()
        if self.geometry.dimensions == 3:
            nodes, values = warm._finest
            return self._look_up(problem, nodes, values[:, None])[:, 0]
        return mesh.interpolate(*warm._finest, places)

    def _look_up(self, problem, count, values):
        """Values at the sensors, from those at the corners and side middles of cells: a row for each sensor."""
        nodes, cells = problem._shape.nodes, problem._shape.cells
        while len(nodes) < count:
            nodes, cells, _ = mesh.refine(nodes, cells)
        middle = mesh.middles(cells, len(nodes))[1]
        size = mesh.measures(nodes, cells)
        good = size > 1e-6 * np.median(size)
        cells, middle, axes = cells[good], middle[good], nodes.shape[1]
        slopes = np.linalg.inv(np.concatenate([np.ones((*cells.shape, 1)), nodes[cells]], axis=2))
        pairs, out = _sides(axes), []
        for place in self._measured[0]:
            shares = np.einsum("k,tkj->tj", np.append(1.0, place), slopes)
            best = shares.min(1).argmax()
            s = shares[best]
            curved = np.concatenate([s * (2 * s - 1), [4 * s[i] * s[j] for i, j in pairs]])
            out.append(curved @ values[np.concatenate([cells[best], middle[best]])])
        return np.array(out)


def _sides(axes):
    """The sides of a cell in the order of mesh.middles()."""
    corners = np.arange(axes + 1)
    pairs, middle = mesh.middles(corners[None], axes + 1)
    return [tuple(pairs[k - axes - 1]) for k in middle[0].tolist()]


def seek(problem, geometry, boundary, conductivity, sensors, **given):
    """Turn a FlowShape that has sensors into one that looks for the unknown number. given: everything else it is made of."""
    from .flow import FlowShape

    shape = geometry if isinstance(geometry, Geometry) else Geometry(geometry)
    asked = [name for name, value in boundary.items() if isinstance(value, dict) and is_unknown(value.get("flux"))]
    by_conductivity = is_unknown(conductivity)
    if len(asked) + by_conductivity > 1:
        fail("one_unknown")
    if not asked and not by_conductivity:
        fail("nothing_unknown")
    if sensors is None:
        fail("need_sensors")
    unknown, time = "conductivity" if by_conductivity else asked[0], given.get("time")
    measured = read_sensors(sensors, shape, None if time is None else number("time", time, positive=True))
    places, values = measured[:2]
    moments = None if time is None else measured[2]

    def make(value):
        """The same problem with a number in place of the unknown."""
        if by_conductivity:
            return FlowShape(shape, boundary, conductivity=math.exp(value), **given)
        changed = boundary | {unknown: boundary[unknown] | {"flux": value}}
        return FlowShape(shape, changed, conductivity=conductivity, **given)

    store = number("density", given["density"], positive=True) * number("heat_capacity", given["heat_capacity"], positive=True)
    start = make(0.0)
    carries = store * start._speed * start._width
    guess = math.log(carries / 10) if by_conductivity else 0.0
    draft = make(guess) if by_conductivity else start
    problem.__class__ = _joined(type(draft))
    problem.__dict__ = draft.__dict__ | {
        "_make": make, "_measured": (places, moments, values), "unknown": unknown, "_guess": guess, "_carrier": None, "_refines": moments is not None,
        "_rises_itself": given.get("expansion") is not None,
        "_unit": 1.0 if by_conductivity else store * start._speed * (float(np.ptp(values)) or 1.0) / 10,
        "_felt_scale": float(np.ptp(values)) or 1.0,
    }
    problem._networks = _named(draft._networks, problem._rounds, given.get("expansion") is not None)
    if not by_conductivity:
        problem._words[unknown] = problem._words[unknown].replace(text("show_flux", value=0.0), text("show_unknown_flux"))


def _named(networks, rounds, rises_itself):
    """Names for all networks that are trained: those of one round are numbered on in the next, a known flow is left out."""
    if "@" not in networks[0]:
        networks = [name if name == "flow" and not rises_itself else f"{name}@1" for name in networks]
    stages = max(int(name.partition("@")[2] or 0) for name in networks)
    later = [name for name in networks if rises_itself or not name.startswith("flow")]
    more = [f"{name.partition('@')[0]}@{int(name.partition('@')[2]) + turn * stages}" for turn in range(1, rounds) for name in later]
    return *networks, *more


@lru_cache
def _joined(kind):
    return type("Seeking" + kind.__name__, (SeekingFlow, kind), {})

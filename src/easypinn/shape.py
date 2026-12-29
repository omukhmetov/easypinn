"""PoissonShape: steady state on any flat or solid shape read from CSV files."""

import copy
import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import mesh
from .balance import Balance, Cells, Part
from .begin import begin_flat, begin_solid
from .geometry import Geometry
from .inputs import DTYPE, field, number, require_finite, switches
from .messages import fail, text
from .placing import SETTINGS, Placing
from .problem import Problem
from .result import ShapeResult
from .tables import Table
from .training import HEAT_QUALITY, SOLID_HEAT_QUALITY, sample

COLUMNS = {
    "group": "group", "type": "type", "value": "value",
    "группа": "group", "тип": "type", "значение": "value",
}
_TYPES = {
    "temperature": "value", "value": "value", "температура": "value", "значение": "value",
    "flux": "flux", "поток": "flux",
    "insulated": "insulated", "изоляция": "insulated",
    # Where a flow leaves, the temperature stops changing along it.
    "outlet": "insulated", "выход": "insulated", "inlet": "value", "вход": "value",
}

_SENSOR_COLUMNS = {
    "t": "t", "time": "t", "время": "t",
    "x": "x", "y": "y", "z": "z", "temperature": "temperature", "value": "temperature",
    "х": "x", "у": "y", "температура": "temperature", "значение": "temperature",  # Cyrillic
}


_MANY = np.array([[a, b, 5 - a - b] for a in range(6) for b in range(6 - a)]) / 5 * 0.9 + 0.1 / 3  # 21 places on a triangle
_BALANCE = 10.0  # how much the balance of heat counts
SENSOR_WEIGHT = 30.0  # how much more a miss at a sensor counts than one in the equation
CARRIED_OUTLINE = 3.0  # how much more a miss on the outline counts, for heat in a flow
SENSOR_OUTLINE = 100.0  # and a miss on the outline, when a number is looked for


class Flux:
    """Heat entering through a group of points: Flux(5). Flux(0) is an insulated wall.

    In formulas it is conductivity times the slope of u along the outward normal.
    A number or a string with x, y (and z for solids). Flux("?") is to be found
    from the sensors.
    """

    def __init__(self, value):
        self.value = value


def read_conditions(file):
    """Read a CSV file with columns group, type, value: one line per group."""
    table = Table(file, COLUMNS, ("group", "type", "value"))
    conditions = {}
    for line, record in table.rows:
        group, kind, cell = (record.get(name, "") for name in ("group", "type", "value"))
        where = {"name": table.name, "line": line}
        if kind.lower() not in _TYPES:
            fail("bad_type", cell=kind, **where)
        if group in conditions:
            fail("group_twice", group=group, **where)
        kind = _TYPES[kind.lower()]
        if kind == "insulated":
            conditions[group] = Flux(0)
            continue
        if not cell:
            fail("no_value", group=group, **where)
        cell = table.decimal(cell)
        try:
            value = float(cell)
        except ValueError:
            value = cell  # a formula such as 20+5*x
        if value == "?" and kind != "flux":
            fail("only_flux_unknown", group=group, **where)
        conditions[group] = Flux(value) if kind == "flux" else value
    return conditions


def last_moment(file):
    """When the last of the temperatures was measured, if the file tells the moments."""
    table = Table(file, _SENSOR_COLUMNS, ("temperature",))
    return max((table.number(line, record, "t") for line, record in table.rows), default=None) if any(record.get("t") for _, record in table.rows) else None


def read_sensors(file, shape, time=None):
    """Places and temperatures from a CSV file, and the moments too if the time until which to compute is given."""
    table = Table(file, _SENSOR_COLUMNS, (*shape.axes, *(["t"] if time else []), "temperature"))
    places = [[table.number(line, record, axis) for axis in shape.axes] for line, record in table.rows]
    values = [table.number(line, record, "temperature") for line, record in table.rows]
    if not places:
        fail("no_sensors", name=table.name)
    for (line, _), place in zip(table.rows, places):
        if not shape.contains(*place):
            fail("sensor_outside", name=table.name, line=line, place=shape.place(place))
    if not time:
        if any(record.get("t") for _, record in table.rows):
            fail("sensors_need_time", name=table.name)
        return np.array(places), np.array(values)
    moments = [table.number(line, record, "t") for line, record in table.rows]
    for (line, _), moment in zip(table.rows, moments):
        if not 0 <= moment <= time:
            fail("sensor_moment", name=table.name, line=line, moment=f"{moment:.4g}", end=f"{time:.4g}")
    return np.array(places), np.array(values), np.array(moments)


class PointsInside:
    """For problems on a shape from a file: the user may choose how training points are placed."""

    _more_settings = SETTINGS
    _follow = 0.0  # which share of them goes where the file has many points, usually

    def _read_settings(self, quality, network_settings):
        chosen = {name: network_settings.pop(name) for name in SETTINGS if name in network_settings}
        settings, extra = super()._read_settings(quality, network_settings)
        return settings, extra | {"placing": Placing(self.geometry, self._follow, **chosen)}

    def show_points(self, save=None, quality="normal", seed=0, units=False, **network_settings):
        """Draw the training points that solve() would use with the same settings, and return the picture."""
        from .drawing import draw_training_points

        settings, extra = self._read_settings(quality, dict(network_settings))
        places = extra["placing"].spread(*sample(settings.points, self.geometry.dimensions, seed))
        return draw_training_points(self.geometry, places, save, units)


class PoissonShape(PointsInside, Problem):
    """Steady state on a shape from CSV files: -conductivity * (u_xx + u_yy + u_zz) = source.

    geometry: name of the file with points, or a Geometry.
    boundary: name of the file with conditions, or a dictionary such as
        {"hole": 100, "outer": "20 + x", "top": Flux(0)}.
        Groups that have numbers in the value column of the points may be left out.
    source: a number or a string with x, y (and z). A positive source heats the shape.
    conductivity: thermal conductivity of the material, a number.
    velocity: for heat carried by a flow, one number or string for each axis, such
        as ("1.5*(1-y^2)", 0). It is given, not computed. Then the equation gets
        the term density * heat_capacity * velocity . grad(u).
    density, heat_capacity: of the fluid, numbers.
    sensors: name of a CSV file with measured temperatures (x, y[, z], temperature), and with
        `time` also the moments t of the measurements.
        With it one number may be unknown: write "?" for the conductivity or for the
        flux of one group, and solve() finds it. See found, margin on the result.
    time: with it the temperature is found from the start until then, not the steady
        state: how the shape heats up or cools down. In seconds, if the rest is in SI units.
        density and heat_capacity of the material then matter. Values on the outline and
        the source may change: "20; 600: 100" or a formula with t. See HeatingResult for what can be asked for.
    initial: the temperature at the start, a number or a string with x, y (and z).
    """

    _hints = ("hint_smoother",)
    _result_type = ShapeResult
    _refinements = 2  # how often the cells of the classical solver are cut
    # How much more a miss on the outline counts than a miss inside, and a further factor for the misses inside.
    _extra_settings = {"outline_weight": 10.0, "equation_weight": 1.0}
    _follow = 0.5
    _close = np.empty(0, int)  # nodes that need a closer look
    found = None  # the number found from the sensors

    def __init__(self, geometry, boundary=None, source=0, conductivity=1, velocity=None,
                 density=1, heat_capacity=1, sensors=None, time=None, initial=None):
        self.time = None if time is None else number("time", time, positive=True)
        if time is None and initial is not None:
            fail("initial_needs_time")
        if time is not None:
            if initial is None:
                fail("need_initial")
            if sensors is not None:
                from .seeking import SeekingShape

                self.__class__ = SeekingShape
                return self._seek(geometry, boundary, conductivity, sensors, source=source, velocity=velocity,
                                  density=density, heat_capacity=heat_capacity, time=time, initial=initial)
        self.geometry = shape = geometry if isinstance(geometry, Geometry) else Geometry(geometry)
        # Each axis is stretched to its own extent; long shapes get livelier inputs.
        self._extent = np.ptp(shape.nodes, axis=0)
        self._waviness = tuple(np.minimum(self._extent / self._extent.min(), 64.0) ** 0.5)
        self.unknown = "conductivity" if isinstance(conductivity, str) and conductivity.strip() == "?" else None
        self.conductivity = 1.0 if self.unknown else number("conductivity", conductivity, positive=True)
        self.density = number("density", density, positive=True)
        self.heat_capacity = number("heat_capacity", heat_capacity, positive=True)
        self._given = shape.axes if time is None else (*shape.axes, "t")  # what values on the outline and sources depend on
        self._source_over = field("source", source, self._given)
        self._source = lambda *places: self._source_over(*self._then(places, 0))
        self._switches = switches("source", source)
        self._velocity = None
        if velocity is not None:
            if isinstance(velocity, str) or not hasattr(velocity, "__len__") or len(velocity) != shape.dimensions:
                fail("velocity", count=shape.dimensions, axes=", ".join(shape.axes))
            self._velocity = [
                field(f"velocity {axis}", part, shape.axes) for axis, part in zip(shape.axes, velocity)
            ]
            self._hints = ("hint_flow", "hint_smoother")
            for axis, part in zip(shape.axes, self._velocity):
                require_finite(f"velocity {axis}", part(*_tensor(shape.nodes.T)))
        if isinstance(boundary, (str, Path)):
            boundary = read_conditions(boundary)
        self._sensors = None if sensors is None else read_sensors(sensors, shape)
        self._collect(dict(boundary or {}))
        if self.unknown and self._sensors is None:
            fail("need_sensors")
        if self._sensors is not None and not self.unknown:
            fail("nothing_unknown")

        self._origin = shape.nodes.min(0)
        heating = require_finite("source", self._source(*_tensor(shape.nodes.T))) / self.conductivity
        fixed = np.array(list(self._fixed.values()) or [0.0])
        # Rough size of the answer: values on the outline, source and flux.
        volume = mesh.measures(shape.nodes, shape.cells).sum()
        thickness = shape.dimensions * volume / mesh.face_sizes(shape.nodes, shape.faces).sum()
        rise = float(heating.abs().max()) * thickness**2 / 2 + self._rise_from_flux(volume / shape.size)
        if self.unknown:
            fixed = np.append(fixed, self._sensors[1])  # they tell the size of the answer better
            rise = self._first_guess(rise, float(np.ptp(fixed)))
        self._middle = float((fixed.max() + fixed.min()) / 2)
        self._scale = max(float(np.ptp(fixed)), rise) or 1.0
        self._find_jumps()
        self._quality = HEAT_QUALITY if shape.dimensions == 2 else SOLID_HEAT_QUALITY
        if self._velocity:
            # Heat that is carried away forgives less where the balance is missed.
            self._extra_settings = self._extra_settings | {"outline_weight": CARRIED_OUTLINE}
        else:
            self._rise = 0  # nothing to switch on
        if self.unknown:
            # Here the network looks at single points, with the optimizers that also find the number.
            self._unknowns, self._quality, self._follow = 1, None, 0.0
            self._extra_settings = self._extra_settings | {"outline_weight": SENSOR_OUTLINE, "sensor_weight": SENSOR_WEIGHT}
        if time is not None:
            from .heating import HeatingShape

            self.__class__ = HeatingShape
            self._over_time(initial)

    def _first_guess(self, rise, spread):
        """Where the search starts: the conductivity that gives a temperature rise of the measured size."""
        spread = spread or 1.0
        if self.unknown == "conductivity":
            if self._velocity:
                speed = max(float(part(*_tensor(self.geometry.nodes.T)).abs().max()) for part in self._velocity)
                rise = max(rise, self.density * self.heat_capacity * speed * self.geometry.size * spread / 10)
            if not rise > 0:
                fail("not_visible_conductivity")
            self._set_conductivity(rise / spread)
        return spread

    def _set_conductivity(self, value):
        self._fluxes = [(faces, q * self.conductivity / value) for faces, q in self._fluxes]
        self.conductivity = value

    def _known(self, value):
        """The same problem with a number in place of the unknown."""
        problem = copy.copy(self)
        if self.unknown == "conductivity":
            problem._set_conductivity(value)
        else:
            problem._fluxes = [
                (faces, np.full(len(faces), value / self.conductivity) if index == self._unknown_flux else q)
                for index, (faces, q) in enumerate(self._fluxes)
            ]
        return problem

    def _settle(self, network):
        if not self.unknown:
            return self
        shift = float(network.unknown[0])
        if self.unknown == "conductivity":
            found = self.conductivity * math.exp(shift)
        else:
            found = shift * self.conductivity * self._scale / self.geometry.size
        problem = self._known(found)
        problem.found = found
        problem.classical, problem.margin = self._classical_search(found)
        problem._found_error = abs(found - problem.classical) / max(abs(problem.classical), 1e-300)
        return problem

    def _classical_search(self, start):
        """The unknown by least squares over a classical solver, and how exactly the sensors fix it.

        The margin is two standard deviations, from the scatter of the sensors
        around the best answer. None with fewer than three of them.
        """
        places, wanted = self._sensors
        by_inverse = self.unknown == "conductivity"  # temperatures are linear in 1/conductivity

        def at_sensors(z):
            problem = self._known(1 / z if by_inverse else z)
            problem._refinements = 1
            problem._reference()
            return mesh.interpolate(*problem._finest, places)

        z = 1 / start if by_inverse else start
        unit = 1 / self.conductivity if by_inverse else self.conductivity * self._scale / self.geometry.size
        for _ in range(8):
            now, step = at_sensors(z), 1e-3 * max(abs(z), unit)
            slope = (at_sensors(z + step) - now) / step
            if np.abs(slope).max() * max(abs(z), unit) < 1e-4 * self._scale:
                fail("not_visible", name=self.unknown_words())
            change = float(slope @ (wanted - now) / (slope @ slope))
            z = max(z + change, z / 5) if by_inverse else z + change
            if abs(change) < 1e-4 * max(abs(z), 1e-3 * unit):
                break
        rest = wanted - now - slope * change
        margin = None
        if len(wanted) > 2:
            margin = 2 * float(np.sqrt(rest @ rest / (len(wanted) - 1) / (slope @ slope)))
            if by_inverse:
                margin /= z**2
        return (1 / z if by_inverse else z), margin

    def unknown_words(self):
        """What is being looked for, in words."""
        if self.unknown == "conductivity":
            return text("unknown_conductivity")
        return text("unknown_flux", group=self.unknown)

    def check(self, save=None):
        """Print each group with its condition and draw the points, before any training."""
        from .drawing import draw_groups

        shape = self.geometry
        print(shape)
        for name, words in self._words.items():
            print(f"  {name}: {words}")
        return draw_groups(shape, {name: f"{name}: {words}" for name, words in self._words.items()}, save)

    def _rise_from_flux(self, section):
        """Roughly how much hotter the fluxes make the shape. section: its usual cross-section."""
        shape, rise = self.geometry, 0.0
        if not self._fixed:
            return rise
        cold = cKDTree(shape.nodes[list(self._fixed)])
        for faces, flux in self._fluxes:
            if np.any(flux):
                way = cold.query(shape.nodes[faces].mean(1))[0].max()
                narrow = max(mesh.face_sizes(shape.nodes, faces).sum() / section, 1.0)
                rise = max(rise, float(np.abs(flux).max()) * way * min(narrow, 100.0))
        return rise

    def _then(self, places, moment):
        """What a value on the outline or a source is asked with: the places, and the moment if it matters."""
        return places if self.time is None else (*places, torch.full_like(places[0], moment))

    def _collect(self, boundary):
        """Turn conditions on groups into fixed node values and fluxes through faces."""
        shape = self.geometry
        for name in boundary:
            if name not in shape.groups:
                fail("unknown_group", group=name, groups=", ".join(shape.groups))
        self._fixed, self._words, fluxes = {}, {}, {}
        self._value_groups, self._changing = [], ([], [])  # and how the values and the fluxes depend on time
        for name, members in shape.groups.items():
            condition = boundary.get(name)
            if condition is None:
                values = [shape.file_values[name][member] for member in members]
                if any(value is None for value in values):
                    fail("no_condition", group=name)
                self._words[name] = text("show_file")
                self._changing[0].append((members, _constant(values)))
            elif isinstance(condition, Flux):
                if isinstance(condition.value, str) and condition.value.strip() == "?":
                    if self.unknown:
                        fail("one_unknown")
                    self.unknown = name
                    fluxes[name] = field(name, 1, self._given)
                    self._words[name] = text("show_unknown_flux")
                    continue
                fluxes[name] = field(name, condition.value, self._given)
                self._switches += switches(name, condition.value)
                insulated = condition.value == 0
                self._words[name] = text("show_insulated" if insulated else "show_flux", value=condition.value)
                continue
            else:
                function = field(name, condition, self._given)
                self._switches += switches(name, condition)
                self._changing[0].append((members, function))
                values = require_finite(name, function(*self._then(_tensor(shape.points[members].T), 0))).tolist()
                self._words[name] = text("show_value", value=condition)
            self._value_groups.append(dict(zip(members, values)))
        for group in self._value_groups:
            for member, value in group.items():
                self._fixed.setdefault(member, value)
        if not self._fixed and self.time is None:
            fail("only_flux")
        # Corners to which two groups give different values: the answer has no value there.
        self._torn = [
            node for node, value in self._fixed.items()
            if any(abs(group[node] - value) > 1e-9 * max(abs(value), 1e-300) for group in self._value_groups if node in group)
        ]

        # A face lies in a group when all its corners do.
        faces = shape.faces
        inside = {name: np.isin(faces, shape.groups[name]).sum(1) for name in shape.groups}
        self._group_faces = []
        held = np.zeros(len(faces), bool)
        for group in self._value_groups:
            whole = np.isin(faces, list(group)).all(1)
            self._group_faces.append(faces[whole])
            held |= whole
        self._fluxes = []
        owned = held.copy()
        if fluxes:
            names = list(fluxes)
            best = self._owners(inside, names)
            best[held] = -1
            owned |= best >= 0
            for index, name in enumerate(names):
                chosen = faces[best == index]
                if name == self.unknown:
                    self._unknown_flux = len(self._fluxes)
                    if not len(chosen):
                        fail("not_visible", name=self.unknown_words())
                if len(chosen):
                    values = require_finite(name, fluxes[name](*self._then(_tensor(shape.nodes[chosen].mean(1).T), 0)))
                    self._changing[1].append((chosen, fluxes[name]))
                    self._fluxes.append((chosen, values.numpy() / self.conductivity))
        # Between two groups with given temperatures the temperature changes evenly.
        between = faces[~owned & np.isin(faces, list(self._fixed)).all(1)]
        if len(between):
            self._value_groups.append({node: self._fixed[node] for node in np.unique(between).tolist()})
            self._group_faces.append(between)
        self._between_groups = between

    def _owners(self, inside, names):
        """For each face the number of its flux group in names, or -1.

        inside: how many corners of each face every group has. Points on a sharp
        edge often belong to one group only, so counting corners is not enough: a
        face with corners in several groups goes to the one whose own faces nearby
        look the same way.
        """
        shape, faces = self.geometry, self.geometry.faces
        everyone = names + [name for name in shape.groups if name not in names]
        table = np.stack([inside[name] for name in everyone])
        whole = table == faces.shape[1]
        sure = np.where(whole.sum(0) == 1, whole.argmax(0), -1)
        owner = sure.copy()
        centers = shape.nodes[faces].mean(1)
        for face in np.flatnonzero((sure < 0) & (table[: len(names)].max(0) > 0)):
            looks = []
            for index in np.flatnonzero(table[:, face]):
                own = np.flatnonzero(sure == index)
                like = -2.0
                if len(own):
                    away = np.linalg.norm(centers[own] - centers[face], axis=1)
                    like = float((shape.normals[own[np.argsort(away)[:6]]] @ shape.normals[face]).max())
                looks.append((round(like, 2), table[index, face], -index))
            owner[face] = -max(looks)[2]
        return np.where(owner < len(names), owner, -1)

    def _find_jumps(self):
        """Places on a flat outline where neighbors are held at different temperatures.

        The answer changes there almost at once, which a smooth network cannot
        follow. Functions that satisfy the heat equation and make the same change
        are put into the answer directly: a ramp where the change takes one edge
        between two groups, an angle where two groups share a point.
        """
        self._jumps, self._ramps, self._jump_pairs, self._ramp_pairs = [], [], [], []
        shape = self.geometry
        if shape.dimensions == 3:
            return
        beside = {}
        for index, (i, j) in enumerate(shape.faces.tolist()):
            beside.setdefault(i, []).append((index, j))
            beside.setdefault(j, []).append((index, i))
        for i, j in self._gaps().tolist():
            self._add_ramp(i, j, beside)
        for node in self._fixed:
            values = [group[node] for group in self._value_groups if node in group]
            if len(values) > 1 and np.ptp(values) > 0 and len(beside.get(node, [])) == 2:
                (one, i), (two, j) = beside[node]
                if i in self._fixed and j in self._fixed:
                    self._add_angle(shape.nodes[node], shape.normals[one] + shape.normals[two], i, j)

    def _gaps(self):
        """Faces between two groups across which the temperature changes much."""
        values = np.array([[self._fixed[node] for node in face] for face in self._between_groups.tolist()]).reshape(-1, self.geometry.dimensions)
        return self._between_groups[np.ptp(values, axis=1) > 0.02 * self._scale]

    def _add_ramp(self, i, j, beside):
        shape = self.geometry
        start, end = shape.nodes[i], shape.nodes[j]
        along = (end - start) / np.linalg.norm(end - start)
        own = next(index for index, other in beside[i] if other == j)
        outward = shape.normals[own]
        ramps = [(start, end)]
        for node, other, from_start in ((i, j, True), (j, i, False)):
            next_wall = [index for index, far in beside[node] if far != other]
            corner = len(next_wall) == 1 and abs(shape.normals[next_wall[0]] @ outward) < 0.2
            inwards = corner and shape.normals[next_wall[0]] @ along * (-1 if from_start else 1) > 0
            if inwards and len(ramps) == 1:
                # At a right corner the wall around it keeps its temperature only if
                # the ramp is mirrored in that wall.
                ramps.append((2 * start - end, start) if from_start else (end, 2 * end - start))
        for first, last in ramps:
            for foot in (first, last):
                ray = foot + np.linspace(0.05 * shape.spacing / shape.size, 2, 200)[:, None] * shape.size * outward
                if shape.contains(*ray.T).any():
                    return  # the shape wraps around: the ramp would not be smooth in it
        jump = self._fixed[j] - self._fixed[i]
        self._ramps += [(first, along, outward, float(np.linalg.norm(last - first)), jump) for first, last in ramps]
        self._ramp_pairs += [(i, j)] * len(ramps)

    def _add_angle(self, middle, outward, i, j):
        shape = self.geometry
        jump = self._fixed[j] - self._fixed[i]
        length = np.linalg.norm(outward)
        if abs(jump) < 0.02 * self._scale or length < 0.1:
            return
        outward = outward / length
        center = middle + 0.5 * shape.spacing * outward
        ray = center + np.linspace(0.1, 2, 200)[:, None] * shape.size * outward
        if shape.contains(*ray.T).any():
            return  # the shape wraps around: the angle would not be smooth in it

        def angle(place):
            x, y = place - middle
            return math.atan2(-outward[0] * y + outward[1] * x, -outward[0] * x - outward[1] * y)

        start, end = angle(shape.nodes[i]), angle(shape.nodes[j])
        if abs(end - start) > 0.3:
            self._jumps.append((center, outward, jump / (end - start)))
            self._jump_pairs.append((i, j))

    def _sharp(self, *places, grown=None):
        """The part of the answer that carries the jumps, and its slopes along the axes.

        grown: for each jump and each ramp how large it is, compared with usual.
        """
        grown = iter(grown or [1.0] * (len(self._jumps) + len(self._ramps)))
        total, slope_x, slope_y = (torch.zeros_like(places[0]) for _ in range(3))
        for (cx, cy), (ox, oy), rate in self._jumps:
            rate = rate * next(grown)
            x, y = places[0] - cx, places[1] - cy
            total = total + rate * torch.atan2(-ox * y + oy * x, -ox * x - oy * y)
            square = x**2 + y**2
            slope_x, slope_y = slope_x - rate * y / square, slope_y + rate * x / square
        for (cx, cy), (ax, ay), (ox, oy), length, jump in self._ramps:
            # The mean of the angles seen from all places of the edge.
            x, y = places[0] - cx, places[1] - cy
            deep, first = -ox * x - oy * y, ax * x + ay * y
            last = first - length
            angle, other = torch.atan2(first, deep), torch.atan2(last, deep)
            least = (1e-4 * length) ** 2
            far, near = (torch.log(deep**2 + part**2 + least) / 2 for part in (first, last))
            rate = jump * next(grown) / (math.pi * length)
            total = total + rate * (deep * (near - far) - last * other + first * angle)
            inward, onward = rate * (near - far), rate * (angle - other)
            slope_x, slope_y = slope_x - ox * inward + ax * onward, slope_y - oy * inward + ay * onward
        return total, [slope_x, slope_y]

    def _drift(self, *places):
        """Velocity divided by the thermal diffusivity, along each axis."""
        factor = self.density * self.heat_capacity / self.conductivity
        return [part(*places) * factor for part in self._velocity]

    def _to_unit(self, *place):
        """Coordinates from 0 to 1 along each axis."""
        return [(part - start) / extent for part, start, extent in zip(place, self._origin, self._extent)]

    def _answer(self, network, *place):
        smooth = self._middle + self._scale * network(*self._to_unit(*place))
        return smooth + self._sharp(*place)[0] if self._jumps or self._ramps else smooth

    def _held_places(self, groups=None, spots=None):
        """Places with fixed values: inside the faces of each group and between groups, and lone points.

        groups: other values than usual, several for each node. spots: where on each face, as shares of its corners.
        """
        size = self.geometry.dimensions
        near, rest = (0.75, 0.25) if size == 2 else (2 / 3, 1 / 6)
        shares = np.full((size, size), rest) + (near - rest) * np.eye(size)
        close = np.unique(self._gaps()) if size == 3 and spots is None else []
        places, wanted = [], []
        for group, whole in zip(groups or self._value_groups, self._group_faces):
            # In a solid shape there are more places next to a jump of the temperature.
            by_jump = np.isin(whole, close).any(1) if len(whole) else np.zeros(0, bool)
            for faces, shares_now in ((whole[~by_jump], shares if spots is None else spots), (whole[by_jump], _MANY)):
                if not len(faces):
                    continue
                corner_values = np.array([[group[node] for node in face] for face in faces.tolist()], float)
                places.append((shares_now @ self.geometry.nodes[faces]).reshape(-1, size))
                wanted.append(np.einsum("fi...,pi->fp...", corner_values, shares_now).reshape(-1, *corner_values.shape[2:]))
            faces = whole
            lone = sorted(group.keys() - set(faces.ravel().tolist()))
            places.append(self.geometry.nodes[lone])
            wanted.append(np.array([group[i] for i in lone], float).reshape(-1, *np.shape(next(iter(group.values()), 0.0))))
        return np.concatenate(places), np.concatenate(wanted)

    def _begin(self, network):
        if self.unknown:
            return
        if self.geometry.dimensions == 2:
            begin_flat(network, self.geometry)
        else:
            begin_solid(network, self.geometry, self._close)

    def _between(self):
        """Places on the outline between two groups held at different temperatures.

        The answer changes quickly there, and the cells need places to see it.
        """
        shape, gaps = self.geometry, self._gaps()
        if not len(gaps):
            return []
        if shape.dimensions == 3:
            return shape.nodes[gaps].mean(1)
        ends = shape.nodes[gaps]
        return np.concatenate([ends[:, 0] * (1 - part) + ends[:, 1] * part for part in (0.25, 0.5, 0.75)])

    def _make_residual(self, *unit, outline_weight, equation_weight, placing, sensor_weight=0.0):
        """What Newton's steps look at: the balance of heat in cells, see balance.py."""
        if self.unknown:
            return self._point_residual(*unit, outline_weight=outline_weight, equation_weight=equation_weight,
                                        placing=placing, sensor_weight=sensor_weight)
        shape = self.geometry
        axes = shape.dimensions
        width = axes * mesh.measures(shape.nodes, shape.cells).sum() / mesh.face_sizes(shape.nodes, shape.faces).sum()
        between = self._between()
        cells = Cells(shape, placing.spread(*unit[:axes]), between)
        places = _tensor(cells.places.T)
        spots = torch.stack(self._to_unit(*places))
        at_once = cells.at_once
        drift = [part * width for part in self._drift(*places)] if self._velocity else [torch.zeros_like(places[0])] * axes
        appears = self._source(*places) * width**2 / (self.conductivity * self._scale)
        known = torch.zeros(axes, len(spots[0]), dtype=DTYPE)
        if self._jumps or self._ramps:
            known = torch.stack(self._sharp(*places)[1]) * width / self._scale
        ratio = (width / self._extent).tolist()

        def heat(network, share, piece):
            """What flows through each cell along each axis, and what is lost there."""
            cut = balance.cuts[piece]
            at = slice(at_once * cut[0], at_once * (cut[-1] + 1))
            slopes = network.with_slopes(*spots[:, at])[1][:, :, 0]
            slopes = [slopes[k] * ratio[k] + known[k, at] for k in range(axes)]
            lost = share * sum(speed[at] * slope for speed, slope in zip(drift, slopes)) - appears[at]
            return torch.stack([*slopes, lost]).unflatten(1, (-1, at_once)).mean(2)

        there, wanted = self._held_places()
        fixed = self._to_unit(*_tensor(there.T))
        if self._jumps or self._ramps:
            wanted = wanted - self._sharp(*_tensor(there.T))[0].cpu().numpy()
        wanted = (_tensor(wanted) - self._middle) / self._scale

        def given(network, share, piece):
            now = network.with_slopes(*fixed)[0][:, 0]
            return outline_weight * (now - wanted)[None] / math.sqrt(len(wanted))

        load = np.zeros(len(cells.nodes))
        for faces, flux in self._fluxes:
            enters = flux * width**2 / self._scale * mesh.face_sizes(shape.nodes, faces) / axes
            np.add.at(load, cells.numbers[faces], -enters[:, None])
        held = cells.numbers[np.fromiter(self._fixed, int)]
        held = np.append(held[held >= 0], cells.border + np.arange(len(between)))
        balance = Balance(heat, "equation", cells, held, width, _BALANCE * equation_weight, (tuple(range(axes + 1)),), True, load,
                          torch.stack(drift).unflatten(1, (-1, at_once)).mean(2).cpu().numpy())
        return [balance, Part(given, "outline", outline_weight)]

    def _point_residual(self, *unit, outline_weight, equation_weight, placing, sensor_weight):
        shape = self.geometry
        size, count = shape.size, shape.dimensions
        places = _tensor(placing.spread(*unit).T)
        inside = self._to_unit(*places)
        load = self._source(*places) * size**2 / (self.conductivity * self._scale)
        drift = weight_inside = None
        if self._velocity:
            drift = [part * size for part in self._drift(*places)]
            # A fast flow makes the equation large: bring it back to normal size.
            if self._jumps or self._ramps:
                sharp = self._sharp(*places)[1]
                load = load - sum(speed * slope for speed, slope in zip(drift, sharp)) * size / self._scale
            weight_inside = 1 / max(float(sum(part**2 for part in drift).mean().sqrt()) / 10, 1.0)

        places, wanted = self._held_places()
        fixed = self._to_unit(*_tensor(places.T))
        if self._jumps or self._ramps:
            wanted = wanted - self._sharp(*_tensor(places.T))[0].cpu().numpy()
        wanted = (_tensor(wanted) - self._middle) / self._scale

        through = None
        if self._fluxes:
            faces = np.concatenate([faces for faces, _ in self._fluxes])
            numbers = {tuple(face): i for i, face in enumerate(shape.faces.tolist())}
            normal = _tensor(shape.normals[[numbers[tuple(face)] for face in faces.tolist()]].T)
            middle = self._to_unit(*_tensor(shape.nodes[faces].mean(1).T))
            # Weights: a large face counts more than a sliver.
            area = mesh.face_sizes(shape.nodes, faces)
            weight = _tensor(np.sqrt(area / area.mean()))
            flux = _tensor(np.concatenate([q for _, q in self._fluxes])) * size / self._scale
            looked_for = _tensor(np.concatenate([
                np.full(len(q), float(bool(self.unknown) and index == getattr(self, "_unknown_flux", None)))
                for index, (_, q) in enumerate(self._fluxes)
            ]))
            already = torch.zeros_like(flux)
            if self._jumps or self._ramps:
                sharp = self._sharp(*_tensor(shape.nodes[faces].mean(1).T))[1]
                already = sum(slope * part for slope, part in zip(sharp, normal)) * size / self._scale
            through = middle, normal, flux, weight, already, looked_for

        measured = None
        if self.unknown:
            spots, wanted_there = _tensor(self._sensors[0].T), _tensor(self._sensors[1])
            if self._jumps or self._ramps:
                wanted_there = wanted_there - self._sharp(*spots)[0]
            measured = self._to_unit(*spots), (wanted_there - self._middle) / self._scale

        ratio = (size / self._extent).tolist()

        def slopes_of(network, places):
            """First and second derivatives in units of the shape's size."""
            found = network.with_derivatives(*places)[1:]
            firsts = [part * r for part, r in zip(found[:count], ratio)]
            return firsts, [part * r**2 for part, r in zip(found[count:], ratio)]

        def residual(network):
            firsts, seconds = slopes_of(network, inside)
            heat = load
            if drift:
                heat = load - sum(speed * slope for speed, slope in zip(drift, firsts))
            # Heat brought in and carried counts less the better the material conducts.
            share = torch.exp(-network.unknown[0]) if self.unknown == "conductivity" else 1.0
            balance = sum(seconds) + share * heat
            if drift:
                balance = weight_inside * balance
            parts = [("equation", equation_weight, balance), ("outline", outline_weight, network(*fixed) - wanted)]
            if through:
                middle, normal, flux, weight, already, looked_for = through
                firsts, _ = slopes_of(network, middle)
                entering = sum(slope * part for slope, part in zip(firsts, normal))
                wanted_flux = share * flux
                if self.unknown and self.unknown != "conductivity":
                    wanted_flux = flux * (1 - looked_for) + network.unknown[0] * looked_for
                parts.append(("flux", outline_weight, weight * (entering + already - wanted_flux)))
            if measured:
                parts.append(("sensors", sensor_weight, network(*measured[0]) - measured[1]))
            return parts

        return residual

    def _reference_drift(self, nodes):
        """What carries the heat in the classical solver: a function of places or a row for each node."""
        if not self._velocity:
            return None
        return lambda places: torch.stack(self._drift(*_tensor(places.T)), dim=1).numpy()

    def _reference(self):
        """Linear finite elements on the cells between the points, refined.

        The change made by the last refinement tells how far to trust this
        check: the error of the finer answer is about a third of it.
        """

        def source(places):
            return self._source(*_tensor(places.T)).numpy() / self.conductivity

        fine = None
        for nodes, cells, fixed, fluxes in self._levels():
            coarse, fine = fine, mesh.finite_elements(nodes, cells, source, fixed, fluxes, self._reference_drift(nodes))
        used = np.setdiff1d(np.unique(cells), self._torn)
        spread = np.std(fine[used]) or np.abs(fine).max() or 1.0
        self._reference_doubt = self._mean_change(coarse, fine) / spread / 3
        self._finest = nodes, cells, fine
        return *nodes[used].T, fine[used]

    def _mean_change(self, coarse, fine):
        """How much the last refinement has changed the answer at the nodes known before."""
        change = fine[..., : coarse.shape[-1]] - coarse
        change[..., self._torn] = 0
        return np.sqrt((change**2).mean(-1))

    def _levels(self, given=None):
        """The nodes, cells, given temperatures and fluxes on the cells between the points, then refined.

        given: other temperatures and fluxes, also several for each node or face.
        """
        nodes, cells = self.geometry.nodes, self.geometry.cells
        fixed, groups, fluxes = given or (self._fixed, self._value_groups, self._fluxes)
        fixed, groups, held = dict(fixed), [dict(group) for group in groups], self._group_faces
        yield nodes, cells, fixed, fluxes
        limit = 60000 if self.geometry.dimensions == 2 else 150000
        for level in range(self._refinements):
            if level and len(cells) * 2**self.geometry.dimensions > limit:
                break
            count = len(nodes)
            nodes, cells, pairs = mesh.refine(nodes, cells)
            numbers = {pair: count + i for i, pair in enumerate(map(tuple, pairs.tolist()))}
            finer = []
            for group, faces in zip(groups, held):
                for face in faces.tolist():
                    for k, i in enumerate(face):
                        for j in face[k + 1 :]:
                            # Where two groups with different values meet, each keeps its own up to the corner.
                            middle = numbers[min(i, j), max(i, j)]
                            group[middle] = (group[i] + group[j]) / 2
                            fixed.setdefault(middle, group[middle])
                finer.append(mesh.refine_faces(faces, numbers) if len(faces) else faces)
            held = finer
            parts = 2 ** (self.geometry.dimensions - 1)
            fluxes = [(mesh.refine_faces(faces, numbers), np.repeat(q, parts, axis=0)) for faces, q in fluxes]
            yield nodes, cells, fixed, fluxes


def _constant(values):
    values = _tensor(values)
    return lambda *places: values


def _tensor(array):
    return torch.tensor(np.asarray(array), dtype=DTYPE)

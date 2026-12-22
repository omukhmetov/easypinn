"""PoissonShape: steady state on any flat or solid shape read from CSV files."""

import math
from pathlib import Path

import numpy as np
import torch

from . import mesh
from .geometry import Geometry
from .inputs import DTYPE, field, number, require_finite
from .messages import fail, text
from .problem import Problem
from .result import ShapeResult
from .tables import Table

_COLUMNS = {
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


class Flux:
    """Heat entering through a group of points: Flux(5). Flux(0) is an insulated wall.

    In formulas it is conductivity times the slope of u along the outward normal.
    A number or a string with x, y (and z for solids).
    """

    def __init__(self, value):
        self.value = value


def read_conditions(file):
    """Read a CSV file with columns group, type, value: one line per group."""
    table = Table(file, _COLUMNS, ("group", "type", "value"))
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
        conditions[group] = Flux(value) if kind == "flux" else value
    return conditions


class PoissonShape(Problem):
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
    """

    _hints = ("hint_smoother",)
    _result_type = ShapeResult
    # How much more a miss on the outline counts than a miss inside. Training
    # starts with a third of it: a large weight at once can leave it stuck.
    _extra_settings = {"outline_weight": 30.0}

    def __init__(self, geometry, boundary=None, source=0, conductivity=1, velocity=None,
                 density=1, heat_capacity=1):
        self.geometry = shape = geometry if isinstance(geometry, Geometry) else Geometry(geometry)
        # Each axis is stretched to its own extent; long shapes get livelier inputs.
        self._extent = np.ptp(shape.nodes, axis=0)
        self._waviness = tuple(np.minimum(self._extent / self._extent.min(), 64.0) ** 0.5)
        self.conductivity = number("conductivity", conductivity, positive=True)
        self.density = number("density", density, positive=True)
        self.heat_capacity = number("heat_capacity", heat_capacity, positive=True)
        self._source = field("source", source, shape.axes)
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
        self._collect(dict(boundary or {}))

        self._origin = shape.nodes.min(0)
        heating = require_finite("source", self._source(*_tensor(shape.nodes.T))) / self.conductivity
        fixed = np.array(list(self._fixed.values()))
        # Rough size of the answer: values on the outline, source and flux.
        volume = mesh.measures(shape.nodes, shape.cells).sum()
        thickness = shape.dimensions * volume / mesh.face_sizes(shape.nodes, shape.faces).sum()
        flux = max((float(np.abs(q).max()) for _, q in self._fluxes), default=0.0)
        rise = float(heating.abs().max()) * thickness**2 / 2 + flux * shape.size
        self._middle = float((fixed.max() + fixed.min()) / 2)
        self._scale = max(float(np.ptp(fixed)), rise) or 1.0
        self._find_jumps()

    def check(self, save=None):
        """Print each group with its condition and draw the points, before any training."""
        from .drawing import draw_groups

        shape = self.geometry
        print(shape)
        for name, words in self._words.items():
            print(f"  {name}: {words}")
        return draw_groups(shape, {name: f"{name}: {words}" for name, words in self._words.items()}, save)

    def _collect(self, boundary):
        """Turn conditions on groups into fixed node values and fluxes through faces."""
        shape = self.geometry
        for name in boundary:
            if name not in shape.groups:
                fail("unknown_group", group=name, groups=", ".join(shape.groups))
        self._fixed, self._words, fluxes = {}, {}, {}
        self._value_groups = []
        for name, members in shape.groups.items():
            condition = boundary.get(name)
            if condition is None:
                values = [shape.file_values[name][member] for member in members]
                if any(value is None for value in values):
                    fail("no_condition", group=name)
                self._words[name] = text("show_file")
            elif isinstance(condition, Flux):
                fluxes[name] = field(name, condition.value, shape.axes)
                insulated = condition.value == 0
                self._words[name] = text("show_insulated" if insulated else "show_flux", value=condition.value)
                continue
            else:
                function = field(name, condition, shape.axes)
                values = require_finite(name, function(*_tensor(shape.points[members].T))).tolist()
                self._words[name] = text("show_value", value=condition)
            self._value_groups.append(dict(zip(members, values)))
        for group in self._value_groups:
            for member, value in group.items():
                self._fixed.setdefault(member, value)
        if not self._fixed:
            fail("only_flux")

        # A face lies in a group when all its corners do. A face between two
        # groups goes to the flux group: the other side holds its own values.
        faces = shape.faces
        inside = {name: np.isin(faces, shape.groups[name]).sum(1) for name in shape.groups}
        self._group_faces = []
        held = np.zeros(len(faces), bool)
        for group in self._value_groups:
            whole = np.isin(faces, list(group)).all(1)
            self._group_faces.append(faces[whole])
            held |= whole
        self._fluxes = []
        if fluxes:
            names = list(fluxes)
            table = np.stack([inside[name] for name in names])
            best = np.where((table.max(0) > 0) & ~held, table.argmax(0), -1)
            # In a corner all points of a face may belong to two groups at once:
            # it goes to the group whose other faces nearby look the same way.
            tied = (table == table.max(0)).sum(0) > 1
            centers = shape.nodes[faces].mean(1)
            for face in np.flatnonzero(tied & (best >= 0)):
                looks = []
                for index in range(len(names)):
                    sure = np.flatnonzero((best == index) & ~tied)
                    if table[index, face] < table[:, face].max() or not len(sure):
                        looks.append(-2.0)
                        continue
                    away = np.linalg.norm(centers[sure] - centers[face], axis=1)
                    near = sure[np.argsort(away)[:6]]
                    looks.append(float((shape.normals[near] @ shape.normals[face]).max()))
                best[face] = int(np.argmax(looks))
            for index, name in enumerate(names):
                chosen = faces[best == index]
                if len(chosen):
                    values = require_finite(name, fluxes[name](*_tensor(shape.nodes[chosen].mean(1).T)))
                    self._fluxes.append((chosen, values.numpy() / self.conductivity))

    def _find_jumps(self):
        """Places on a flat outline where neighbors are held at different temperatures.

        The answer changes there almost at once, which a smooth network cannot
        follow. The angle around a point just outside the shape satisfies the heat
        equation and makes the same change, so it is put into the answer directly.
        """
        self._jumps = []
        shape = self.geometry
        if shape.dimensions == 3:
            return
        beside = {}
        for index, (i, j) in enumerate(shape.faces.tolist()):
            beside.setdefault(i, []).append((index, j))
            beside.setdefault(j, []).append((index, i))
        held = np.zeros(len(shape.faces), bool)
        known = {tuple(face) for faces in self._group_faces for face in faces.tolist()}
        for index, face in enumerate(shape.faces.tolist()):
            held[index] = tuple(face) in known or not (face[0] in self._fixed and face[1] in self._fixed)
        spots = []
        for index, (i, j) in enumerate(shape.faces.tolist()):
            if not held[index]:  # an edge between two groups
                spots.append(((shape.nodes[i] + shape.nodes[j]) / 2, shape.normals[index], i, j))
        for node in self._fixed:
            values = [group[node] for group in self._value_groups if node in group]
            if len(values) > 1 and np.ptp(values) > 0 and len(beside.get(node, [])) == 2:
                (one, i), (two, j) = beside[node]
                spots.append((shape.nodes[node], shape.normals[one] + shape.normals[two], i, j))
        for middle, outward, i, j in spots:
            if i not in self._fixed or j not in self._fixed:
                continue
            jump = self._fixed[j] - self._fixed[i]
            length = np.linalg.norm(outward)
            if abs(jump) < 0.02 * self._scale or length < 0.1:
                continue
            outward = outward / length
            center = middle + 0.5 * shape.spacing * outward
            ray = center + np.linspace(0.1, 2, 200)[:, None] * shape.size * outward
            if shape.contains(*ray.T).any():
                continue  # the shape wraps around: the angle would not be smooth in it

            def angle(place):
                x, y = place - middle
                return math.atan2(-outward[0] * y + outward[1] * x, -outward[0] * x - outward[1] * y)

            start, end = angle(shape.nodes[i]), angle(shape.nodes[j])
            if abs(end - start) > 0.3:
                self._jumps.append((center, outward, jump / (end - start)))

    def _sharp(self, *places):
        """The part of the answer that carries the jumps, and its slopes along the axes."""
        total, slope_x, slope_y = (torch.zeros_like(places[0]) for _ in range(3))
        for (cx, cy), (ox, oy), rate in self._jumps:
            x, y = places[0] - cx, places[1] - cy
            total = total + rate * torch.atan2(-ox * y + oy * x, -ox * x - oy * y)
            square = x**2 + y**2
            slope_x, slope_y = slope_x - rate * y / square, slope_y + rate * x / square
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
        return smooth + self._sharp(*place)[0] if self._jumps else smooth

    def _inner_places(self, *unit):
        """Spread points of the unit square or cube evenly over the shape."""
        shape = self.geometry
        total = np.cumsum(mesh.measures(shape.nodes, shape.cells))
        target = unit[0].numpy() * total[-1]
        chosen = np.minimum(np.searchsorted(total, target), len(total) - 1)
        before = np.where(chosen > 0, total[chosen - 1], 0.0)
        first = np.clip((target - before) / (total[chosen] - before), 0, 1)
        # Gaps between sorted random numbers are even shares of the corners.
        cuts = np.sort(np.stack([first, *(part.numpy() for part in unit[1:])], axis=1), axis=1)
        shares = np.diff(cuts, axis=1, prepend=0.0, append=1.0)
        places = np.einsum("pk,pkj->pj", shares, shape.nodes[shape.cells[chosen]])
        return places

    def _held_places(self):
        """Places with fixed values: inside the faces of each group, and lone points."""
        size = self.geometry.dimensions
        near, rest = (0.75, 0.25) if size == 2 else (2 / 3, 1 / 6)
        shares = np.full((size, size), rest) + (near - rest) * np.eye(size)
        places, wanted = [], []
        for group, faces in zip(self._value_groups, self._group_faces):
            if len(faces):
                corner_values = np.vectorize(group.get, otypes=[float])(faces)
                places.append((shares @ self.geometry.nodes[faces]).reshape(-1, size))
                wanted.append((corner_values @ shares.T).ravel())
            lone = sorted(group.keys() - set(faces.ravel().tolist()))
            places.append(self.geometry.nodes[lone])
            wanted.append(np.array([group[i] for i in lone], float))
        return np.concatenate(places), np.concatenate(wanted)

    def _make_residual(self, *unit, outline_weight):
        shape = self.geometry
        size, count = shape.size, shape.dimensions
        places = _tensor(self._inner_places(*unit).T)
        inside = self._to_unit(*places)
        load = self._source(*places) * size**2 / (self.conductivity * self._scale)
        drift = weight_inside = None
        if self._velocity:
            drift = [part * size for part in self._drift(*places)]
            # A fast flow makes the equation large: bring it back to normal size.
            if self._jumps:
                sharp = self._sharp(*places)[1]
                load = load - sum(speed * slope for speed, slope in zip(drift, sharp)) * size / self._scale
            weight_inside = 1 / max(float(sum(part**2 for part in drift).mean().sqrt()) / 10, 1.0)

        places, wanted = self._held_places()
        fixed = self._to_unit(*_tensor(places.T))
        if self._jumps:
            wanted = wanted - self._sharp(*_tensor(places.T))[0].numpy()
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
            if self._jumps:
                sharp = self._sharp(*_tensor(shape.nodes[faces].mean(1).T))[1]
                flux = flux - sum(slope * part for slope, part in zip(sharp, normal)) * size / self._scale
            through = middle, normal, flux, weight

        ratio = (size / self._extent).tolist()

        def slopes_of(network, places):
            """First and second derivatives in units of the shape's size."""
            found = network.with_derivatives(*places)[1:]
            firsts = [part * r for part, r in zip(found[:count], ratio)]
            return firsts, [part * r**2 for part, r in zip(found[count:], ratio)]

        def residual(network, stage):
            strength = outline_weight * (1 if stage else 1 / 3)
            firsts, seconds = slopes_of(network, inside)
            balance = sum(seconds) + load
            if drift:
                carried = sum(speed * slope for speed, slope in zip(drift, firsts))
                balance = weight_inside * (balance - carried)
            parts = [balance, strength * (network(*fixed) - wanted)]
            if through:
                middle, normal, flux, weight = through
                firsts, _ = slopes_of(network, middle)
                entering = sum(slope * part for slope, part in zip(firsts, normal))
                parts.append(strength * weight * (entering - flux))
            # Each part counts by its mean square, however many points it has.
            total = sum(len(part) for part in parts)
            return torch.cat([part * math.sqrt(total / len(part)) for part in parts])

        return residual

    def _reference(self):
        """Linear finite elements on the cells between the points, refined.

        The change made by the last refinement tells how far to trust this
        check: the error of the finer answer is about a third of it.
        """

        def source(places):
            return self._source(*_tensor(places.T)).numpy() / self.conductivity

        drift = None
        if self._velocity:

            def drift(places):
                return torch.stack(self._drift(*_tensor(places.T)), dim=1).numpy()

        nodes, cells = self.geometry.nodes, self.geometry.cells
        fixed, fluxes, held = dict(self._fixed), self._fluxes, self._group_faces
        coarse, fine = None, mesh.finite_elements(nodes, cells, source, fixed, fluxes, drift)
        limit = 60000 if self.geometry.dimensions == 2 else 150000
        for _ in range(2):
            if coarse is not None and len(cells) * 2**self.geometry.dimensions > limit:
                break
            count = len(nodes)
            nodes, cells, pairs = mesh.refine(nodes, cells)
            numbers = {pair: count + i for i, pair in enumerate(map(tuple, pairs.tolist()))}
            finer = []
            for faces in held:
                for face in faces.tolist():
                    for k, i in enumerate(face):
                        for j in face[k + 1 :]:
                            fixed[numbers[min(i, j), max(i, j)]] = (fixed[i] + fixed[j]) / 2
                finer.append(mesh.refine_faces(faces, numbers) if len(faces) else faces)
            held = finer
            parts = 2 ** (self.geometry.dimensions - 1)
            fluxes = [(mesh.refine_faces(faces, numbers), np.repeat(q, parts)) for faces, q in fluxes]
            coarse, fine = fine, mesh.finite_elements(nodes, cells, source, fixed, fluxes, drift)
        change = fine[: len(coarse)] - coarse
        spread = np.std(fine) or np.abs(fine).max() or 1.0
        self._reference_doubt = float(np.sqrt(np.mean(change**2)) / spread / 3)
        used = np.unique(cells)
        return *nodes[used].T, fine[used]


def _tensor(array):
    return torch.tensor(np.asarray(array), dtype=DTYPE)

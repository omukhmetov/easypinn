"""FlowShape: steady flow of a fluid through a flat shape from CSV files, with heat."""

import math
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import mesh
from .fluid import solve_flow
from .geometry import Geometry
from .inputs import DTYPE, field, number, require_finite
from .messages import fail, text
from .problem import Problem
from .result import FlowResult, percent, relative_error
from .shape import COLUMNS, Flux, PointsInside, PoissonShape
from .tables import Table
from .training import FLOW_QUALITY, train

_TYPES = {
    "speed": "speed", "скорость": "speed",
    "velocity_x": "velocity_x", "скорость_x": "velocity_x",
    "velocity_y": "velocity_y", "скорость_y": "velocity_y",
    "wall": "wall", "стенка": "wall", "outlet": "outlet", "выход": "outlet",
    "temperature": "temperature", "температура": "temperature",
    "flux": "flux", "поток": "flux", "insulated": "insulated", "изоляция": "insulated",
}
_NO_VALUE = ("wall", "outlet", "insulated")
_MOTION, _HEAT = ("speed", "velocity_x", "velocity_y", "wall", "outlet"), ("temperature", "flux", "insulated")
# Places on an edge where the conditions are asked for, from 0 to 1, and the
# shares of its start, middle and end in a parabola through the three.
_ON_EDGE = np.array([0.1127, 0.5, 0.8873])
_PARABOLA = np.stack([(1 - _ON_EDGE) * (1 - 2 * _ON_EDGE), 4 * _ON_EDGE * (1 - _ON_EDGE), _ON_EDGE * (2 * _ON_EDGE - 1)])


def read_flow_conditions(file):
    """Read a CSV file with columns group, type, value: a group may have several lines."""
    table = Table(file, COLUMNS, ("group", "type", "value"))
    conditions = {}
    for line, record in table.rows:
        group, kind, cell = (record.get(name, "") for name in ("group", "type", "value"))
        where = {"name": table.name, "line": line}
        if kind.lower() not in _TYPES:
            fail("bad_flow_type", cell=kind, **where)
        kind = _TYPES[kind.lower()]
        chosen = conditions.setdefault(group, {})
        if kind in chosen:
            fail("group_twice", group=group, **where)
        if kind in _NO_VALUE:
            chosen[kind] = True
            continue
        if not cell:
            fail("no_value", group=group, **where)
        cell = table.decimal(cell)
        try:
            chosen[kind] = float(cell)
        except ValueError:
            chosen[kind] = cell  # a formula such as 0.1*(1-y^2)
    return conditions


class _HeatInFlow(PoissonShape):
    """Heat carried by the flow the first network found."""

    _reference_velocity = None  # of the classical solver, at the nodes

    def _reference_drift(self, nodes):
        return self._reference_velocity[: len(nodes)] * self.density * self.heat_capacity / self.conductivity


class FlowShape(PointsInside, Problem):
    """Steady flow of an incompressible fluid (Navier-Stokes) and the heat it carries.

    geometry: name of the file with points, or a Geometry. Flat shapes only.
    boundary: name of the file with conditions, or a dictionary such as
        {"inlet": {"speed": 0.01, "temperature": 20}, "walls": {"temperature": 80},
         "outlet": {"outlet": True}}.
        speed is how fast the fluid enters through the group; velocity_x and
        velocity_y set the motion of a sliding wall. A group with none of these is
        a wall at rest. Without temperatures only the flow is computed.
    viscosity: dynamic viscosity of the fluid (water: 0.001 Pa*s). density: its density.
    conductivity, heat_capacity: of the fluid, needed for the temperature.

    The temperature does not change the flow: there is no buoyancy.
    """

    _hints = ("hint_slower",)
    _result_type = FlowResult
    _quality = FLOW_QUALITY
    # Half of the points go where the file has many: near thin and round bodies.
    _follow = 0.5
    # How much more a miss on the outline counts than one in the balance of forces.
    # Unlike in PoissonShape it is the same all the time: a weak start lets the
    # fluid leak through obstacles, and training never recovers from that.
    _extra_settings = {"outline_weight": 3.0}

    def __init__(self, geometry, boundary=None, viscosity=None, density=1, conductivity=None, heat_capacity=1):
        self.geometry = shape = geometry if isinstance(geometry, Geometry) else Geometry(geometry)
        if shape.dimensions != 2:
            fail("flat_flow_only")
        if viscosity is None:
            fail("no_viscosity")
        self.viscosity = number("viscosity", viscosity, positive=True)
        self.density = number("density", density, positive=True)
        self.heat_capacity = number("heat_capacity", heat_capacity, positive=True)
        self._origin, self._extent = shape.nodes.min(0), np.ptp(shape.nodes, axis=0)
        self._waviness = tuple(np.minimum(self._extent / self._extent.min(), 64.0) ** 0.5)
        if isinstance(boundary, (str, Path)):
            boundary = read_flow_conditions(boundary)
        motion, heat = self._sort_conditions(boundary or {})
        self._hold(motion)

        self._speed = float(np.linalg.norm(self._edge_values, axis=2).max())
        if not self._speed > 0:
            fail("nothing_moves")
        through = np.einsum("kei,ei->ke", self._edge_values, shape.normals[self._held])
        lengths = mesh.face_sizes(shape.nodes, shape.faces[self._held])
        through = (np.array([1, 4, 1]) / 6 @ through) * lengths
        self._closed = not len(self._open)
        if self._closed and abs(through.sum()) > 0.01 * max(np.abs(through).sum(), 0.01 * self._speed * shape.size):
            fail("no_outlet")
        area = mesh.measures(shape.nodes, shape.cells).sum()
        self._width = 2 * area / mesh.face_sizes(shape.nodes, shape.faces).sum()
        self.reynolds = self.density * self._speed * self._width / self.viscosity
        # Usual size of the forces per area, and of the pressure along the shape.
        self._force = self.density * self._speed**2 + 5 * self.viscosity * self._speed / self._width
        self._pressure = self._force * max(self.geometry.size / self._width / 2, 1.0)

        self.conductivity = None
        self._heat = None
        if heat:
            if conductivity is None:
                fail("no_conductivity")
            self.conductivity = number("conductivity", conductivity, positive=True)
            self._heat = heat
            self._heat_problem((0, 0))  # finds mistakes in the conditions before training

    def check(self, save=None):
        """Print each group with its conditions and draw the points, before any training."""
        from .drawing import draw_groups

        print(self.geometry)
        for name, words in self._words.items():
            print(f"  {name}: {words}")
        print(text("reynolds", value=f"{self.reynolds:.3g}"))
        return draw_groups(self.geometry, {name: f"{name}: {words}" for name, words in self._words.items()}, save)

    def solve(self, quality="normal", seed=0, quiet=False, heat=None, **network_settings):
        """Train one network for the flow and, if temperatures are given, one for the heat.

        The settings are the same as for the other problems and go to both networks.
        Two go to the flow only: newton_steps, how many steps of its main optimizer,
        and outline_weight, how much more the conditions count than the equation. heat={"neurons": 40, "outline_weight": 40} sets the second network apart.
        """
        manual = dict(network_settings)
        settings, extra = self._read_settings(quality, manual)
        shared = {name: value for name, value in network_settings.items() if name not in ("outline_weight", "newton_steps")}
        if heat is not None and not isinstance(heat, dict):
            fail("heat_settings")
        if self._heat:
            # Look for mistakes now, not after the first network is trained.
            self._heat_problem((0, 0))._read_settings(quality, shared | (heat or {}))
        if not quiet:
            print(self._announce(settings), flush=True)
        reference = self._reference()
        network = train(partial(self._make_residual, **extra), settings, seed, self._waviness, outputs=2,
                        begin=self._begin)
        velocity, pressure, nodes, corners, used = reference
        shift = 0.0
        if self._closed:  # only differences of pressure mean anything here
            shift = float(self._answer(network, *_tensor(nodes[used].T))[2].mean())
            pressure = pressure - pressure[used].mean()

        def flow(*place):
            u, v, p = self._answer(network, *place)
            return u, v, p - shift

        found = torch.stack(flow(*_tensor(nodes.T))).numpy()
        # A point too close to the outline belongs to no cell: nothing is known there.
        real = np.concatenate([used, np.arange(corners, len(nodes))])
        miss = ((found[:2].T - velocity)[real] ** 2).sum(1).mean()
        errors = {
            "velocity": float(np.sqrt(miss / (velocity[real] ** 2).sum(1).mean())),
            "pressure": relative_error(found[2, used], pressure[used]),
        }
        warm = None
        if self._heat:
            if not quiet:
                print(text("now_heat"), flush=True)
            problem = self._heat_problem((lambda x, y: flow(x, y)[0], lambda x, y: flow(x, y)[1]))
            problem._reference_velocity = velocity
            problem._refinements = 2 if corners > len(self.geometry.nodes) else 1
            warm = problem.solve(quality, seed, quiet=True, **(shared | (heat or {})))
            errors["temperature"] = warm.error
            self._reference_doubt = max(self._reference_doubt, problem._reference_doubt)
        result = FlowResult(self, flow, warm, errors)
        if not quiet:
            print(result.message())
            if self._reference_doubt > 0.01:
                print(text("rough_reference", error=percent(self._reference_doubt)))
        return result

    def _heat_problem(self, velocity):
        return _HeatInFlow(self.geometry, self._heat, conductivity=self.conductivity, velocity=velocity,
                           density=self.density, heat_capacity=self.heat_capacity)

    def _sort_conditions(self, boundary):
        """Split the conditions of each group into those for motion and those for heat."""
        shape = self.geometry
        for name, given in boundary.items():
            if name not in shape.groups:
                fail("unknown_group", group=name, groups=", ".join(shape.groups))
            if not isinstance(given, dict) or not set(given) <= set(_MOTION + _HEAT):
                fail("flow_condition", group=name, known=", ".join(_MOTION + _HEAT))
        warm = any(set(given) & set(_HEAT) for given in boundary.values())
        motion, heat, self._words = {}, {}, {}
        for name in shape.groups:
            given = boundary.get(name, {})
            moves = {key: given[key] for key in _MOTION if key in given}
            alone = set(moves) & {"speed", "wall", "outlet"}
            if len(moves) > 1 and alone:
                fail("one_motion", group=name, given=", ".join(moves))
            motion[name] = moves or {"wall": True}
            words = [text(f"show_{key}", value=value) for key, value in motion[name].items()]
            if warm:
                warmth = [key for key in _HEAT if key in given]
                if not warmth and "outlet" in moves:
                    warmth = ["insulated"]
                if len(warmth) != 1:
                    fail("one_heat", group=name)
                value = given.get(warmth[0])
                heat[name] = {"temperature": value, "flux": Flux(value), "insulated": Flux(0)}[warmth[0]]
                key = "show_value" if warmth[0] == "temperature" else f"show_{warmth[0]}"
                words.append(text(key, value=value))
            self._words[name] = ", ".join(words)
        return motion, heat

    def _hold(self, motion):
        """Give every edge of the outline to a group and find the velocity on it.

        The velocity on an edge is a parabola through its start, middle and end.
        """
        shape = self.geometry
        faces, normals, names = shape.faces, shape.normals, list(shape.groups)
        inside = np.stack([np.isin(faces, shape.groups[name]).sum(1) for name in names])
        whole = inside == 2
        owner = np.where(whole.sum(0) == 1, whole.argmax(0), -1)
        centers = shape.nodes[faces].mean(1)
        sure = owner.copy()
        still = ["wall" in motion[name] for name in names]
        for edge in np.flatnonzero(owner < 0):
            # An edge between two groups goes to the one that looks the same way.
            looks = []
            for index in np.flatnonzero(inside[:, edge]):
                own = np.flatnonzero(sure == index)
                like = -2.0
                if len(own):
                    near = own[np.argsort(np.linalg.norm(centers[own] - centers[edge], axis=1))[:2]]
                    like = float((normals[near] @ normals[edge]).max())
                looks.append((round(like, 3), still[index], -index))
            owner[edge] = -max(looks)[2]

        is_open = np.array(["outlet" in motion[name] for name in names])[owner]
        self._held, self._open = np.flatnonzero(~is_open), np.flatnonzero(is_open)
        parts = {name: self._velocity_of(name, motion[name]) for name in names}
        at_nodes = {}
        for edge in self._held:
            for node in faces[edge].tolist():
                at_nodes.setdefault(node, []).append(edge)
        node_values = {}
        for node, edges in at_nodes.items():
            groups = {owner[edge] for edge in edges}
            if any(still[group] for group in groups):
                node_values[node] = np.zeros(2)  # the fluid sticks to a wall at rest
                continue
            group = min(groups)
            normal = normals[[edge for edge in edges if owner[edge] == group]].sum(0)
            node_values[node] = parts[names[group]](shape.nodes[[node]], (normal / np.linalg.norm(normal))[None])[0]
        middle = np.zeros((len(self._held), 2))
        for index, name in enumerate(names):
            own = owner[self._held] == index
            if own.any():
                middle[own] = parts[name](centers[self._held[own]], normals[self._held[own]])
        start, end = (np.array([node_values[n] for n in faces[self._held, k].tolist()]) for k in (0, 1))
        self._edge_values = np.stack([start, middle, end])

    def _velocity_of(self, name, moves):
        axes = self.geometry.axes
        if "speed" in moves:
            speed = field(f"{name}: speed", moves["speed"], axes)
            return lambda places, normals: -_values(name, speed, places)[:, None] * normals
        both = [field(f"{name}: {key}", moves.get(key, 0), axes) for key in ("velocity_x", "velocity_y")]
        return lambda places, normals: np.stack([_values(name, part, places) for part in both], axis=1)

    def _to_unit(self, *place):
        return [(part - start) / extent for part, start, extent in zip(place, self._origin, self._extent)]

    def _answer(self, network, *place):
        now, slope_x, slope_y = network.with_derivatives(*self._to_unit(*place))[:3]
        u = slope_y[:, 0] * self._speed * self._width / self._extent[1]
        v = -slope_x[:, 0] * self._speed * self._width / self._extent[0]
        return u, v, now[:, 1] * self._pressure

    def _begin(self, network):
        """Set the first layer: every neuron bends at a random point of the cloud.

        It bends as sharply as the file has points there, or less. So the network
        sees small details from the start where the user has put many points.
        """
        shape, layer = self.geometry, network.layers[0]
        count = layer.out_features
        near = cKDTree(shape.nodes).query(shape.nodes, k=5)[0][:, 1:].mean(1)
        chance = torch.rand(3, count, dtype=DTYPE).numpy()
        at = (chance[0] * len(shape.nodes)).astype(int)
        size = np.exp(np.log(2 * near[at]) * (1 - chance[1]) + np.log(shape.size / 2) * chance[1])
        slope = np.stack([np.cos(2 * np.pi * chance[2]), np.sin(2 * np.pi * chance[2])], 1) / size[:, None]
        shift = (slope * (self._origin + self._extent / 2 - shape.nodes[at])).sum(1)
        with torch.no_grad():
            layer.weight.copy_(_tensor(slope * self._extent / 2) / network.stretch)
            layer.bias.copy_(_tensor(shift))

    def _make_residual(self, *unit, outline_weight, placing):
        shape, width = self.geometry, self._width
        chosen = placing.spread(*unit)
        inside = self._to_unit(*_tensor(chosen.T))
        ratio = (width / self._extent).tolist()

        ends = shape.nodes[shape.faces]
        places = ends[:, None, 0] * (1 - _ON_EDGE)[:, None] + ends[:, None, 1] * _ON_EDGE[:, None]
        held = self._to_unit(*_tensor(places[self._held].reshape(-1, 2).T))
        wanted = _tensor(np.einsum("kei,kq->eqi", self._edge_values, _PARABOLA).reshape(-1, 2)).T / self._speed
        free = normal = None
        if len(self._open):
            free = self._to_unit(*_tensor(places[self._open].reshape(-1, 2).T))
            normal = _tensor(np.repeat(shape.normals[self._open], len(_ON_EDGE), axis=0).T)

        # Friction is enormous in the thin layer at a sharp nose. Counted in full,
        # it would take all the attention from the rest of the shape.
        far = _distance(chosen, ends)
        weight = far / (far + 0.3 * width)
        weight = _tensor(weight / np.sqrt((weight**2).mean()))

        # Everything is measured in the usual speed, width and force.
        inertia = self.density * self._speed**2 / self._force
        friction = self.viscosity * self._speed / self._width / self._force
        press = self._pressure / self._force
        x, y = ratio
        scales = _tensor([x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3])[:, None, None]

        def rows(network, share):
            s = network.with_third_derivatives(*inside)[1] * scales
            f, p = s[..., 0], s[..., 1]
            u, v, heavy = f[1], -f[0], inertia * share
            forces = torch.stack([
                heavy * (u * f[3] + v * f[4]) + press * p[0] - friction * (f[6] + f[8]),
                -heavy * (u * f[2] + v * f[3]) + press * p[1] + friction * (f[5] + f[7]),
            ])
            s = (network.with_third_derivatives(*held)[1] * scales)[..., 0]
            moves = torch.stack([s[1], -s[0]]) - wanted
            parts = [weight * forces / math.sqrt(len(weight)), outline_weight * moves / math.sqrt(moves.shape[1])]
            if free:
                # Where the fluid leaves, nothing pushes or drags it from outside.
                now, s = network.with_third_derivatives(*free)
                s = (s * scales)[..., 0]
                drag = torch.stack([s[3] * normal[0] + s[4] * normal[1], -s[2] * normal[0] - s[3] * normal[1]])
                parts.append(outline_weight * (friction * drag - press * now[:, 1] * normal) / math.sqrt(normal.numel()))
            else:
                level = network.with_third_derivatives(*(part[:1] for part in inside))[0]
                parts.append(press * level[:, 1][None])
            return parts

        def residual(network, stage):
            misses = torch.cat([part.reshape(-1) for part in rows(network, 1.0)])
            return misses * math.sqrt(len(misses))

        residual.rows = rows
        return residual

    def _reference(self):
        """Classical answer: velocity at nodes and side middles, pressure at nodes that are in use."""
        nodes, cells = self.geometry.nodes, self.geometry.cells
        faces, values = self.geometry.faces[self._held], self._edge_values
        coarse = None
        while True:
            count = len(nodes)
            pairs, middle = mesh.middles(cells, count)
            every = np.vstack([nodes, nodes[pairs].mean(1)])
            numbers = {pair: count + i for i, pair in enumerate(map(tuple, pairs.tolist()))}
            between = np.array([numbers[min(i, j), max(i, j)] for i, j in faces.tolist()])
            held = {}
            for spots, given in zip((faces[:, 0], between, faces[:, 1]), values):
                held.update(zip(spots.tolist(), map(tuple, given.tolist())))
            velocity, pressure, reached = solve_flow(
                nodes, cells, middle, len(every), self.viscosity, self.density, held, self._closed
            )
            if not reached:
                fail("not_steady", value=f"{self.reynolds:.3g}")
            if coarse is not None:
                change = velocity[: len(coarse)] - coarse
                size = np.sqrt((velocity**2).sum(1).mean())
                self._reference_doubt = float(np.sqrt((change**2).sum(1).mean()) / size / 3)
                break
            self._reference_doubt = 0.0
            if len(cells) * 4 > 16000:
                break
            coarse = velocity
            start, half, end = values
            values = np.concatenate([
                np.stack([start, (3 * start + 6 * half - end) / 8, half]),
                np.stack([half, (3 * end + 6 * half - start) / 8, end]),
            ], axis=1)
            faces = np.concatenate([np.stack([faces[:, 0], between], 1), np.stack([between, faces[:, 1]], 1)])
            nodes, cells, _ = mesh.refine(nodes, cells)
        return velocity, pressure, every, count, np.unique(cells)


def _distance(places, edges):
    """From each place to the nearest of the edges."""
    start, along = edges[:, 0], edges[:, 1] - edges[:, 0]
    out = np.empty(len(places))
    for part in np.array_split(np.arange(len(places)), len(places) // 500 + 1):
        away = places[part, None] - start
        share = np.clip((away * along).sum(2) / (along**2).sum(1), 0, 1)
        out[part] = np.linalg.norm(away - share[..., None] * along, axis=2).min(1)
    return out


def _values(name, function, places):
    return require_finite(name, function(*_tensor(places.T))).numpy()


def _tensor(array):
    return torch.tensor(np.asarray(array), dtype=DTYPE)

"""FlowShape: steady flow of a fluid through a flat shape from CSV files, with heat."""

import copy
import math
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import mesh
from .begin import LEAN, begin_flat
from .balance import AT_ONCE, Alike, Balance, Cells, Part
from .fluid import solve_flow
from .geometry import Geometry
from .inputs import DTYPE, at_home, field, number, require_finite
from .messages import fail, text
from .problem import Problem
from .result import FlowResult
from .shape import COLUMNS, Flux, PointsInside, PoissonShape
from .tables import Table
from .training import EVENLY, FLOW_QUALITY, train

_TYPES = {
    "speed": "speed", "скорость": "speed",
    "velocity_x": "velocity_x", "скорость_x": "velocity_x",
    "velocity_y": "velocity_y", "скорость_y": "velocity_y",
    "velocity_z": "velocity_z", "скорость_z": "velocity_z",
    "wall": "wall", "стенка": "wall", "outlet": "outlet", "выход": "outlet",
    "temperature": "temperature", "температура": "temperature",
    "flux": "flux", "поток": "flux", "insulated": "insulated", "изоляция": "insulated",
}
_NO_VALUE = ("wall", "outlet", "insulated")
_MOTION, _HEAT = ("speed", "velocity_x", "velocity_y", "velocity_z", "wall", "outlet"), ("temperature", "flux", "insulated")
# Places on an edge where the conditions are asked for, from 0 to 1, and the
# shares of its start, middle and end in a parabola through the three.
_ON_EDGE = np.array([0.1127, 0.5, 0.8873])
_PARABOLA = np.stack([(1 - _ON_EDGE) * (1 - 2 * _ON_EDGE), 4 * _ON_EDGE * (1 - _ON_EDGE), _ON_EDGE * (2 * _ON_EDGE - 1)])


# How much the parts of the training count. The balance of forces counts more when
# friction is weak; the amount of fluid that crosses the outline more than its speed there.
_BALANCE, _PASSES = 2.4, 10.0
_FAST = 500  # Reynolds number at which the balance counts twice as much
# Where the classical pressure moves by more than this part of its spread when the
# cells are halved, it has no definite value.
_LOOSE = 0.05
_TURBULENT = 2000  # Reynolds number above which most flows are not smooth any more
_LEVEL = 0.02  # less change of pressure than this part of the usual force is no change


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

# What the check of the flow leaves behind.
_CHECKS = {"_pressure_places", "_sharp_places", "_sharpest", "_used", "_growth", "_reference_doubt", "_reference_temperature"}
QUICK = 50  # Reynolds or Peclet number from which training does more


class _HeatInFlow(PoissonShape):
    """Heat carried by the flow the first network found."""

    _reference_velocity = None  # of the classical solver, at the nodes
    _quick = False  # whether the flow takes heat along much faster than it spreads by itself

    def _read_settings(self, quality, network_settings):
        settings, extra = super()._read_settings(quality, network_settings)
        # A thin warm layer takes longer to learn. In a solid shape it is missed between the points.
        name, times = ("newton_steps", 2) if self.geometry.dimensions == 2 else ("points", 2.5)
        if self._quick and name not in network_settings:
            settings = replace(settings, **{name: round(times * getattr(settings, name))})
        return settings, extra

    def _reference_drift(self, nodes):
        return self._reference_velocity[: len(nodes)] * self.density * self.heat_capacity / self.conductivity


class FlowShape(PointsInside, Problem):
    """Flow of an incompressible fluid (Navier-Stokes) and the heat it carries, steady or changing with time.

    geometry: name of the file with points, or a Geometry. Flat or solid.
    boundary: name of the file with conditions, or a dictionary such as
        {"inlet": {"speed": 0.01, "temperature": 20}, "walls": {"temperature": 80},
         "outlet": {"outlet": True}}.
        speed is how fast the fluid enters through the group; velocity_x,
        velocity_y (and velocity_z) set the motion of a sliding wall. A group with none of these is
        a wall at rest. Without temperatures only the flow is computed.
    viscosity: dynamic viscosity of the fluid (water: 0.001 Pa*s). density: its density.
    conductivity, heat_capacity: of the fluid, needed for the temperature.

    expansion: thermal expansion coefficient of the fluid, in 1/K (air at 20 degrees: 0.0034). With it
        warm fluid rises, against y, and moves by itself (natural convection). Flat shapes only.
        gravity: 9.81 m/s2. outside_temperature: of the fluid behind the openings; by default that of
        the entering fluid. An opening is a group with {"outlet": True}: the fluid may also come in there.
    Without expansion the temperature does not change the flow.

    time: how many seconds to follow the flow, which starts from rest. Without it the flow is steady.
        Speeds, temperatures and fluxes may then change with time, for example "0: 0; 10: 0.02".
    sensors: name of a CSV file with measured temperatures (x, y[, z], temperature), and with time the moments t. With it
        the conductivity or the flux through one group may be unknown: write "?" for it.
    initial: temperature of the fluid at the start. starts_in: in how many seconds the flow reaches its speed.
    """

    _hints = ("hint_slower",)
    _result_type = FlowResult
    _networks = ("flow", "temperature")
    _quality = FLOW_QUALITY
    # Half of the points go where the file has many: near thin and round bodies.
    _follow = 0.5
    # How much more a miss on the outline counts than one in the balance of forces.
    # Unlike in PoissonShape it is the same all the time: a weak start lets the
    # fluid leak through obstacles, and training never recovers from that.
    # The others multiply the usual weights of the balance of forces, of the fluid
    # that gets through the outline, and of the condition where the fluid leaves.
    _extra_settings = {"outline_weight": 3.0, "equation_weight": 1.0, "passes_weight": 1.0, "outlet_weight": 1.0}
    _known_flow = _found_flow = None  # what the training of an equal flow has found, and that of this one, see seeking_flow.py
    found = None  # the number found from the sensors
    unknown_words = PoissonShape.unknown_words
    _heat_type = _HeatInFlow
    _name = "FlowShape"  # for a solid shape too
    _rise = 0.5  # the part of the training during which inertia is switched on
    _shaky_words = "swings", "leans"  # said when a real flow would not stay like this
    _least = 0.0  # a flow slower than this part of the usual speed counts as none
    _outputs = 2  # of the network: stream function and pressure
    _face_shares = np.array([1, 4, 1]) / 6  # of start, middle and end in the mean over an edge

    def __init__(self, geometry, boundary=None, viscosity=None, density=1, conductivity=None, heat_capacity=1,
                 expansion=None, gravity=9.81, outside_temperature=None, time=None, initial=None,
                 starts_in=None, sensors=None):
        if isinstance(boundary, (str, Path)):
            boundary = read_flow_conditions(boundary)
        from .seeking import is_unknown

        if sensors is not None or is_unknown(conductivity) or any(
                isinstance(given, dict) and is_unknown(given.get("flux")) for given in (boundary or {}).values()):
            from .seeking_flow import seek

            return seek(self, geometry, boundary or {}, conductivity, sensors, viscosity=viscosity, density=density, heat_capacity=heat_capacity,
                        expansion=expansion, gravity=gravity, outside_temperature=outside_temperature, time=time, initial=initial, starts_in=starts_in)
        self.geometry = self._shape = shape = geometry if isinstance(geometry, Geometry) else Geometry(geometry)
        if shape.dimensions == 3:
            from .solid_flow import SolidFlow

            self.__class__ = SolidFlow
            self._shape = shape = shape.without_slits()
        if time is not None:
            from .moving_flow import MovingFlow

            if shape.dimensions == 3:
                from .moving_solid_flow import MovingSolidFlow as MovingFlow
            self.time, self.__class__ = number("time", time, positive=True), MovingFlow
            starts_in = None if starts_in is None else min(number("starts_in", starts_in, positive=True), self.time)
            self._initial = initial
        elif initial is not None or starts_in is not None:
            fail("initial_needs_time" if starts_in is None else "starts_needs_time")
        if viscosity is None:
            fail("no_viscosity")
        self.viscosity = number("viscosity", viscosity, positive=True)
        self.density = number("density", density, positive=True)
        self.heat_capacity = number("heat_capacity", heat_capacity, positive=True)
        self._origin, self._extent = shape.nodes.min(0), np.ptp(shape.nodes, axis=0)
        self._waviness = tuple(np.minimum(self._extent / self._extent.min(), 64.0) ** 0.5)
        motion, heat = self._sort_conditions(boundary or {})
        if time is not None and (initial is None) == bool(heat):
            fail("need_initial" if heat else "initial_needs_heat")
        self._hold(motion)

        together = expansion is not None or time is not None and heat  # one network for the flow and the temperature
        if together:
            self._rises(heat, expansion, gravity, outside_temperature, conductivity)
        self._speed = self._usual_speed()
        if not self._speed > 0:
            fail("nothing_moves")
        through = np.einsum("kei,ei->ke", self._edge_values, shape.normals[self._held])
        lengths = mesh.face_sizes(shape.nodes, shape.faces[self._held])
        through = (self._face_shares @ through) * lengths
        self._closed = not len(self._open)
        if self._closed and abs(through.sum()) > 0.01 * max(np.abs(through).sum(), 0.01 * self._speed * shape.size):
            fail("no_outlet")
        area = mesh.measures(shape.nodes, shape.cells).sum()
        self._width = shape.dimensions * area / mesh.face_sizes(shape.nodes, shape.faces).sum()
        self.reynolds = self.density * self._speed * self._width / self.viscosity
        # Usual size of the forces per area, and of the pressure along the shape.
        self._force = self.density * self._speed**2 + 5 * self.viscosity * self._speed / self._width
        self._pressure = self._force * max(self.geometry.size / self._width / 2, 1.0)
        self._prepare()
        if time is not None:
            self._over_time(starts_in)

        if together:
            return
        self.conductivity = None
        self._heat = None
        if heat:
            if conductivity is None:
                fail("no_conductivity")
            self.conductivity = number("conductivity", conductivity, positive=True)
            self._heat = heat
            self._heat_problem((0,) * shape.dimensions)  # finds mistakes in the conditions before training

    def _rises(self, heat, expansion, gravity, outside_temperature, conductivity):
        """Warm fluid is lighter: from now on this is a WarmFlow."""
        from .warm_flow import WarmFlow

        self.expansion = 0.0 if expansion is None else number("expansion", expansion, positive=True)
        self.gravity = number("gravity", gravity, positive=True)
        self.outside_temperature = None if outside_temperature is None else number("outside_temperature", outside_temperature)
        if not heat:
            fail("rises_without_heat")
        solid = self.geometry.dimensions == 3
        if conductivity is None:
            fail("no_conductivity")
        self.conductivity, self._heat = number("conductivity", conductivity, positive=True), heat
        if solid and self.time_dependent:
            from .moving_solid_flow import MovingWarmSolidFlow as WarmFlow
        elif solid:
            from .warm_solid_flow import WarmSolidFlow as WarmFlow
        elif self.time_dependent:
            from .moving_flow import MovingWarmFlow as WarmFlow
        self.__class__ = WarmFlow

    def _usual_speed(self):
        return float(np.linalg.norm(self._edge_values, axis=2).max())

    def check(self, save=None):
        """Print each group with its conditions and draw the points, before any training."""
        from .drawing import draw_groups

        print(self.geometry)
        for name, words in self._words.items():
            print(f"  {name}: {words}")
        print(self._number_words())
        return draw_groups(self.geometry, {name: f"{name}: {words}" for name, words in self._words.items()}, save)

    def _number_words(self):
        return text("reynolds", value=f"{self.reynolds:.3g}")

    def solve(self, quality="normal", seed=0, quiet=False, heat=None, **network_settings):
        """Train one network for the flow and, if temperatures are given, one for the heat.

        The settings are the same as for the other problems and go to both networks.
        Some go to the flow only: newton_steps, how many steps of the main optimizer,
        and the weights: outline_weight, how much the conditions count, and equation_weight,
        passes_weight and outlet_weight, which multiply the usual weights (1 changes nothing) of the
        balance of forces, of the fluid that gets through the outline and of the outlet.
        heat={"neurons": 40, "newton_steps": 100} sets the second network apart. Fluid that rises by
        itself (expansion) needs one network only.
        """
        manual = dict(network_settings)
        settings, extra = self._read_settings(quality, manual)
        shared = {name: value for name, value in network_settings.items() if name not in {"newton_steps", *self._extra_settings}}
        if heat is not None and not isinstance(heat, dict):
            fail("heat_settings")
        if heat and len(self._networks) == 1:
            fail("one_network")
        if self._heat:
            # Look for mistakes now, not after the first network is trained.
            self._heat_problem((0,) * self.geometry.dimensions)._read_settings(quality, shared | (heat or {}))
        if not quiet:
            print(self._announce(settings), flush=True)
        known = self._known_flow
        if known is None:
            reference = self._reference()
            network = train(partial(self._make_residual, **extra), settings, seed, self._waviness, outputs=self._outputs,
                            begin=self._begin, rise=self._rise, evenly=EVENLY)
            reference = self._same_flow(network, reference)
            known = self._found_flow = network, reference, {name: value for name, value in vars(self).items() if name in _CHECKS}
        network, reference, checks = known
        vars(self).update(checks)
        velocity, pressure, nodes, corners, used = reference
        shift = 0.0
        if self._closed:  # only differences of pressure mean anything here
            shift = float(self._answer(network, *_tensor(nodes[self._pressure_places].T))[-1].mean())
            pressure = pressure - pressure[self._pressure_places].mean()

        def flow(*place):
            *velocity, pressure = self._answer(network, *place)
            return *velocity, pressure - shift

        with torch.no_grad():
            found = torch.stack(flow(*_tensor(nodes.T))).numpy()
        # A point too close to the outline belongs to no cell: nothing is known there.
        real = np.concatenate([used, np.arange(corners, len(nodes))])
        miss = ((found[:-1].T - velocity)[real] ** 2).sum(1).mean()
        errors = {
            "velocity": float(np.sqrt(miss) / max(np.sqrt((velocity[real] ** 2).sum(1).mean()), self._least * self._speed)),
            "pressure": self._pressure_error(found[-1], pressure),
        }
        warm = None
        if self._heat:
            if not quiet and len(self._networks) > 1:
                print(text("now_heat"), flush=True)
            warm = self._heat_result(network, flow, nodes, velocity, corners, quality, seed, shared | (heat or {}))
            errors["temperature"] = warm.error
        result = FlowResult(self, flow, warm, errors)
        result.history = {"flow": network.history} | (warm.history if warm else {})
        if not quiet:
            print(result.message())
            for note in self._notes() + result.stops():
                print(note)
        return result

    def _heat_result(self, network, flow, nodes, velocity, corners, quality, seed, settings):
        """Train the network for the temperature in the flow that was found."""
        problem = self._heat_problem(tuple(partial(_part_of, flow, axis) for axis in range(self.geometry.dimensions)))
        problem._reference_velocity = velocity
        problem._refinements = 2 if corners > len(self._shape.nodes) else 1
        warm = problem.solve(quality, seed, quiet=True, **settings)
        self._reference_doubt = max(self._reference_doubt, problem._reference_doubt)
        return warm

    def _notes(self):
        """What the user must know about this flow besides the error."""
        notes = []
        if self._growth is not None and self._growth[0] > 0.02:
            _, swing = self._growth
            swings, leans = self._shaky_words
            if swing > 0.05:
                period = 2 * math.pi / swing * self._width / self._speed
                notes.append(text(swings, period=f"{period:.2g}"))
            else:
                notes.append(text(leans))
        if self.reynolds > _TURBULENT:
            notes.append(text("turbulent", value=f"{self.reynolds:.3g}"))
        if len(self._sharp_places):
            notes.append(text("sharp_pressure", count=len(self._sharp_places), place=self.geometry.place(self._sharpest),
                              total=len(self._sharp_places) + len(self._pressure_places)))
        return notes + super()._notes()

    def _near_edges(self, places):
        """Which places are next to an edge that sticks into the fluid, or to a jump of the speed."""
        shape, sharp = self.geometry, []
        ends = shape.nodes[shape.faces]
        length = mesh.face_sizes(shape.nodes, shape.faces)
        beside = {}
        for edge, face in enumerate(shape.faces.tolist()):
            for node in face:
                beside.setdefault(node, []).append(edge)
        row = np.full(len(shape.faces), -1)
        row[self._held] = np.arange(len(self._held))
        for node, edges in beside.items():
            if len(edges) != 2:
                continue
            a, b = edges
            away = ends[b].sum(0) - 2 * shape.nodes[node]  # along the second edge
            turn = math.acos(np.clip(shape.normals[a] @ shape.normals[b], -1, 1))
            sticks_out = away @ shape.normals[a] < 0
            speeds = [self._edge_values[1, row[edge]] if row[edge] >= 0 else None for edge in edges]
            jump = all(speed is not None for speed in speeds) and np.linalg.norm(speeds[0] - speeds[1]) > 0.5 * self._speed
            if turn > math.pi / 6 and not sticks_out or jump:
                sharp.append((*shape.nodes[node], length[edges].max()))
        if not sharp:
            return np.zeros(len(places), bool)
        sharp = np.array(sharp)
        return (np.linalg.norm(places[:, None] - sharp[:, :2], axis=2) < 3 * sharp[:, 2]).any(1)

    def _pressure_error(self, found, exact):
        """How far the pressure is off, compared with how much it changes from place to place."""
        found, exact = found[self._pressure_places], exact[self._pressure_places]
        # Between two sliding plates, for example, it does not change at all.
        spread = max(exact.std(), _LEVEL * self._force)
        return float(np.sqrt(np.mean((found - exact) ** 2)) / spread)

    def _heat_problem(self, velocity):
        problem = self._heat_type(self._heat_shape(), self._heat, conductivity=self.conductivity, velocity=velocity,
                                  density=self.density, heat_capacity=self.heat_capacity)
        problem._quick = self._speed * self._width * self.density * self.heat_capacity / self.conductivity > QUICK
        return problem

    def _heat_shape(self):
        """The shape for the heat: a wall with a given temperature keeps it up to its end.

        The point in the corner between that wall and an outlet can be in the group of the outlet.
        """
        shape = self._shape
        if shape.dimensions == 3:
            return shape
        groups = {name: list(members) for name, members in shape.groups.items()}
        for edge, wall in zip(self._held.tolist(), self._owners_held):
            if self._heat[wall] is None or isinstance(self._heat[wall], Flux):
                continue
            for outlet in self._outlets:
                shared = set(groups[outlet]) & set(shape.faces[edge].tolist())
                if isinstance(self._heat[outlet], Flux) and shared and len(groups[outlet]) > 1:
                    groups[outlet] = [node for node in groups[outlet] if node not in shared]
                    groups[wall] = groups[wall] + sorted(shared - set(groups[wall]))
        shape = copy.copy(shape)
        shape.groups = groups
        return shape

    def _prepare(self):
        """What a solid shape needs besides."""

    def _sort_conditions(self, boundary):
        """Split the conditions of each group into those for motion and those for heat."""
        shape = self._shape
        possible = [key for key in _MOTION + _HEAT if key != "velocity_z" or shape.dimensions == 3]
        for name, given in boundary.items():
            if name not in shape.groups:
                fail("unknown_group", group=name, groups=", ".join(shape.groups))
            if not isinstance(given, dict) or not set(given) <= set(possible):
                fail("flow_condition", group=name, known=", ".join(possible))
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
        self._owners_held = [names[index] for index in owner[self._held]]
        self._outlets = [name for name in names if "outlet" in motion[name]]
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
        axes = self._variables
        if "speed" in moves:
            speed = field(f"{name}: speed", moves["speed"], axes)
            return lambda places, normals: -self._given(name, speed, places)[:, None] * normals
        both = [field(f"{name}: {key}", moves.get(key, 0), axes) for key in ("velocity_x", "velocity_y")]
        return lambda places, normals: np.stack([self._given(name, part, places) for part in both], axis=1)

    @property
    def _variables(self):
        """What a formula for the outline may contain."""
        return self.geometry.axes

    def _given(self, name, function, places):
        return _values(name, function, places)

    def _to_unit(self, *place):
        return [(part - start) / extent for part, start, extent in zip(place, self._origin, self._extent)]

    def _answer(self, network, *place):
        now, slope_x, slope_y = network.with_derivatives(*self._to_unit(*place))[:3]
        u = slope_y[:, 0] * self._speed * self._width / self._extent[1]
        v = -slope_x[:, 0] * self._speed * self._width / self._extent[0]
        return u, v, now[:, 1] * self._pressure

    def _begin(self, network):
        begin_flat(network, self.geometry)
        self._network = network  # the points are drawn again while it learns

    def _shear(self):
        """How much the speed changes across each cell of the shape, as the network sees it now."""
        shape = self.geometry
        with torch.no_grad():
            places = self._to_unit(*_tensor(shape.nodes[shape.cells].mean(1).T))
            bends = self._network.with_second_derivatives(*places)[1][2:, :, 0].cpu().numpy()
        x, y = 1 / self._extent
        turns = np.stack([bends[0] * x * x, bends[1] * x * y, bends[1] * x * y, bends[2] * y * y])
        return np.linalg.norm(turns, axis=0) * mesh.measures(shape.nodes, shape.cells)

    def _between(self):
        """Further places on the outline for the cells."""
        return ()

    def _passed(self):
        """How much fluid has crossed the outline before each place where the motion is given.

        The stream function must grow by exactly that much along each piece of the
        outline between two openings, or around an obstacle. Returns the number of the
        piece, and the amount, for each place.
        """
        shape = self.geometry
        ends = shape.nodes[shape.faces[self._held]]
        normals = shape.normals[self._held]
        along = ends[:, 1] - ends[:, 0]
        # Positive when the edge runs with the outline: the inside is on its left.
        length = along[:, 1] * normals[:, 0] - along[:, 0] * normals[:, 1]
        start, middle, end = np.einsum("kei,ei->ke", self._edge_values, normals) * length
        s = _ON_EDGE[:, None]
        steps = (2 * start - 4 * middle + 2 * end) * s**3 / 3 + (4 * middle - 3 * start - end) * s**2 / 2 + start * s
        whole = (start + 4 * middle + end) / 6
        nodes, edges = np.unique(shape.faces[self._held], return_inverse=True)
        edges = edges.reshape(-1, 2)
        beside = [[] for _ in nodes]
        for number, (a, b) in enumerate(edges.tolist()):
            beside[a].append((b, whole[number]))
            beside[b].append((a, -whole[number]))
        piece, amount = np.full(len(nodes), -1), np.zeros(len(nodes))
        for first in range(len(nodes)):
            if piece[first] >= 0:
                continue
            piece[first], waiting = first, [first]
            while waiting:
                here = waiting.pop()
                for there, more in beside[here]:
                    if piece[there] < 0:
                        piece[there], amount[there] = first, amount[here] + more
                        waiting.append(there)
        chain = np.unique(piece[edges[:, 0]], return_inverse=True)[1].ravel()
        passed = amount[edges[:, 0]] + steps
        return np.repeat(chain[None], len(_ON_EDGE), 0).T.ravel(), _tensor(passed.T.ravel()) / (self._speed * self._width)

    def _make_residual(self, *unit, outline_weight, equation_weight, passes_weight, outlet_weight, placing):
        shape, width = self.geometry, self._width
        placing.lean(self._shear(), LEAN)
        cells = Cells(shape, placing.spread(*unit), self._between())
        spots = torch.stack(self._to_unit(*_tensor(cells.places.T)))
        self._cells, self._spots = cells, spots

        ends = shape.nodes[shape.faces]
        places = ends[:, None, 0] * (1 - _ON_EDGE)[:, None] + ends[:, None, 1] * _ON_EDGE[:, None]
        held = self._to_unit(*_tensor(places[self._held].reshape(-1, 2).T))
        wanted = _tensor(np.einsum("kei,kq->eqi", self._edge_values, _PARABOLA).reshape(-1, 2)).T / self._speed

        # Everything is measured in the usual speed, width and force.
        inertia = self.density * self._speed**2 / self._force
        friction = self.viscosity * self._speed / self._width / self._force
        press = self._pressure / self._force
        x, y = (width / self._extent).tolist()
        scales = _tensor([x, y, x * x, x * y, y * y])[:, None, None]

        def ask(network, places):
            now, s = network.with_second_derivatives(*places)
            return now, (s * scales)[..., 0]

        strength = equation_weight * _BALANCE / math.sqrt(friction) * (1 + self.reynolds / _FAST)

        def forces(network, share, piece):
            """What pushes and drags through each cell: along x, across, along y."""
            cut = balance.cuts[piece]
            now, s = ask(network, spots[:, AT_ONCE * cut[0] : AT_ONCE * (cut[-1] + 1)])
            u, v, push, heavy = s[1], -s[0], press * now[:, 1], inertia * share
            return torch.stack([
                2 * friction * s[3] - push - heavy * u * u, friction * (s[4] - s[2]) - heavy * u * v,
                -2 * friction * s[3] - push - heavy * v * v,
            ]).unflatten(1, (-1, AT_ONCE)).mean(2)

        passing, leaving = _PASSES * outline_weight * passes_weight, outline_weight * outlet_weight

        def moves(network, share, piece):
            _, s = ask(network, held)
            return outline_weight * (torch.stack([s[1], -s[0]]) - wanted) / math.sqrt(wanted.shape[1])

        balance = Balance(forces, "forces", cells, np.arange(cells.border + cells.between), width, strength, ((0, 1), (1, 2)))
        chain, passed = self._passed()

        def passes(network, share, piece):
            """How much fluid gets through the outline between two places of it."""
            now, _ = ask(network, held)
            return passing * (now[:, 0] - passed)[None] / math.sqrt(len(passed))

        parts = [balance, Part(moves, "outline", outline_weight), Alike(passes, chain, "passes", passing)]
        if len(self._open):
            free = self._to_unit(*_tensor(places[self._open].reshape(-1, 2).T))
            normal = _tensor(np.repeat(shape.normals[self._open], len(_ON_EDGE), axis=0).T)

            def leaves(network, share, piece):
                """Where the fluid leaves, nothing pushes or drags it from outside."""
                now, s = ask(network, free)
                drag = torch.stack([s[3] * normal[0] + s[4] * normal[1], -s[2] * normal[0] - s[3] * normal[1]])
                return leaving * (friction * drag - press * now[:, 1] * normal) / math.sqrt(normal.numel())

            parts.append(Part(leaves, "leaves", leaving))
        else:
            parts.append(Part(lambda network, share, piece: press * ask(network, spots[:, :1])[0][:, 1][None]))
        return parts

    def _same_flow(self, network, reference):
        """If more than one steady flow is possible: the one that the network has found."""
        return reference

    def _classical(self, nodes, cells, middle, count, held, guess, usual):
        """The classical solver on these cells: see fluid.solve_flow."""
        return solve_flow(nodes, cells, middle, count, self.viscosity, self.density, held, self._closed, guess, usual)

    def _not_found(self, reached):
        fail("not_steady_above" if reached else "not_steady", value=f"{self.reynolds:.3g}",
             found=f"{self.reynolds * reached:.2g}", speed=f"{self._speed * reached:.2g}",
             viscosity=f"{self.viscosity / max(reached, 1e-9):.2g}")

    def _reference(self):
        """Classical answer: velocity at nodes and side middles, pressure at nodes that are in use.

        At a sharp edge the exact pressure grows without limit, so the numbers there
        depend on the size of the cells alone. Such places are found by solving on
        two sizes of cells and are left out of the comparison of the pressure.
        """
        nodes, cells = self.geometry.nodes, self.geometry.cells
        faces, values = self.geometry.faces[self._held], self._edge_values
        self._growth = None  # of a small disturbance, in the usual speed and width
        coarse, loose = None, np.empty(0, int)
        while True:
            count = len(nodes)
            pairs, middle = mesh.middles(cells, count)
            every = np.vstack([nodes, nodes[pairs].mean(1)])
            numbers = {pair: count + i for i, pair in enumerate(map(tuple, pairs.tolist()))}
            between = np.array([numbers[min(i, j), max(i, j)] for i, j in faces.tolist()])
            held = {}
            for spots, given in zip((faces[:, 0], between, faces[:, 1]), values):
                held.update(zip(spots.tolist(), map(tuple, given.tolist())))
            guess = None
            if coarse is not None:
                guess = np.vstack([coarse, coarse[pairs].mean(1)])
            velocity, pressure, reached, growth = self._classical(
                nodes, cells, middle, len(every), held, guess, self._speed / self._width if coarse is None else None)
            if growth is not None:
                self._growth = growth[0] * self._width / self._speed, growth[1] * self._width / self._speed
            if reached < 1:
                self._not_found(0 if coarse is not None else reached)
            if coarse is not None:
                change = velocity[: len(coarse)] - coarse
                size = max(np.sqrt((velocity**2).sum(1).mean()), self._least * self._speed)
                self._reference_doubt = float(np.sqrt((change**2).sum(1).mean()) / size / 3)
                if self._closed:
                    pressure = pressure - (pressure[old] - rough[old]).mean()
                spread = max(pressure[old].std(), _LEVEL * self._force)
                moved = np.abs(pressure[old] - rough[old]) / spread
                off = (moved > _LOOSE) & self._near_edges(nodes[old])
                loose = old[off]
                sharpest = nodes[old[np.argmax(moved * off)]]
                self._reference_doubt = max(self._reference_doubt, float(np.sqrt(np.mean(moved[~off] ** 2))) / 2)
                between = np.isin(joined, loose).any(1)  # new nodes next to such places
                loose = np.concatenate([loose, len(coarse_nodes) + np.flatnonzero(between)])
                break
            self._reference_doubt = 0.0
            if len(cells) * 4 > 16000:
                break
            coarse, rough, joined, coarse_nodes, old = velocity, pressure, pairs, nodes, np.unique(cells)
            start, half, end = values
            values = np.concatenate([
                np.stack([start, (3 * start + 6 * half - end) / 8, half]),
                np.stack([half, (3 * end + 6 * half - start) / 8, end]),
            ], axis=1)
            faces = np.concatenate([np.stack([faces[:, 0], between], 1), np.stack([between, faces[:, 1]], 1)])
            nodes, cells, _ = mesh.refine(nodes, cells)
        self._used = used = np.unique(cells)
        self._pressure_places = np.setdiff1d(used, loose)
        sharp = np.intersect1d(used, loose)
        self._sharp_places = nodes[sharp]
        if len(sharp):
            self._sharpest = sharpest
        return velocity, pressure, every, count, used


def _part_of(flow, axis, *place):
    return at_home(lambda *place: flow(*place)[axis], *place)


def _values(name, function, places):
    return require_finite(name, function(*_tensor(places.T))).numpy()


def _tensor(array):
    return torch.tensor(np.asarray(array), dtype=DTYPE)

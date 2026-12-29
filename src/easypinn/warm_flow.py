"""WarmFlow: a flow that heat itself keeps moving, because warm fluid is lighter and rises.

One network finds the flow, the pressure and the temperature together, since each depends on the others.
"""

import math
from dataclasses import replace
from functools import partial

import numpy as np
import torch

from . import mesh
from .balance import Balance, Part
from .fluid import _PAIRS
from .flow import _ON_EDGE, FlowShape, _part_of, _tensor
from .messages import fail, text
from .result import relative_error
from .shape import CARRIED_OUTLINE
from .shape import _BALANCE as _HEAT_BALANCE
from .training import hold
from .warm_fluid import STRAIGHT, WarmFluid, lean

_STRONG = 5e4  # Rayleigh number from which training takes longer
_DIFFERENT = 0.1  # with a larger miss the network may have found another flow than the check
_CALM = 1000.0  # Rayleigh number up to which the flow is slow and hardly changes the temperature


def _on_edges(ends):
    """Three places on each edge, as in flow.py."""
    return (ends[:, None, 0] * (1 - _ON_EDGE)[:, None] + ends[:, None, 1] * _ON_EDGE[:, None]).reshape(-1, 2)


class WarmFlow(FlowShape):
    """FlowShape with `expansion`: how much of its density the fluid loses per degree (Boussinesq approximation)."""

    _hints = ("hint_cooler",)
    _networks = ("flow",)
    _shaky_words = "swings_warm", "leans_warm"
    _seen = None  # the trained network, when the check has to look for the flow that it has found
    _other_flow = _still = False
    _least = 0.1
    _alone = False  # whether the flow is looked at without the temperature
    _outputs = 3  # of the network: stream function, pressure and temperature
    _longer = 1.5, 2.5  # how many times more steps than without heat, for weak and strong heating
    _link = (0, 1, 3), (1, 2, 4)  # rows of the forces for each axis, the last one is the lift

    def _read_settings(self, quality, network_settings):
        settings, extra = super()._read_settings(quality, network_settings)
        # Flow and temperature depend on each other, and at strong heating thin warm layers appear.
        if "newton_steps" not in network_settings:
            settings = replace(settings, newton_steps=round(self._longer[int(self.rayleigh > _STRONG)] * settings.newton_steps))
        return settings, extra

    def _usual_speed(self):
        """Roughly how fast the warm fluid rises, unless something else moves it faster."""
        self._warm = warm = self._heat_type(self._heat_shape(), self._heat, conductivity=self.conductivity, velocity=(0,) * self.geometry.dimensions,
                                            density=self.density, heat_capacity=self.heat_capacity, **self._times())
        width = self.geometry.dimensions * mesh.measures(self._shape.nodes, self._shape.cells).sum() / mesh.face_sizes(self._shape.nodes, self._shape.faces).sum()
        height, spread = self._extent[-1], self.conductivity / (self.density * self.heat_capacity)
        self._lift = self.density * self.gravity * self.expansion  # force per volume of one degree
        fall = self.gravity * self.expansion * warm._scale
        thick = self.viscosity / self.density
        self.rayleigh = fall * height**3 / (thick * spread)
        free = 0.26 * math.sqrt(fall * height / max(thick / spread, 1.0))
        slow = fall * width**2 / thick / 68
        if len(self._open):  # the fluid passes through instead of turning in circles
            free, slow = 2 * free, 8 * slow
        given = super()._usual_speed()
        # The temperature at which the fluid neither rises nor sinks: that of the fluid which enters, else the middle one.
        faces = self._shape.faces
        self._rest = self.outside_temperature
        if self._rest is None and not len(self._open):
            self._rest = warm._middle
        if self._rest is None:
            through = np.einsum("kei,ei->ke", self._edge_values, self._shape.normals[self._held]).mean(0) < 0
            for edges in (self._held[through], self._open):
                known = [warm._fixed[node] for face in faces[edges].tolist() if all(node in warm._fixed for node in face) for node in face]
                if known and self._rest is None:
                    self._rest = float(np.mean(known))
            if self._rest is None:
                if self.expansion:
                    fail("no_outside_temperature")
                self._rest = warm._middle
        # Openings where the temperature of the leaving fluid is not given.
        self._free_heat = np.array([edge for edge in self._open if not all(node in warm._fixed for node in faces[edge])], int)
        return math.hypot(given, 1 / (1 / free + 1 / slow)) if fall else given

    def _times(self):
        """What the temperature needs to know about time."""
        return {}

    def _prepare(self):
        self._pressure = max(self._pressure, self._lift * self._warm._scale * self._extent[-1] / 4)

    def _between(self):
        return self._warm._between()

    def _make_residual(self, *unit, outline_weight, equation_weight, passes_weight, outlet_weight, placing):
        parts = super()._make_residual(*unit, outline_weight=outline_weight, equation_weight=equation_weight,
                                       passes_weight=passes_weight, outlet_weight=outlet_weight, placing=placing)
        if self._alone:
            return parts
        cells, spots, axes, at_once = self._cells, self._spots, self.geometry.dimensions, self._cells.at_once
        warm, width = self._warm, self._width
        places = _tensor(cells.places.T)
        known, slopes = torch.zeros_like(places[0]), torch.zeros_like(places)
        if warm._jumps or warm._ramps:
            known, slopes = warm._sharp(*places)
            slopes = torch.stack(slopes) * width / warm._scale
        lift = self._lift * width / self._force
        above = (known + warm._middle - self._rest) * lift
        drift = self._speed * width * self.density * self.heat_capacity / self.conductivity
        ratio = (width / self._extent).tolist()

        def ask(network, piece):
            cut = balance.cuts[piece]
            at = slice(at_once * cut[0], at_once * (cut[-1] + 1))
            now, d = network.with_second_derivatives(*spots[:, at])
            return at, now, d

        plain, kept = parts[0].compute, {}

        def forces(network, share, piece):
            """The forces as without heat, and the lift, with a minus."""
            at, now, d = ask(network, piece)
            pushed = plain(_Told(now, d), share, piece)
            # In 3D the forces must not bend the temperature: it then learns from its own equation alone, and much sooner.
            felt = hold(kept, piece, now[:, -1]) if axes == 3 else now[:, -1]
            up = share * (above[at] + lift * warm._scale * felt)
            up = up.unflatten(0, (-1, at_once)).mean(1)
            aside = [-part * lean(share) * up for part in (1, 0.6)[: axes - 1]]
            return torch.cat([pushed, torch.stack([*aside, -up])])

        def heat(network, share, piece):
            at, _, d = ask(network, piece)
            along = [d[k, :, -1] * ratio[k] + slopes[k, at] for k in range(axes)]
            lost = share * drift * sum(speed * slope for speed, slope in zip(self._speeds(d), along))
            return torch.stack([*along, lost]).unflatten(1, (-1, at_once)).mean(2)

        strength = parts[0].strength
        balance = Balance(forces, "forces", cells, np.arange(cells.border + cells.between), width, strength, self._link, True)
        with torch.no_grad():
            _, d = self._network.with_second_derivatives(*spots)
            carried = torch.stack(self._speeds(d)) * drift
        load = np.zeros(len(cells.nodes))
        shape = self.geometry
        for faces, flux in warm._fluxes:
            enters = flux * width**2 / warm._scale * mesh.face_sizes(shape.nodes, faces) / axes
            np.add.at(load, cells.numbers[faces], -enters[:, None])
        held = cells.numbers[np.fromiter(warm._fixed, int)]
        held = np.concatenate([held[held >= 0], cells.border + np.arange(len(self._between()))])
        # Where fluid may come in through an opening, heat is asked for place by place. A flow that is driven
        # should only leave there: the balance alone then says that the heat goes along with it.
        asked = self._free_heat if self.expansion else self._free_heat[:0]
        held = np.concatenate([held, cells.numbers[shape.faces[asked]].ravel()])
        warmth = Balance(heat, "equation", cells, held, width, _HEAT_BALANCE * equation_weight, (tuple(range(axes + 1)),), True, load,
                         carried.unflatten(1, (-1, at_once)).mean(2).cpu().numpy())

        there, wanted = warm._held_places()
        fixed = self._to_unit(*_tensor(there.T))
        if warm._jumps or warm._ramps:
            wanted = wanted - warm._sharp(*_tensor(there.T))[0].cpu().numpy()
        wanted = (_tensor(wanted) - warm._middle) / warm._scale
        weight = CARRIED_OUTLINE * outline_weight / self._extra_settings["outline_weight"]

        def given(network, share, piece):
            return weight * (network.with_second_derivatives(*fixed)[0][:, -1] - wanted)[None] / math.sqrt(len(wanted))

        parts = [balance, *parts[1:], warmth, Part(given, "warmth", weight)]
        if not len(self._open):
            return parts

        inertia = self.density * self._speed**2 / self._force
        pushes, there = parts[3], self._open_places(self._open)
        outward, leaving = _tensor(np.repeat(shape.normals[self._open], 3, axis=0).T), parts[3].strength
        counts = self._open_counts()

        def comes_in(d, outward):
            """Velocity, and how fast the fluid comes in, as a negative number."""
            flow = torch.stack(self._speeds(d))
            return flow, (flow * outward).sum(0).clamp(max=0)

        def leaves(network, share, piece):
            """Nothing pushes from outside, but the speed of the fluid that comes in costs pressure."""
            now, d = network.with_second_derivatives(*there)
            flow, comes = comes_in(d, outward)
            straight = (flow * outward).sum(0) * outward
            held_back = share * inertia * comes * (straight / 2 + STRAIGHT * (flow - straight))
            miss = pushes.compute(_Told(now, d), share, piece) - leaving * held_back * counts
            # Along the opening the resistance is large: divided by it, so that it does not drown the rest.
            across = (miss * outward).sum(0) * outward
            return across + (miss - across) / (1 + STRAIGHT * share * inertia * comes.detach().abs())

        parts[3] = Part(leaves, "leaves", leaving)
        if len(asked):
            # The walls beside an opening are asked too, because the points in the corners have no balance.
            corners, given_there = set(shape.faces[asked].ravel().tolist()), {tuple(sorted(face)) for faces in warm._group_faces for face in faces.tolist()}
            beside = [k for k in np.setdiff1d(np.arange(len(shape.faces)), self._open).tolist()
                      if corners & set(shape.faces[k].tolist()) and tuple(sorted(shape.faces[k].tolist())) not in given_there]
            fluxes = {tuple(sorted(face)): flux for faces, values in warm._fluxes for face, flux in zip(faces.tolist(), np.asarray(values).tolist())}
            beside = np.array(beside, int)
            asks = np.concatenate([asked, beside])
            through = np.array([0.0] * len(asked) + [fluxes.get(tuple(sorted(shape.faces[k].tolist())), 0.0) for k in beside])
            through = _tensor(np.repeat(through, 3)) * width / warm._scale
            spots_there = self._open_places(asks)
            normal = _tensor(np.repeat(shape.normals[asks], 3, axis=0).T)
            ends = shape.nodes[shape.faces[asks]]
            sharp = [torch.zeros_like(normal[0]), torch.zeros_like(normal)]
            if warm._jumps or warm._ramps:
                value, slope = warm._sharp(*_tensor(self._on_faces(ends).T))
                sharp = [value / warm._scale, torch.stack(slope) * width / warm._scale]
            outside = (self._rest - warm._middle) / warm._scale

            def brings(network, share, piece):
                """Fluid that leaves keeps its temperature, fluid that comes in has the one outside."""
                now, d = network.with_second_derivatives(*spots_there)
                _, comes = comes_in(d, normal)
                across = sum((d[k, :, -1] * ratio[k] + sharp[1][k]) * normal[k] for k in range(axes))
                # Divided by the larger of both, so that neither drowns the other.
                miss = across - share * (through + drift * comes * (now[:, -1] + sharp[0] - outside))
                return leaving * miss[None] / math.sqrt(normal.shape[1]) / (1 + share * drift * comes.detach().abs())

            parts.append(Part(brings, "leaves_warm", leaving))
        return parts

    def _speeds(self, slopes):
        """The velocity in the usual speed, from the derivatives of what the network says."""
        across, up = (self._width / self._extent).tolist()
        return [slopes[1, :, 0] * up, -slopes[0, :, 0] * across]

    def _open_counts(self):
        """How much each place on an opening counts."""
        return 1 / math.sqrt(2 * len(_ON_EDGE) * len(self._open))

    _on_faces = staticmethod(_on_edges)

    def _open_places(self, edges):
        return self._to_unit(*_tensor(self._on_faces(self.geometry.nodes[self.geometry.faces[edges]]).T))

    def _shear(self):
        """Where the speed or the temperature changes much, as the network sees it now."""
        shape, warm = self.geometry, self._warm
        if self._alone:
            return super()._shear()
        places = _tensor(shape.nodes[shape.cells].mean(1).T)
        with torch.no_grad():
            slopes = self._network.with_second_derivatives(*self._to_unit(*places))[1][: len(places), :, -1]
            slopes = slopes / _tensor(self._extent)[:, None]
            if warm._jumps or warm._ramps:
                slopes = slopes + torch.stack(warm._sharp(*places)[1]) / warm._scale
        warmth = slopes.norm(dim=0).cpu().numpy() * mesh.measures(shape.nodes, shape.cells)
        speed = super()._shear()
        return speed / max(speed.sum(), 1e-300) + warmth / max(warmth.sum(), 1e-300)

    def _temperature(self, network, *place):
        warm = self._warm
        smooth = warm._middle + warm._scale * network(*self._to_unit(*place))[:, -1]
        return smooth + warm._sharp(*place)[0] if warm._jumps or warm._ramps else smooth

    def _heat_result(self, network, flow, nodes, velocity, corners, quality, seed, settings):
        """The temperature is already known; only compare it."""
        warm = self._heat_type(self._heat_shape(), self._heat, conductivity=self.conductivity, density=self.density, heat_capacity=self.heat_capacity,
                               velocity=tuple(partial(_part_of, flow, axis) for axis in range(self.geometry.dimensions)))

        def function(*place):
            return self._temperature(network, *place)

        real = np.setdiff1d(self._used, warm._torn)
        with torch.no_grad():
            found = function(*_tensor(nodes[real].T)).numpy()
        result = warm._result_type(warm, function, relative_error(found, self._reference_temperature[real]))
        result.history = {}
        return result

    def _same_flow(self, network, reference):
        """Fluid heated from below can turn one way or the other, and both are right.

        So when the answers differ, the classical solver starts once more, from the network's
        flow. It still solves the equations by itself: if the network is wrong, it goes elsewhere.
        """
        velocity, _, nodes, corners, used = reference
        real = np.concatenate([used, np.arange(corners, len(nodes))])
        with torch.no_grad():
            found = torch.stack(self._answer(network, *_tensor(nodes[real].T))[: nodes.shape[1]]).numpy().T
        self._other_flow = False
        if self._still and np.sqrt((found**2).sum(1).mean()) < self._least * self._speed or relative_error(found, velocity[real]) < _DIFFERENT:
            return reference
        kept = self._growth, self._reference_doubt, self._reference_temperature, self._pressure_places, self._sharp_places
        self._seen = network
        try:
            other = self._reference()
        finally:
            self._seen = None
        if relative_error(other[0][real], velocity[real]) > _DIFFERENT and (self._growth is None or self._growth[0] < 0.02):
            self._other_flow = True
            return other
        self._growth, self._reference_doubt, self._reference_temperature, self._pressure_places, self._sharp_places = kept
        return reference

    def _number_words(self):
        return text("rayleigh", value=f"{self.rayleigh:.3g}")

    def _notes(self):
        return ([text("other_flow")] if self._other_flow else []) + ([text("still")] if self._still else []) + super()._notes()

    def _classical(self, nodes, cells, middle, count, held, guess, usual):
        shape, warm = self.geometry, self._warm
        if guess is None:
            self._level = dict(warm._fixed), [dict(group) for group in warm._value_groups], warm._group_faces, warm._fluxes, shape.faces[self._open]
            self._open_normals = shape.normals[self._open]
        fixed, groups, group_faces, fluxes, open_faces = self._level
        full = np.concatenate([cells, middle], 1)
        numbers = {}
        for k, (i, j) in enumerate(_PAIRS):
            ends = np.sort(cells[:, [i, j]], axis=1)
            numbers.update(zip(map(tuple, ends.tolist()), middle[:, k].tolist()))
        fixed = dict(fixed)
        for group, faces in zip(groups, group_faces):
            for i, j in np.sort(faces, axis=1).tolist() if len(faces) else ():
                group[numbers[i, j]] = (group[i] + group[j]) / 2
                fixed.setdefault(numbers[i, j], group[numbers[i, j]])
        enters = np.zeros(count)
        for faces, flux in fluxes:
            through = flux * self.conductivity * mesh.face_sizes(nodes, faces)
            np.add.at(enters, faces, through[:, None] / 6)
            np.add.at(enters, [numbers[i, j] for i, j in np.sort(faces, axis=1).tolist()], through * 4 / 6)
        open_edges = np.array([[i, j, numbers[min(i, j), max(i, j)]] for i, j in open_faces.tolist()], int).reshape(-1, 3)
        # Measured in the usual width, speed and temperature, so that no number is extremely large or small.
        width, speed, degree, shift = self._width, self._speed, warm._scale, warm._middle
        push, carries = self.density * speed**2, self.density * self.heat_capacity * speed * width
        solver = WarmFluid(
            nodes / width, cells, middle, count, self.viscosity / (self.density * speed * width), 1.0, self.conductivity / carries, 1.0,
            (0.0, self._lift * degree * width / push), (self._rest - shift) / degree,
            {number: (u / speed, v / speed) for number, (u, v) in held.items()},
            {number: (value - shift) / degree for number, value in fixed.items()},
            enters / (carries * degree), self._closed, (open_edges, self._open_normals))
        found, answer = False, None
        self._still = False
        if guess is not None:
            velocity, temperature = guess, self._reference_temperature
            pairs = np.empty((count - len(nodes), 2), int)
            for (i, j), number in numbers.items():
                pairs[number - len(nodes)] = i, j
            temperature = (np.concatenate([temperature, temperature[pairs].mean(1)]) - shift) / degree
            start = np.concatenate([velocity.T.ravel() / speed, temperature, np.zeros(len(nodes))])
            answer, found = solver.settle(start, 1.0)
            reached = 1.0
        elif self._seen is not None:
            places = np.zeros((count, 2))
            places[: len(nodes)] = nodes
            for k, (i, j) in enumerate(_PAIRS):
                places[middle[:, k]] = (nodes[cells[:, i]] + nodes[cells[:, j]]) / 2
            with torch.no_grad():
                u, v, pressure = self._answer(self._seen, *_tensor(places.T))
                start = torch.cat([u / speed, v / speed, (self._temperature(self._seen, *_tensor(places.T)) - shift) / degree, pressure[: len(nodes)] / push]).numpy()
            answer, found = solver.settle(start, 1.0)
            reached = 1.0
        if not found:
            answer, reached = solver.find(min(1.0, _CALM / self.rayleigh))
        growth = solver.growth(answer, 1.0) if usual and reached == 1 else None
        if growth and growth[0] > 0.01:
            # It could stay like this only if nothing ever disturbed it.
            other, found = solver.disturb(answer, 1 / growth[0])
            if found:
                answer, growth = other, solver.growth(other, 1.0)
        velocity, temperature, pressure = solver.parts(answer)
        velocity, pressure, self._reference_temperature = velocity * speed, pressure * push, shift + degree * temperature
        self._still = np.sqrt((velocity**2).sum(1).mean()) < self._least * speed
        growth = growth and tuple(rate * speed / width for rate in growth)
        self._level = fixed, groups, [mesh.refine_faces(faces, numbers) if len(faces) else faces for faces in group_faces], [
            (mesh.refine_faces(faces, numbers), np.repeat(flux, 2)) for faces, flux in fluxes], (
            np.concatenate([np.stack([open_edges[:, 0], open_edges[:, 2]], 1), np.stack([open_edges[:, 2], open_edges[:, 1]], 1)]))
        self._open_normals = np.concatenate([self._open_normals] * 2)
        return velocity, pressure, reached, growth

    def _not_found(self, reached):
        fail("not_steady_warm", value=f"{self.rayleigh:.2g}", found=f"{self.rayleigh * reached:.2g}")


class _Told:
    """Answers like a network that has already been asked at the same places."""

    def __init__(self, now, slopes):
        self._now, self._slopes = now, slopes

    def with_second_derivatives(self, *_):
        return self._now, self._slopes

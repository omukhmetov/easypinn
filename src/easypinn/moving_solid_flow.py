"""MovingSolidFlow: how the flow in a solid shape starts and changes with time, stage by stage as in moving_flow.py."""

import math

import numpy as np
import torch
from scipy.sparse import coo_matrix

from . import mesh
from .balance import Balance, Cells, Part
from .begin import LEAN
from .flow import _tensor
from .inputs import DTYPE
from .messages import fail
from .moving_flow import _CHECKED, MovingFlow, MovingWarmFlow
from .moving_solid_fluid import MovingSolidFluid
from .shape import _BALANCE, CARRIED_OUTLINE
from .solid_flow import _PAIRS, SolidFlow, _quarters
from .training import MOVING_SOLID_FLOW_QUALITY

_REFINED = 60000  # most cells for the finer of the two classical answers
_STREAMS = "stream_x", "stream_y", "stream_z"


class MovingSolidFlow(MovingFlow, SolidFlow):
    """What a FlowShape with a solid shape becomes when it is given `time`."""

    _quality = MOVING_SOLID_FLOW_QUALITY
    _finds = ((*_STREAMS, "pressure"),)
    _keeps = _STREAMS
    _moments = 3
    _order = *_STREAMS, "pressure", "temperature"

    def _with_storage(self, balance):
        """The balance of forces with what speeds the fluid up."""
        if balance.name != "forces":
            return balance
        start, end = self._stage
        ratio = (self._width / self._extent).tolist()
        heavy = self.density * self._speed * self._width / (self._force * (end - start))
        cells, plain = self._cells, balance.compute

        def forces(network, share, piece):
            pushed = plain(network, share, piece)
            streams = network.faster
            speeds = [streams[c][b] * ratio[b] - streams[b][c] * ratio[c] for b, c in ((1, 2), (2, 0), (0, 1))]
            means, tilts = cells.kept(heavy * torch.stack(speeds))
            return torch.cat([pushed, means, tilts])

        return balance.with_storage(forces, (6, 7, 8), self.density * self._width**2 / (self.viscosity * (end - start)), 0.0)

    def _first_state(self, places):
        return {name: torch.zeros(10, len(places[0]), dtype=DTYPE) for name in _STREAMS}

    def _told(self, network, places, moment, place):
        found = []
        for part in zip(*(axis.split(20000) for axis in places)):
            velocity, _, pressure = self._ask(network, part)
            found.append(torch.stack([*(each * self._speed for each in velocity), pressure * self._pressure]))
        return list(torch.cat(found, 1))

    def reference(self, steps=20, moments=None, levels=2):
        """Classical answers on two sizes of cells: velocity at nodes and side middles, pressure at nodes."""
        shape = self._shape
        nodes, cells = shape.nodes, shape.cells
        faces, unit, out, chain = np.sort(shape.faces[self._held], axis=1), self._width / self._speed, [], []
        while True:
            count = len(nodes)
            pairs, middle = mesh.middles(cells, count)
            every = np.vstack([nodes, nodes[pairs].mean(1)])
            numbers = {pair: count + i for i, pair in enumerate(map(tuple, pairs.tolist()))}
            between = np.array([[numbers[f[i], f[j]] for i, j in _PAIRS] for f in faces.tolist()])
            held, first = np.unique(np.concatenate([faces, between], 1), return_index=True)

            def held_at(moment, first=first, chain=tuple(chain)):
                values = self._outline_at(moment * unit).transpose(1, 0, 2)
                for corners, middles in chain:
                    values = _quarters(corners, middles, values)[1]
                return values.reshape(-1, 3)[first] / self._speed

            heat = self._reference_heat(len(out), nodes, None, cells, len(every), numbers)[0]
            fluid = MovingSolidFluid(nodes / self._width, cells, middle, len(every), 1 / self.reynolds, held, held_at, self._closed, heat)
            ramp, marks, finer = self.starts_in / unit, np.array(self._changes_at()) / unit, 2 ** len(out)

            def longest(moment, finer=finer):
                since = moment - marks[marks <= moment * (1 + 1e-9)].max()
                return min(ramp / steps * (1 if since < ramp else 2), self.time / unit / (4 * steps)) / finer

            answer = fluid.march((_CHECKED * self.time if moments is None else moments) / unit, longest, ramp / steps / 8 / finer)
            if answer is None:
                fail("flow_breaks_up", value=f"{self.reynolds:.3g}")
            warmth = answer[2]
            if warmth is not None:
                warmth = self._heated._middle + self._heated._scale * warmth
            told = ~np.isin(np.concatenate([cells, middle], 1), held).all(1)
            out.append((answer[0] * self._speed, answer[1] * self.density * self._speed**2, every, count, np.unique(cells[told]), fluid.taken, warmth))
            self.checked = getattr(self, "checked", []) + [(len(every), fluid.taken, all(fluid.rounds))]
            if len(cells) * 8 > _REFINED or len(out) == levels:
                return out
            chain.append((faces, between))
            faces = _quarters(faces, between, np.zeros((len(faces), 6, 3)))[0]
            nodes, cells, _ = mesh.refine(nodes, cells)


class MovingWarmSolidFlow(MovingWarmFlow, MovingSolidFlow):
    """The same with the temperature that the fluid carries along: in each stage a network of its own finds it afterwards."""

    _finds = ((*_STREAMS, "pressure"), ("temperature",))
    _keeps = *_STREAMS, "temperature"
    _outputs = SolidFlow._outputs

    def _prepare(self):
        SolidFlow._prepare(self)

    def _parts_now(self, *unit, placing, **weights):
        """What is looked at for one moment."""
        if self._alone:
            return SolidFlow._make_residual(self, *unit, placing=placing, **weights)
        return self._heat_parts(*unit, placing=placing, **weights)

    def _heat_parts(self, *unit, outline_weight, equation_weight, placing, **_):
        """The balance of heat, as in PoissonShape, with the velocity that the first network has found."""
        shape, warm, width = self._shape, self._warm, self._width
        placing.lean(self._shear(), LEAN)
        between = warm._between()
        self._cells = cells = Cells(shape, placing.spread(*unit[:3]), between)
        spots, at_once = torch.stack(self._to_unit(*_tensor(cells.places.T))), cells.at_once
        ratio, last = (width / self._extent).tolist(), len(self._order) - 1
        drift = self._speed * width * self.density * self.heat_capacity / self.conductivity
        with torch.no_grad():
            carried = drift * torch.stack(self._ask(self._network, spots)[0])

        def heat(network, share, piece):
            cut = balance.cuts[piece]
            at = slice(at_once * cut[0], at_once * (cut[-1] + 1))
            _, d = network.with_second_derivatives(*spots[:, at])
            slopes = torch.stack([d[k, :, last] * ratio[k] for k in range(3)])
            return torch.cat([slopes, (carried[:, at] * slopes).sum(0)[None]]).unflatten(1, (-1, at_once)).mean(2)

        load = np.zeros(len(cells.nodes))
        for faces, flux in warm._fluxes:
            enters = flux * width**2 / warm._scale * mesh.face_sizes(shape.nodes, faces) / 3
            np.add.at(load, cells.numbers[faces], -enters[:, None])
        held = cells.numbers[np.fromiter(warm._fixed, int)]
        held = np.append(held[held >= 0], cells.border + np.arange(len(between)))
        balance = Balance(heat, "equation", cells, held, width, _BALANCE * equation_weight, ((0, 1, 2, 3),), True, load,
                          carried.unflatten(1, (-1, at_once)).mean(2).cpu().numpy())
        there, wanted = warm._held_places()
        fixed = self._to_unit(*_tensor(there.T))
        wanted = (_tensor(wanted) - warm._middle) / warm._scale
        weight = CARRIED_OUTLINE * outline_weight / self._extra_settings["outline_weight"]

        def given(network, share, piece):
            return weight * (network.with_second_derivatives(*fixed)[0][:, last] - wanted)[None] / math.sqrt(len(wanted))

        return [balance, Part(given, "warmth", weight)]

    def _shear(self):
        return SolidFlow._shear(self)

    def _with_storage(self, balance):
        if balance.name != "equation":
            return MovingSolidFlow._with_storage(self, balance)
        start, end = self._stage
        pace = self._width**2 * self.density * self.heat_capacity / (self.conductivity * (end - start))
        cells, plain = self._cells, balance.compute

        def heat(network, share, piece):
            flows = plain(network, share, piece)
            means, tilts = cells.kept(pace * network.warmer[None])
            return torch.cat([flows[:3], flows[3:] + means, tilts])

        return balance.with_storage(heat, (3,), pace)

    def _told(self, network, places, moment, place):
        found = []
        for part in zip(*(axis.split(20000) for axis in places)):
            now, d = network.with_second_derivatives(*part)
            velocity, _, pressure = self._ask(_Known(now, d), part)
            found.append(torch.stack([*(each * self._speed for each in velocity), pressure * self._pressure,
                                      self._heated._middle + self._heated._scale * now[:, -1]]))
        return list(torch.cat(found, 1))

    def _reference_heat(self, level, nodes, _, cells, count, numbers):
        """The heat for MovingSolidFluid: everything on the outline as shares of what is given at the points of the file."""
        warm, total = self._heated, len(self._heat_before)
        if not level:
            at, self._shares, self._flows = 0, [], []
            for group in self._heat_nodes:
                self._shares.append({node: {at + k: 1.0} for k, node in enumerate(group)})
                at += len(group)
            self._faces_of = list(warm._group_faces)
            for faces in self._heat_faces:
                self._flows.append((faces, at + np.arange(len(faces))))
                at += len(faces)
        fixed = {}
        for group, faces in zip(self._shares, self._faces_of):
            sides = {(face[i], face[j]) for face in np.sort(faces, axis=1).tolist() for i, j in _PAIRS} if len(faces) else ()
            for side in sides:
                both = {}
                for node in side:
                    for k, share in group[node].items():
                        both[k] = both.get(k, 0) + share / 2
                group[numbers[side]] = both
            for node, shares in group.items():
                fixed.setdefault(node, shares)
        held = np.array(sorted(fixed), int)
        rows = np.array([(row, k, share) for row, node in enumerate(held.tolist()) for k, share in fixed[node].items()]).reshape(-1, 3)
        given = coo_matrix((rows[:, 2], (rows[:, 0].astype(int), rows[:, 1].astype(int))), (len(held), total)).tocsr()
        spots, sources, sizes = [np.empty(0, int)], [np.empty(0, int)], [np.empty(0)]
        for faces, source in self._flows:
            # Of what enters through a face each side middle gets a third, the corners nothing.
            size = mesh.face_sizes(nodes, faces) * self.conductivity / 3
            for i, j in _PAIRS:
                spots.append(np.array([numbers[side] for side in map(tuple, np.sort(faces[:, [i, j]], axis=1).tolist())], int))
                sources.append(source)
                sizes.append(size)
        enters = coo_matrix((np.concatenate(sizes), (np.concatenate(spots), np.concatenate(sources))), (count, total)).tocsr()
        # For the next level.
        self._faces_of = [mesh.refine_faces(faces, numbers) if len(faces) else faces for faces in self._faces_of]
        self._flows = [(mesh.refine_faces(faces, numbers), np.repeat(source, 4)) for faces, source in self._flows]
        every = np.zeros((count, 3))
        every[: len(nodes)] = nodes
        sides = np.array(list(numbers))
        every[np.fromiter(numbers.values(), int)] = nodes[sides].mean(1)
        degree, shift, unit = warm._scale, warm._middle, self._width / self._speed
        carries = self.density * self.heat_capacity * self._speed * self._width
        return {
            "spread": self.conductivity / carries, "warm": held,
            "warm_at": lambda moment: (given @ self._outline_heat(moment * unit) - shift) / degree,
            "enters_at": lambda moment: enters @ self._outline_heat(moment * unit) / (carries * degree * self._width),
            "initial": (warm._initial(*_tensor(every.T)).numpy() - shift) / degree, "lift": 0.0, "rest": 0.0,
        }, None


class _Known:
    """Answers like a network that has already been asked at the same places."""

    def __init__(self, now, slopes):
        self._known = now, slopes

    def with_second_derivatives(self, *_):
        return self._known

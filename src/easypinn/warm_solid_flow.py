"""WarmSolidFlow: warm fluid that rises by itself in a solid shape. Up is along z.

As in a flat shape one network finds everything together: the vector potential, the pressure and the temperature.
"""

import numpy as np
import torch
from scipy.sparse import coo_matrix

from . import mesh
from .flow import _tensor
from .messages import fail
from .moving_solid_fluid import MovingSolidFluid
from .solid_flow import _PAIRS, _SPOTS, Inputs, SolidFlow, _quarters, heat_level
from .warm_flow import WarmFlow

_REFINED = 60000  # most cells for the finer of the two classical answers
_SETTLED = 1e-3  # part of the flow that may still change when it counts as steady
_LOOK, _STEP = 10.0, 0.5  # how often that is looked at, and the longest step, in the time that the flow needs for one width
_PATIENT = 1000  # so long it is waited for


class WarmSolid(WarmFlow):
    """What is different in a solid shape, in the steady state and over time."""

    _outputs, _longer = 5, (2.4, 3.2)
    _link = (0, 1, 2, 6), (1, 3, 4, 7), (2, 4, 5, 8)

    def _speeds(self, slopes):
        scale = (self._width / self._extent).tolist()
        return [slopes[b, :, c] * scale[b] - slopes[c, :, b] * scale[c] for b, c in ((1, 2), (2, 0), (0, 1))]

    def _open_counts(self):
        area = mesh.face_sizes(self._shape.nodes, self._shape.faces)
        return _tensor(np.sqrt(np.repeat(area[self._open], 3) / 3 / area.sum()))

    @staticmethod
    def _on_faces(ends):
        return (_SPOTS @ ends).reshape(-1, 3)

    def _prepare(self):
        SolidFlow._prepare(self)
        super()._prepare()

    def _begins(self, places):
        """The temperature from which the classical solver starts."""
        return self._warm._initial(*_tensor(places.T)).numpy()

    def _reference_heat(self, level, nodes, _, cells, count, numbers):
        """The heat for MovingSolidFluid: everything on the outline as shares of what is given at the points of the file."""
        warm, total = self._heated, len(self._heat_before)
        if not level:
            at, self._shares, self._flows = 0, [], []
            for group in self._heat_nodes:
                self._shares.append({node: {at + k: 1.0} for k, node in enumerate(group)})
                at += len(group)
            self._faces_of = list(warm._group_faces)
            self._open_level = self._shape.faces[self._open], self._shape.normals[self._open]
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
        faces, normals = self._open_level
        sides = [[numbers[tuple(side)] for side in np.sort(faces[:, pair], axis=1).tolist()] for pair in _PAIRS]
        openings = np.concatenate([faces, np.array(sides, int).reshape(3, -1).T], 1)
        # For the next level.
        self._open_level = mesh.refine_faces(faces, numbers) if len(faces) else faces, np.repeat(normals, 4, axis=0)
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
            "initial": (self._begins(every) - shift) / degree, "lift": self._lift * degree * self._width / (self.density * self._speed**2), "rest": (self._rest - shift) / degree,
        }, (openings, normals) if self.expansion else None


class WarmSolidFlow(WarmSolid, SolidFlow):
    """What a FlowShape with a solid shape and `expansion` becomes."""

    def _prepare(self):
        super()._prepare()
        level = heat_level(self._warm, always=True)
        if level:
            self._inputs = Inputs([*(self._inputs.parts if self._inputs else []), level])
            self._waviness = (*self._waviness, 1.0)

    def _begins(self, places):
        """The middle temperature, a little warmer on one side, because fluid heated evenly from below could rest forever."""
        across = (places - self._origin) / self._extent - 0.5
        return self._warm._middle + 0.1 * self._warm._scale * (across[:, 0] + 0.6 * across[:, 1])

    def _reference(self):
        """Classical answer: the flow that is reached when one waits for long enough, so it is one that lasts."""
        from .moving_flow import MovingFlow

        places, corners, used, velocity, pressure, warmth = MovingFlow._reference(self)
        self._reference_temperature = warmth[0]
        self._still = np.sqrt((velocity[0] ** 2).sum(1).mean()) < self._least * self._speed
        return velocity[0], pressure[0], places, corners, used

    def reference(self):
        """As in MovingSolidFlow, but only for the end. The smaller cells go on from what the larger ones have found."""
        shape, warm = self._shape, self._warm
        self._heated, self._heat_nodes, self._heat_faces = warm, [list(group) for group in warm._value_groups], [faces for faces, _ in warm._fluxes]
        given = np.concatenate([*(np.array(list(group.values())) for group in warm._value_groups), *(flux for _, flux in warm._fluxes)])
        self._heat_before, self._outline_heat = given, lambda moment: given
        nodes, cells, out, start = shape.nodes, shape.cells, [], None
        faces, values = np.sort(shape.faces[self._held], axis=1), self._edge_values.transpose(1, 0, 2)
        while True:
            count = len(nodes)
            pairs, middle = mesh.middles(cells, count)
            every = np.vstack([nodes, nodes[pairs].mean(1)])
            numbers = {pair: count + i for i, pair in enumerate(map(tuple, pairs.tolist()))}
            between = np.array([[numbers[f[i], f[j]] for i, j in _PAIRS] for f in faces.tolist()])
            held, first = np.unique(np.concatenate([faces, between], 1), return_index=True)
            edge = values.reshape(-1, 3)[first] / self._speed
            heat, openings = self._reference_heat(len(out), nodes, None, cells, len(every), numbers)
            if start is not None:
                start = np.vstack([start, start[pairs].mean(1)])
            elif self._seen is not None:
                with torch.no_grad():
                    seen = self._answer(self._seen, *_tensor(every.T))[:3]
                    start = torch.stack([*(part / self._speed for part in seen), (self._temperature(self._seen, *_tensor(every.T)) - warm._middle) / warm._scale], 1).numpy()
            fluid = MovingSolidFluid(nodes / self._width, cells, middle, len(every), 1 / self.reynolds, held, lambda moment, edge=edge: edge, self._closed, heat, openings)
            fluid.courant = 5.0  # only the end counts here
            answer = _settle(fluid, heat, start)
            if answer is None:
                fail("never_settles", value=f"{self.rayleigh:.2g}")
            start, pressure = answer
            told = ~np.isin(np.concatenate([cells, middle], 1), held).all(1)
            out.append((start[None, :, :3] * self._speed, pressure[None] * self.density * self._speed**2, every, count, np.unique(cells[told]),
                        fluid.taken, warm._middle + warm._scale * start[None, :, 3]))
            if len(cells) * 8 > _REFINED or len(out) == 2:
                return out
            values = _quarters(faces, between, values)[1]
            faces = _quarters(faces, between, np.zeros((len(faces), 6, 3)))[0]
            nodes, cells, _ = mesh.refine(nodes, cells)


def _settle(fluid, heat, start):
    """Velocity, temperature and pressure when they hardly change any more, or None."""
    velocity, before, waited, last = None, None, 0.0, start
    if start is not None:
        velocity, heat["initial"] = start[:, :3], start[:, 3]
    while waited < _PATIENT:
        found = fluid.march([_LOOK], lambda moment: _STEP, _STEP / 8, velocity)
        if found is None:
            return None
        now = np.concatenate([found[0][0], found[2][0][:, None]], 1)
        waited += _LOOK
        if velocity is not None:
            size = np.sqrt((now[:, :3] ** 2).sum(1).mean()), np.sqrt((now[:, 3] ** 2).mean())
            change = max(np.sqrt(((now - last)[:, part] ** 2).reshape(len(now), -1).sum(1).mean()) / max(much, 1e-3)
                         for part, much in ((slice(3), size[0]), (slice(3, 4), size[1])))
            slows = 0.5 if before is None else min(change / before, 0.95)
            if change * slows / (1 - slows) < _SETTLED:  # what is still to come, if it goes on slowing down like this
                return now, found[1][0]
            before = change
        last, velocity, heat["initial"] = now, now[:, :3], now[:, 3]
    return None

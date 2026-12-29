"""Steady flow of a fluid through a solid shape. FlowShape turns into this by itself.

The network gives a vector potential, whose curl is the velocity, and the pressure. So
fluid is neither made nor lost inside, whatever the weights are.
"""

import math
from dataclasses import replace

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import mesh
from .begin import LEAN, begin_solid
from .balance import Balance, Cells, Mean, Part
from .flow import _FAST, _LEVEL, _LOOSE, QUICK, FlowShape, _HeatInFlow, _tensor, _values
from .inputs import DTYPE, field
from .messages import fail, text
from .solid_fluid import solve_solid_flow, solve_solid_heat
from .training import SOLID_FLOW_QUALITY

_PAIRS = ((0, 1), (0, 2), (1, 2))  # sides of a triangle, in the order of mesh.middles()
_AXES = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))  # order of the second derivatives
# Three places on a triangle, as shares of its corners, and there the shares of the
# corners and side middles in a quadratic function.
_SPOTS = np.full((3, 3), 1 / 6) + np.eye(3) / 2
_CURVED = np.concatenate([_SPOTS * (2 * _SPOTS - 1), np.stack([4 * _SPOTS[:, i] * _SPOTS[:, j] for i, j in _PAIRS], 1)], 1)

# The same for twelve places, three on each quarter of the triangle.
_QUARTERS = np.array([
    [[1, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5]], [[0, 1, 0], [0.5, 0.5, 0], [0, 0.5, 0.5]],
    [[0, 0, 1], [0.5, 0, 0.5], [0, 0.5, 0.5]], [[0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
])
_MORE_SPOTS = (_SPOTS @ _QUARTERS).reshape(-1, 3)
_MORE_CURVED = np.concatenate(
    [_MORE_SPOTS * (2 * _MORE_SPOTS - 1), np.stack([4 * _MORE_SPOTS[:, i] * _MORE_SPOTS[:, j] for i, j in _PAIRS], 1)], 1)

# How much the balance of forces and the fluid that gets through the outline count.
_BALANCE, _PASSES = 7.2, 20.0
_MOVES = 10 / 3  # how much more the speed on the outline counts here than in a flat shape
_CHARGES = 400  # most points that stand for the bodies in the flow
_RESTS = 200  # places whose mean pressure is taken as zero in a closed shape
_LEVELS = 2000  # most points of the outline whose speeds are given to the network
_REFINED = 120000  # most cells for the finer of the two classical answers
_UNSTEADY = 100  # Reynolds number from which a flow around a body may start to swing


class Inputs:
    """Further inputs of the network, one from each part."""

    def __init__(self, parts):
        self.parts = parts

    def __call__(self, places):
        values, slopes = zip(*(part(places) for part in self.parts))
        return torch.cat(values, 1), torch.cat(slopes, 2)

    def value(self, places):
        """Without the derivatives; these can still be asked from torch."""
        return torch.cat([part.value(places) for part in self.parts], 1)


class _Charged:
    """One more input for the network: 1 at the given places, less further away.

    It is the potential of charges on them. On a body its levels follow its form, so the
    network can bend its answer along a curved surface; along a sharp edge it grows as
    quickly as the answer may do there.
    """

    def __init__(self, shape, nodes, extent):
        if len(nodes) > _CHARGES:
            nodes = nodes[np.random.default_rng(0).permutation(len(nodes))[:_CHARGES]]
        self._blur = cKDTree(nodes).query(nodes, k=2)[0][:, 1].mean() ** 2
        table = ((nodes[:, None] - nodes) ** 2).sum(2)
        table = (table + self._blur) ** -0.5
        square = table.T @ table
        square += 1e-6 * np.trace(table) / len(table) * np.eye(len(table))
        self._charges = _tensor(np.linalg.solve(square, table.T @ np.ones(len(table))))
        self._nodes, self._extent = _tensor(nodes - shape.nodes.min(0)), _tensor(extent)
        self._seen, self._copies = [], {}

    def _at(self, places):
        """One divided by the squares of the distances to the charges, the charges and the size of the shape, where the places are.

        The flow may be asked for on the processor while the temperature trains on the graphics card.
        """
        if places.device not in self._copies:
            own = self._charges, self._nodes, self._extent
            self._copies[places.device] = [part.to(places.device) for part in own]
        charges, nodes, extent = self._copies[places.device]
        away = places * extent
        square = (away**2).sum(1)[:, None] - 2 * away @ nodes.T + (nodes**2).sum(1)
        return 1 / (square.clamp(min=0) + self._blur), charges, extent

    def __call__(self, places):
        if places.requires_grad:
            return self._look(places)
        # The same places are asked for again at every step until new ones are drawn.
        for before, answer in self._seen:
            if before.device == places.device and len(before) == len(places) and torch.equal(before, places):
                return answer
        parts = [self._look(part) for part in places.split(4096)]
        value, slopes = (torch.cat(kind, dim) for kind, dim in zip(zip(*parts), (0, 1)))
        self._seen = [*self._seen[-40:], (places.clone(), (value, slopes))]
        return value, slopes

    def value(self, places):
        parts = []
        for part in places.split(4096):
            near, charges, _ = self._at(part)
            parts.append(2 * (near.sqrt() @ charges)[:, None] - 1)
        return torch.cat(parts)

    def _look(self, places):
        near, charges, size = self._at(places)
        place, nodes = places * size, self._copies[places.device][1]
        one = charges * near.sqrt()
        three = one * near
        # Sums over the charges of their distances and the squares of these, from sums that do not depend on the place.
        pull, first = three @ nodes, three.sum(1)
        slope = pull - place * first[:, None]
        five = three * near
        pairs = torch.stack([nodes[:, a] * nodes[:, b] for a, b in _AXES], 1)
        total, once, twice = five.sum(1), five @ nodes, five @ pairs
        slopes = [slope[:, a] * size[a] for a in range(3)]
        for k, (a, b) in enumerate(_AXES):
            bend = 3 * (twice[:, k] - place[:, a] * once[:, b] - place[:, b] * once[:, a] + place[:, a] * place[:, b] * total)
            slopes.append((bend - first if a == b else bend) * size[a] * size[b])
        return 2 * one.sum(1)[:, None] - 1, 2 * torch.stack(slopes)[..., None]


class _Leveled(_Charged):
    """One more input for the network: it has the given values at the given places and is smooth elsewhere."""

    def __init__(self, shape, nodes, values, extent):
        self._blur = (0.7 * np.median(cKDTree(nodes).query(nodes, k=2)[0][:, 1])) ** 2
        table = (((nodes[:, None] - nodes) ** 2).sum(2) + self._blur) ** -0.5
        square = table.T @ table
        square += 1e-8 * np.trace(square) / len(table) * np.eye(len(table))
        self._charges = _tensor(np.linalg.solve(square, table.T @ values))
        self._nodes, self._extent = _tensor(nodes - shape.nodes.min(0)), _tensor(extent)
        self._seen, self._copies = [], {}


def heat_level(problem, always=False):
    """The given temperatures as a further input for the network that finds the heat, if they jump somewhere on the outline, or always.

    Between the walls it is nearly what the temperature would be in a fluid at rest.
    """
    shape, gaps = problem.geometry, problem._gaps()
    if not len(gaps) and not (always and len(set(problem._fixed.values())) > 1):
        return None
    places, values = problem._held_places(spots=np.concatenate([np.eye(3), (1 - np.eye(3)) / 2]))
    places, first = np.unique(np.round(places / shape.size, 9), axis=0, return_index=True)
    low, high = values.min(), values.max()
    places, values = places * shape.size, (values[first] - low) / (high - low)
    some = _nearest(places, shape.nodes[gaps].reshape(-1, 3) if len(gaps) else places[:1])
    return _Leveled(shape, places[some], values[some], problem._extent)


def _nearest(places, jumps):
    """At most _LEVELS of these places, half of them those next to a jump."""
    if len(places) <= _LEVELS:
        return np.arange(len(places))
    near = np.argsort(cKDTree(jumps).query(places)[0])
    return np.concatenate([near[: _LEVELS // 2], np.random.default_rng(0).permutation(near[_LEVELS // 2 :])[: _LEVELS // 2]])


class _Passes(Part):
    """How much fluid gets through the outline around each of its points where the speed is given.

    A little leak over a large piece of a wall counts more than the same leak that
    comes back in next to it.
    """

    def __init__(self, compute, shape, held, strength, unit):
        super().__init__(compute, "passes", strength)
        faces, area = shape.faces[held], mesh.face_sizes(shape.nodes, shape.faces[held])
        corners = shape.nodes[faces]
        nodes, number = np.unique(faces, return_inverse=True)
        number = number.reshape(-1, 3)
        sides = np.stack([corners[:, 2] - corners[:, 1], corners[:, 0] - corners[:, 2], corners[:, 1] - corners[:, 0]], 1)
        local = sides @ sides.transpose(0, 2, 1) / (4 * area[:, None, None])
        local += (np.ones((3, 3)) + np.eye(3)) / 12 * area[:, None, None] / shape.size**2
        rows, columns = np.repeat(number, 3, axis=1).ravel(), np.tile(number, 3).ravel()
        stiff = coo_matrix((local.ravel(), (rows, columns)), (len(nodes),) * 2).toarray()
        half = torch.linalg.cholesky(torch.as_tensor(stiff))
        half = torch.linalg.solve_triangular(half, torch.eye(len(half), dtype=DTYPE), upper=False)
        shares = (_SPOTS * area[:, None, None] / 3).ravel()
        sums = coo_matrix((shares, (np.repeat(number, 3, axis=0).ravel(), np.repeat(np.arange(3 * len(faces)), 3)))).toarray()
        self._sums = half @ torch.as_tensor(sums) * strength / unit
        self._rough = self._sums.float()

    def gather(self, piece, numbers):
        return (self._sums if numbers.dtype == DTYPE else self._rough) @ numbers


class _HeatInSolidFlow(_HeatInFlow):
    """The same for a solid shape."""

    def _begin(self, network):
        network.more = self._inputs
        begin_solid(network, self.geometry, self._close)

    def _reference(self):
        """Classical answer on the cells of the flow's own check, as exact as that one."""
        nodes, cells = self.geometry.nodes, self.geometry.cells
        fixed, fluxes, held = dict(self._fixed), self._fluxes, self._group_faces
        groups, torn, before = [dict(group) for group in self._value_groups], np.asarray(self._torn, int), None
        while True:
            count = len(nodes)
            pairs, middle = mesh.middles(cells, count)
            numbers = {pair: count + i for i, pair in enumerate(map(tuple, pairs.tolist()))}
            for group, faces in zip(groups, held):
                for face in faces.tolist():
                    for i, j in _PAIRS:
                        # Where two groups with different values meet, each keeps its own up to the corner.
                        place = numbers[min(face[i], face[j]), max(face[i], face[j])]
                        group[place] = (group[face[i]] + group[face[j]]) / 2
                        fixed.setdefault(place, group[place])
            torn = np.concatenate([torn, count + np.flatnonzero(np.isin(pairs, torn).all(1))])
            sided = [
                (np.array([[*f, *(numbers[min(f[i], f[j]), max(f[i], f[j])] for i, j in _PAIRS)] for f in faces.tolist()]), q)
                for faces, q in fluxes if len(faces)
            ]
            every = np.vstack([nodes, nodes[pairs].mean(1)])
            answer = solve_solid_heat(nodes, cells, middle, self._reference_drift(every), fixed, sided)
            used = np.setdiff1d(np.unique(np.concatenate([cells, middle], 1)), torn)
            spread = np.std(answer[used]) or np.abs(answer[used]).max() or 1.0
            if before is not None:
                change = (answer[: len(before)] - before)[both]
                self._reference_doubt = float(np.sqrt(np.mean(change**2)) / spread / 3)
                break
            self._reference_doubt = 0.0
            if len(self._reference_velocity) == len(every):
                break
            before, both = answer, used
            held = [mesh.refine_faces(faces, numbers) if len(faces) else faces for faces in held]
            fluxes = [(mesh.refine_faces(faces, numbers), np.repeat(q, 4)) for faces, q in fluxes if len(faces)]
            nodes, cells, _ = mesh.refine(nodes, cells)
        self._finest = len(nodes), answer
        return *every[used].T, answer[used]


class SolidFlow(FlowShape):
    """FlowShape for a solid shape: velocity has three parts."""

    _quality = SOLID_FLOW_QUALITY
    _heat_type = _HeatInSolidFlow
    _rise = 0.2
    _outputs = 4
    _face_shares = np.array([0, 0, 0, 1, 1, 1]) / 3  # of corners and side middles in the mean over a face
    _growth = None  # not looked for here

    def _prepare(self):
        """Find what needs a closer look: the bodies that the fluid flows around, and sharp edges."""
        shape = self._shape
        links = coo_matrix((np.ones(3 * len(shape.faces)), (shape.faces[:, [0, 1, 2]].ravel(), shape.faces[:, [1, 2, 0]].ravel())),
                           (len(shape.nodes),) * 2)
        piece = connected_components(links, directed=False)[1][shape.faces[:, 0]]
        size = {number: np.ptp(shape.nodes[shape.faces[piece == number]].reshape(-1, 3), axis=0).max() for number in np.unique(piece)}
        body = piece != max(size, key=size.get)
        inputs, close = [], np.unique(shape.faces[body])
        if body.any():
            places = np.concatenate([shape.nodes[close], shape.nodes[shape.faces[body]].mean(1)])
            inputs.append(_Charged(shape, places, self._extent))
        self._edges, self._jumps = self._find_edges()
        if len(self._edges):
            _, first = np.unique(np.round(self._edges[:, :3] / shape.size, 9), axis=0, return_index=True)
            inputs.append(_Charged(shape, self._edges[first, :3], self._extent))
            used = np.unique(shape.cells)
            close = np.union1d(close, used[cKDTree(shape.nodes[used]).query(self._edges[:, :3])[1]])
        if len(self._jumps):  # the network cannot find a jump of the speed on the outline by itself
            nodes, first = np.unique(shape.faces[self._held], return_index=True)
            speeds = np.linalg.norm(self._edge_values[:3].transpose(1, 0, 2).reshape(-1, 3)[first], axis=1) / self._speed
            some = _nearest(shape.nodes[nodes], self._jumps)
            inputs.append(_Leveled(shape, shape.nodes[nodes[some]], speeds[some], self._extent))
        self._inputs, self._close = Inputs(inputs) if inputs else None, close
        self._waviness = (*self._waviness, *[1.0] * len(inputs))

    def _read_settings(self, quality, network_settings):
        settings, extra = super()._read_settings(quality, network_settings)
        if self.reynolds > QUICK and "newton_steps" not in network_settings:
            settings = replace(settings, newton_steps=2 * settings.newton_steps)  # a wake takes longer to learn
        return settings, extra

    def _hold(self, motion):
        """Give every face of the outline to a group and find the velocity at its corners and side middles."""
        shape = self._shape
        faces, normals, names = shape.faces, shape.normals, list(shape.groups)
        inside = np.stack([np.isin(faces, shape.groups[name]).sum(1) for name in names])
        whole = inside == 3
        sure = np.where(whole.sum(0) == 1, whole.argmax(0), -1)
        still = np.array(["wall" in motion[name] for name in names])
        centers = shape.nodes[faces].mean(1)
        owner = sure.copy()
        for face in np.flatnonzero(owner < 0):
            # A face between groups goes to the one whose own faces nearby look the same way. The
            # rim of an opening often belongs to the walls, so of two alike the wall gives way.
            looks = []
            for index in np.flatnonzero(inside[:, face]):
                own, like = np.flatnonzero(sure == index), -2.0
                if len(own):
                    near = own[np.argsort(np.linalg.norm(centers[own] - centers[face], axis=1))[:6]]
                    like = float((normals[near] @ normals[face]).max())
                looks.append((round(like, 2), not still[index], inside[index, face], -index))
            if looks:
                owner[face] = -max(looks)[3]
        sides = np.stack([faces[:, list(pair)] for pair in _PAIRS], 1)  # sorted, as the faces are
        beside = {}
        for face, three in enumerate(sides.tolist()):
            for side in three:
                beside.setdefault(tuple(side), []).append(face)
        # In a corner all points of a face may belong to the walls while it lies in the opening.
        for face, three in enumerate(sides.tolist()):
            around = [other for side in three for other in beside[tuple(side)] if other != face]
            alike = [owner[other] for other in around if normals[other] @ normals[face] > 0.99]
            if alike and owner[face] not in alike:
                owner[face] = alike[0]
        if (owner < 0).any():
            fail("no_group_point", name=shape.name, count=int((owner < 0).sum()), place=shape.place(centers[owner < 0][0]))

        is_open = np.array(["outlet" in motion[name] for name in names])[owner]
        self._held, self._open = np.flatnonzero(~is_open), np.flatnonzero(is_open)
        parts = {name: self._velocity_of(name, motion[name]) for name in names}

        def velocities(numbers, places):
            """At each numbered place of the held faces, which several faces may share."""
            unique, first, back = np.unique(numbers, return_index=True, return_inverse=True)
            back, group = back.ravel(), np.repeat(owner[self._held], numbers.shape[1])
            # At the edge of a wall at rest the fluid sticks to it; elsewhere the first group decides.
            order = np.where(still[group], -1, group)
            chosen = np.full(len(unique), len(names))
            np.minimum.at(chosen, back, order)
            normal = np.zeros((len(unique), 3))
            own = order == chosen[back]
            np.add.at(normal, back[own], np.repeat(normals[self._held], numbers.shape[1], axis=0)[own])
            normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-9)[:, None]
            found, spots = np.zeros((len(unique), 3)), places.reshape(-1, 3)[first]
            for index, name in enumerate(names):
                here = chosen == index
                if here.any():
                    found[here] = parts[name](spots[here], normal[here])
            return found[back].reshape(*numbers.shape, 3)

        ends = faces[self._held]
        pair = sides[self._held]
        corner = velocities(ends, shape.nodes[ends])
        middle = velocities(pair[..., 0] * len(shape.nodes) + pair[..., 1], shape.nodes[pair].mean(2))
        self._edge_values = np.concatenate([corner, middle], 1).transpose(1, 0, 2)

    def _velocity_of(self, name, moves):
        axes = self.geometry.axes
        if "speed" in moves:
            speed = field(f"{name}: speed", moves["speed"], axes)
            return lambda places, normals: -_values(name, speed, places)[:, None] * normals
        parts = [field(f"{name}: {key}", moves.get(key, 0), axes) for key in ("velocity_x", "velocity_y", "velocity_z")]
        return lambda places, normals: np.stack([_values(name, part, places) for part in parts], axis=1)

    def _ask(self, network, places):
        """Velocity, its slopes and pressure in the usual speed, width and pressure."""
        now, s = network.with_second_derivatives(*places)
        scale = (self._width / self._extent).tolist()
        first = [s[a] * scale[a] for a in range(3)]
        second = {pair: s[3 + k] * scale[pair[0]] * scale[pair[1]] for k, pair in enumerate(_AXES)}
        turn = [((a + 1) % 3, (a + 2) % 3) for a in range(3)]
        velocity = [first[b][:, c] - first[c][:, b] for b, c in turn]
        slopes = [[second[min(b, d), max(b, d)][:, c] - second[min(c, d), max(c, d)][:, b] for d in range(3)] for b, c in turn]
        return velocity, slopes, now[:, 3]

    def _answer(self, network, *place):
        found = []
        for part in zip(*(axis.split(20000) for axis in self._to_unit(*place))):
            velocity, _, pressure = self._ask(network, part)
            found.append(torch.stack([*(each * self._speed for each in velocity), pressure * self._pressure]))
        return tuple(torch.cat(found, 1))

    def _begin(self, network):
        self._network, network.more = network, self._inputs
        begin_solid(network, self._shape, self._close)

    def _heat_problem(self, velocity):
        problem = super()._heat_problem(velocity)
        problem._inputs, problem._close = self._inputs, self._close
        problem._waviness = (*problem._waviness, *self._waviness[3:])
        level = heat_level(problem)
        if level:  # the network cannot find a jump of the temperature on the outline by itself
            problem._inputs = Inputs([*(self._inputs.parts if self._inputs else []), level])
            problem._waviness = (*problem._waviness, 1.0)
        return problem

    def _shear(self):
        shape = self.geometry
        with torch.no_grad():
            _, slopes, _ = self._ask(self._network, self._to_unit(*_tensor(shape.nodes[shape.cells].mean(1).T)))
        change = torch.stack([part for row in slopes for part in row]).norm(dim=0).cpu().numpy()
        return change * mesh.measures(shape.nodes, shape.cells)

    def _make_residual(self, *unit, outline_weight, equation_weight, passes_weight, outlet_weight, placing):
        shape, width = self._shape, self._width
        placing.lean(self._shear(), LEAN)
        self._cells = cells = Cells(shape, placing.spread(*unit[:3]), self._between())
        self._spots = spots = torch.stack(self._to_unit(*_tensor(cells.places.T)))
        area = mesh.face_sizes(shape.nodes, shape.faces)

        def on(faces):
            """Places on these faces, the directions outward there, and how much each counts."""
            places = (_SPOTS @ shape.nodes[shape.faces[faces]]).reshape(-1, 3)
            weight = np.sqrt(np.repeat(area[faces], 3) / 3 / area.sum())
            return torch.stack(self._to_unit(*_tensor(places.T))), _tensor(np.repeat(shape.normals[faces], 3, axis=0).T), _tensor(weight)

        inertia = self.density * self._speed**2 / self._force
        friction = self.viscosity * self._speed / width / self._force
        press = self._pressure / self._force
        strength = equation_weight * _BALANCE / math.sqrt(friction) * (1 + self.reynolds / _FAST)
        at_once = cells.at_once

        def forces(network, share, piece):
            """What pushes and drags through each cell, along each pair of axes."""
            cut = balance.cuts[piece]
            u, du, p = self._ask(network, spots[:, at_once * cut[0] : at_once * (cut[-1] + 1)])
            return torch.stack([
                friction * (du[a][b] + du[b][a]) - inertia * share * u[a] * u[b] - (press * p if a == b else 0) for a, b in _AXES
            ]).unflatten(1, (-1, at_once)).mean(2)

        balance = Balance(forces, "forces", cells, np.arange(cells.border + cells.between), width, strength, ((0, 1, 2), (1, 3, 4), (2, 4, 5)))
        held, outward, _ = on(self._held)
        wanted = _tensor((_CURVED @ self._edge_values.transpose(1, 0, 2)).reshape(-1, 3).T) / self._speed
        seen, moving, weight = self._outline_places(area)

        def moves(network, share, piece):
            return outline_weight * _MOVES * (torch.stack(self._ask(network, seen)[0]) - moving) * weight

        def passes(network, share, piece):
            return ((torch.stack(self._ask(network, held)[0]) - wanted) * outward).sum(0)[None]

        parts = [balance, Part(moves, "outline", outline_weight * _MOVES),
                 _Passes(passes, shape, self._held, _PASSES * outline_weight * passes_weight, width * math.sqrt(area.sum()))]
        if len(self._open):
            free, normal, count = on(self._open)
            leaving = outline_weight * _MOVES * outlet_weight

            def leaves(network, share, piece):
                """Where the fluid leaves, nothing pushes or drags it from outside."""
                _, du, p = self._ask(network, free)
                return leaving * count * torch.stack([
                    friction * sum(du[a][b] * normal[b] for b in range(3)) - press * p * normal[a] for a in range(3)
                ])

            parts.append(Part(leaves, "leaves", leaving))
        else:
            nodes = shape.nodes[np.unique(shape.cells)]
            some = nodes[np.random.default_rng(0).permutation(len(nodes))[:_RESTS]]
            quiet = torch.stack(self._to_unit(*_tensor(some.T)))  # always the same places, so that the pressure stays as it is
            parts.append(Mean(lambda network, share, piece: press * self._ask(network, quiet)[2][None]))
        return parts

    def _outline_places(self, area):
        """Where the speed is given, the speed there and how much each place counts: more places near its jumps."""
        shape, faces = self._shape, self._shape.faces[self._held]
        near = np.zeros(len(faces), bool)
        if len(self._jumps):
            away, _ = cKDTree(self._jumps).query(shape.nodes[faces].mean(1))
            near = away < 1.5 * np.sqrt(2 * area[self._held])
        places, speeds, weights = [], [], []
        for chosen, shares, curved in ((near, _MORE_SPOTS, _MORE_CURVED), (~near, _SPOTS, _CURVED)):
            places.append((shares @ shape.nodes[faces[chosen]]).reshape(-1, 3))
            speeds.append((curved @ self._edge_values[:, chosen].transpose(1, 0, 2)).reshape(-1, 3))
            weights.append(np.sqrt(np.repeat(area[self._held][chosen], len(shares)) / len(shares) / area.sum()))
        places, speeds, weights = (np.concatenate(part) for part in (places, speeds, weights))
        return torch.stack(self._to_unit(*_tensor(places.T))), _tensor(speeds.T) / self._speed, _tensor(weights)

    def _find_edges(self):
        """Places along the edges that stick into the fluid or where the speed jumps, and the length of each edge.

        And the places of the jumps alone.
        """
        shape, sharp, jumps = self._shape, [], []
        row = np.full(len(shape.faces), -1)
        row[self._held] = np.arange(len(self._held))
        beside = {}
        for face, corners in enumerate(shape.faces.tolist()):
            for i, j in _PAIRS:
                beside.setdefault((corners[i], corners[j]), []).append(face)
        centers = shape.nodes[shape.faces].mean(1)
        for side, faces in beside.items():
            if len(faces) != 2:
                continue
            a, b = faces
            turn = math.acos(np.clip(shape.normals[a] @ shape.normals[b], -1, 1))
            is_corner = (centers[b] - shape.nodes[side[0]]) @ shape.normals[a] < 0
            speeds = [self._edge_values[3:, row[face]].mean(0) if row[face] >= 0 else None for face in faces]
            jump = all(speed is not None for speed in speeds) and np.linalg.norm(speeds[0] - speeds[1]) > 0.5 * self._speed
            if turn > math.pi / 4 and not is_corner or jump:
                ends = shape.nodes[list(side)]
                length = np.linalg.norm(ends[1] - ends[0])
                along = [(*(ends[0] + part * (ends[1] - ends[0])), length) for part in (0, 0.5, 1)]
                sharp += along
                jumps += along if jump else []
        return np.array(sharp).reshape(-1, 4), np.array(jumps).reshape(-1, 4)[:, :3]

    def _near_edges(self, places):
        """Which places are next to such an edge."""
        if not len(self._edges):
            return np.zeros(len(places), bool)
        away, nearest = cKDTree(self._edges[:, :3]).query(places)
        return away < 1.5 * self._edges[nearest, 3]

    def _reference(self):
        """Classical answer: velocity at nodes and side middles, pressure at nodes that are in use."""
        shape = self._shape
        nodes, cells = shape.nodes, shape.cells
        faces, values = shape.faces[self._held], self._edge_values.transpose(1, 0, 2)
        self._reference_doubt, self._sharp_places, coarse = 0.0, np.empty((0, 3)), None
        while True:
            count = len(nodes)
            pairs, middle = mesh.middles(cells, count)
            every = np.vstack([nodes, nodes[pairs].mean(1)])
            numbers = {pair: count + i for i, pair in enumerate(map(tuple, pairs.tolist()))}
            corners = np.sort(faces, axis=1)
            between = np.array([[numbers[f[i], f[j]] for i, j in _PAIRS] for f in corners.tolist()])
            spots, first = np.unique(np.concatenate([corners, between], 1), return_index=True)
            given = spots, values.reshape(-1, 3)[first]
            guess = None if coarse is None else np.vstack([coarse, coarse[pairs].mean(1)])
            velocity, pressure, reached = solve_solid_flow(
                nodes, cells, middle, len(every), self.viscosity, self.density, given, guess
            )
            if reached < 1:
                if coarse is not None:
                    fail("not_steady", value=f"{self.reynolds:.3g}")
                fail("not_steady_above" if reached else "not_steady", value=f"{self.reynolds:.3g}",
                     found=f"{self.reynolds * reached:.2g}", speed=f"{self._speed * reached:.2g}",
                     viscosity=f"{self.viscosity / max(reached, 1e-9):.2g}")
            # In a corner where the speed is given all around, nothing tells the pressure.
            told = ~np.isin(np.concatenate([cells, middle], 1), given[0]).all(1)
            used, loose = np.unique(cells[told]), np.empty(0, int)
            if coarse is not None:
                size = np.sqrt((velocity**2).sum(1).mean())
                self._reference_doubt = float(np.sqrt(((velocity[: len(coarse)] - coarse) ** 2).sum(1).mean()) / size / 3)
                if self._closed:
                    pressure = pressure - (pressure[old] - rough[old]).mean()
                moved = np.abs(pressure[old] - rough[old]) / max(pressure[old].std(), _LEVEL * self._force)
                off = (moved > _LOOSE) & self._near_edges(nodes[old])
                self._reference_doubt = max(self._reference_doubt, float(np.sqrt(np.mean(moved[~off] ** 2))) / 2)
                loose = old[off]
                if len(loose):
                    self._sharpest = nodes[old[np.argmax(moved * off)]]
                    loose = np.concatenate([loose, rows + np.flatnonzero(np.isin(joined, loose).any(1))])
                break
            if len(cells) * 8 > _REFINED:
                break
            coarse, rough, joined, rows, old = velocity, pressure, pairs, count, used
            faces, values = _quarters(corners, between, values)
            nodes, cells, _ = mesh.refine(nodes, cells)
        self._pressure_places = np.setdiff1d(used, loose)
        self._sharp_places = nodes[np.intersect1d(used, loose)]
        return velocity, pressure, every, len(nodes), used

    def _notes(self):
        notes = super()._notes()
        if self.reynolds > _UNSTEADY:
            notes.insert(0, text("solid_may_swing", value=f"{self.reynolds:.3g}"))
        return notes


def _quarters(corners, between, values):
    """Four smaller faces in each, with the velocity between the known places on it. corners: sorted; between: side middles."""
    corner = np.eye(3)
    m = {pair: (corner[pair[0]] + corner[pair[1]]) / 2 for pair in _PAIRS}
    parts = [np.stack(part) for part in (
        (corner[0], m[0, 1], m[0, 2]), (corner[1], m[0, 1], m[1, 2]),
        (corner[2], m[0, 2], m[1, 2]), (m[0, 1], m[0, 2], m[1, 2]),
    )]
    six = np.concatenate([corners, between], 1)
    place = {(0, 1): 3, (0, 2): 4, (1, 2): 5}
    smaller = [[0, 3, 4], [1, 3, 5], [2, 4, 5], [3, 4, 5]]
    finer_faces, finer_values = [], []
    for part, chosen in zip(parts, smaller):
        shares = np.concatenate([part, np.stack([(part[i] + part[j]) / 2 for i, j in place])])
        curved = np.concatenate([shares * (2 * shares - 1), np.stack([4 * shares[:, i] * shares[:, j] for i, j in _PAIRS], 1)], 1)
        finer_faces.append(six[:, chosen])
        finer_values.append(curved @ values)
    faces, values = np.concatenate(finer_faces), np.concatenate(finer_values)
    # Side middles follow the sorted corners.
    order = np.argsort(faces, axis=1)
    assert (np.diff(np.take_along_axis(faces, order, 1), axis=1) > 0).all()
    return np.take_along_axis(faces, order, 1), _resorted(values, order)


def _resorted(values, order):
    """Values at the corners and side middles of faces after the corners were put in this order."""
    side = np.array([[0, 0, 1], [0, 0, 2], [1, 2, 0]])  # the number of the side between two corners
    sides = np.stack([side[order[:, i], order[:, j]] for i, j in _PAIRS], 1)
    return np.take_along_axis(values, np.concatenate([order, 3 + sides], 1)[..., None], 1)

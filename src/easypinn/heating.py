"""HeatingShape: how a flat or solid shape heats up and cools down.

density * heat_capacity * u_t = conductivity * (u_xx + u_yy + u_zz) + source

One network finds the temperature at all moments at once. It sees the logarithm of time, because
after a sudden change the temperature first changes fast and near the outline only.
"""

import math
import numbers
from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, splu
from scipy.spatial import cKDTree
from scipy.special import erfc

from . import mesh
from .balance import SHARES, Balance, Cells, Part
from .inputs import DTYPE, field, require_finite
from .messages import fail, text
from .result import HeatingResult, percent
from .shape import _BALANCE, PoissonShape, _tensor
from .training import SOLID_HEATING_QUALITY

MOMENTS = {2: 16, 3: 10}  # at so many of them the balance is looked at together, usually: for flat shapes and for solids
_CHECKED = np.array([0.01, 0.02, 0.05, *np.arange(1, 11) / 10])  # shares of the time at which the answer is compared
_FADES = 0.7
_CLOSE = 12  # faces of a wall that are looked at for each place
_NEAR = 0.5  # share of the points that go where the change has come so far
_SUDDEN = 1e-3  # the part of the time in which the outline takes on its temperature


class HeatingShape(PoissonShape):
    """What a PoissonShape becomes when it is given `time`."""

    _outputs = 3
    time_dependent = True
    _name = "PoissonShape"
    _hints = ("hint_smoother",)
    _result_type = HeatingResult

    def _over_time(self, initial):
        """Everything that only a change with time needs; the steady state is prepared already."""
        shape = self.geometry
        self._initial = field("initial", initial, shape.axes)
        begins = require_finite("initial", self._initial(*_tensor(shape.nodes.T))).numpy()
        self._spread = self.conductivity / (self.density * self.heat_capacity)
        volume, border = mesh.measures(shape.nodes, shape.cells).sum(), mesh.face_sizes(shape.nodes, shape.faces).sum()
        self._width = shape.dimensions * volume / border
        self._sudden = self.time * _SUDDEN
        self._long = math.log1p(self.time / self._sudden)

        # Rough size of the answer: the given temperatures, and what sources and fluxes can heat in this time.
        soaked = math.sqrt(4 * self._spread * self.time / math.pi)
        heated = max([float(np.abs(q).max()) * soaked for _, q in self._fluxes], default=0.0)
        entered = sum(float(np.abs(q) @ mesh.face_sizes(shape.nodes, faces)) for faces, q in self._fluxes) / volume
        heated += (entered + float(self._source(*_tensor(shape.nodes.T)).abs().max()) / self.conductivity) * self._spread * self.time
        if self._fixed:
            heated = min(heated, self._scale)
        everything = np.concatenate([begins, np.fromiter(self._fixed.values(), float)])
        self._scale = max(float(np.ptp(everything)), heated) or 1.0
        self._find_jumps()
        self._waviness = (*self._waviness, 1.0)  # and time
        self._far, self._fine = _Near(self, begins), None
        if shape.dimensions == 3:
            self._quality = SOLID_HEATING_QUALITY
        flat = np.column_stack([np.ones(len(shape.nodes)), shape.nodes])
        waves = begins - flat @ np.linalg.lstsq(flat, begins, rcond=None)[0]
        if np.abs(waves).max() > 0.1 * self._scale:  # they take more cells
            self._quality = {name: replace(settings, points=2 * settings.points) for name, settings in self._quality.items()}

    def _read_settings(self, quality, network_settings):
        moments = network_settings.pop("moments", MOMENTS[self.geometry.dimensions])
        if isinstance(moments, bool) or not isinstance(moments, numbers.Integral) or moments < 2:
            fail("whole_number", name="moments", least=2, value=repr(moments))
        settings, extra = super()._read_settings(quality, network_settings)
        return settings, extra | {"moments": int(moments)}

    # Time inside the network runs from 0 to 1.
    def _moment(self, part):
        return self._sudden * torch.expm1(part * self._long)

    def _part(self, moment):
        return torch.log1p(moment / self._sudden) / self._long

    def _begin(self, network):
        super()._begin(network)
        layer, axes = network.layers[0], self.geometry.dimensions
        with torch.no_grad():
            # Every neuron also bends at a random moment.
            slopes, middle = torch.randn(layer.out_features, dtype=DTYPE), 2 * torch.rand(layer.out_features, dtype=DTYPE) - 1
            layer.weight[:, axes] = 1.5 * slopes
            layer.bias -= 1.5 * slopes * middle

    def _initial_slopes(self, places):
        with torch.device("cpu"), torch.enable_grad():
            given = [place.requires_grad_() for place in _tensor(places.T).unbind(0)]
            total = (self._initial(*given) + 0 * sum(given)).sum()
            slopes = torch.stack(torch.autograd.grad(total, given)).numpy()
        return _tensor(slopes)

    def _answer(self, network, *place):
        *place, moment = place
        out, later = self._initial(*place).clone(), moment > 0
        if not later.any():
            return out
        place, moment = [part[later] for part in place], moment[later]
        near, slopes = self._far(torch.stack(place, 1).detach().numpy(), moment.detach().numpy())
        # Whoever asks for the slopes of the answer gets the known ones.
        near = near + sum(slope * (part - part.detach()) for slope, part in zip(slopes.unbind(1), [*place, moment]))
        found = self._scale * network(*self._to_unit(*place), self._part(moment))
        if self._jumps or self._ramps:
            found[:, 1] += self._sharp(*place)[0]
        out[later] += (near.T * found[:, 1:]).sum(1) - torch.expm1(-moment / self._sudden) * found[:, 0]
        return out

    def _make_residual(self, *unit, outline_weight, equation_weight, placing, moments):
        """The balance of heat in cells, as without time, at several moments spread over all times."""
        axes = self.geometry.dimensions
        count = len(unit[0]) // moments
        if count < 10:
            fail("few_points", least=10 * moments, moments=moments)
        between = self._between()
        if self._fine is None or self._fine[0] is not placing:
            middles, sizes = placing.cut()
            self._fine = placing, sizes, None if middles is None or not self._far.walls else self._far.away(middles)
        _, sizes, away = self._fine
        parts = []
        for number, chance in enumerate(unit[axes][:moments].tolist()):
            part = (number + chance) / moments
            if away is not None:
                # Early on something happens near the outline only.
                reach = math.sqrt(4 * self._spread * self._sudden * math.exp(part * self._long))
                placing.lean(sizes * np.exp(-((away / reach) ** 2)), _NEAR)
            places = placing.spread(*(line[number * count : (number + 1) * count] for line in unit[:axes]))
            parts.append(self._slice(part, Cells(self.geometry, places, between), equation_weight / math.sqrt(moments)))
        if self._fixed:
            parts.append(self._outline(unit[axes][-1], outline_weight))
        return parts

    def _slice(self, part, cells, equation_weight):
        """The balance at one moment, `part` of the way through the network's time."""
        shape, width, scale = self.geometry, self._width, self._scale
        axes, ratio = shape.dimensions, (width / self._extent).tolist()
        moment = self._sudden * math.expm1(part * self._long)
        grown = -math.expm1(-moment / self._sudden)
        grows = math.exp(-moment / self._sudden) / self._sudden
        quick = 1 / ((moment + self._sudden) * self._long)  # how fast the network's time runs
        pace = width**2 / self._spread
        places = _tensor(cells.places.T)
        near, near_slopes, uneven = self._averages(cells, moment)
        near_slopes = near_slopes * _tensor([*[width] * axes, pace])[:, None]
        spots = [*self._to_unit(*places), torch.full_like(places[0], part)]
        known = self._initial_slopes(cells.places) * width / scale
        known = torch.cat([known, -self._source(*places)[None] * width**2 / (self.conductivity * scale)])
        if self._jumps or self._ramps:
            value, slopes = self._sharp(*places)
            known = known + value * near_slopes[0] / scale
            known[:axes] += near[0] * torch.stack(slopes) * width / scale

        def heat(network, share, piece):
            """What flows through each cell along each axis, and what stays there without being brought."""
            cut = balance.cuts[piece]
            at = slice(cells.at_once * cut[0], cells.at_once * (cut[-1] + 1))
            now, d = network.with_slopes(*(line[at] for line in spots))
            by, there = near_slopes[:, :, at], near[:, at]
            rows = []
            for k, rate in enumerate([*ratio, pace * quick]):
                row = grown * rate * d[k, :, 0] + known[k, at]
                rows.append(row + sum(there[j] * rate * d[k, :, 1 + j] + by[j, k] * now[:, 1 + j] for j in range(2)))
            rows[axes] = rows[axes] + pace * grows * now[:, 0]
            rows += [now[:, 1 + j] for j in kinds]
            return torch.stack(rows).unflatten(1, (-1, cells.at_once)).mean(2)

        kinds = sorted({kind for kind, _ in self._far.walls})
        load = np.zeros(len(cells.nodes))
        for faces, flux in self._fluxes:
            enters = flux * width**2 / scale * mesh.face_sizes(shape.nodes, faces) / axes
            np.add.at(load, cells.numbers[faces], -enters[:, None])
        held = cells.numbers[np.fromiter(self._fixed, int)]
        held = np.append(held[held >= 0], cells.border + np.arange(cells.between))
        # A miss that lasts a short time only does less harm.
        weight = equation_weight * _BALANCE * math.sqrt(moment / (moment + pace))
        balance = Balance(heat, "equation", cells, held, width, weight, (tuple(range(axes + 1 + len(kinds))),), True, load,
                          uneven=[pace * uneven[j] for j in kinds], stays=0 if self._fixed else pace / moment)
        return balance

    def _averages(self, cells, moment):
        """What is known near the outline, for the places in the cells.

        At first it changes much within one cell. So it is averaged over many places, in
        such a way that its products with anything that is linear in a cell come out right.
        """
        corners = cells.at_once
        # Once heat has come far, a cell needs fewer places.
        reach, cell = math.sqrt(4 * self._spread * moment), np.median(cells.size) ** (1 / (corners - 1))
        middles, basis = _small_places(corners, 6 - corners - (reach > 3 * cell))
        spots = (middles @ cells.nodes[cells.cells]).reshape(-1, corners - 1)

        basis = _tensor(basis)

        def average(numbers):
            return torch.einsum("...cs,sp->...cp", numbers.unflatten(-1, (-1, len(middles))), basis).flatten(-2)

        near, slopes = self._far(spots, moment)
        # The heat that stays goes more to the corners near the outline than to the others.
        uneven = slopes[:, -1].unflatten(-1, (-1, len(middles))) @ _tensor(middles - 1 / corners) / len(middles)
        return average(near), average(slopes), uneven.cpu().numpy()

    def _outline(self, chance, outline_weight):
        """The given temperatures, each place at several moments."""
        there, wanted = self._held_places()
        copies = max(1, round(400 / len(there)))
        there = np.tile(there, (copies, 1))
        places = _tensor(there.T)
        wanted = _tensor(np.tile(wanted, copies)) - self._initial(*places)
        when = (chance + torch.arange(len(wanted)) * 0.6180339887498949) % 1  # evenly spread
        grown = -torch.expm1(-self._moment(when) / self._sudden)
        near, _ = self._far(there, self._moment(when).cpu().numpy())
        if self._jumps or self._ramps:
            wanted = wanted - near[0] * self._sharp(*places)[0]
        wanted = wanted / self._scale
        fixed = [*self._to_unit(*places), when]

        def given(network, share, piece):
            now = network.with_slopes(*fixed)[0]
            value = grown * now[:, 0] + sum(near[j] * now[:, 1 + j] for j in range(2))
            return outline_weight * (value - wanted)[None] / math.sqrt(len(wanted))

        return Part(given, "outline", outline_weight)

    def _miss(self, values, reference):
        """The largest error among the moments, compared with how much the temperature varies at all."""
        spread = np.std(reference) or np.abs(reference).max() or 1.0
        errors = np.sqrt(((values - reference) ** 2).mean(1)) / spread
        self._errors = errors
        return float(errors.max()) if np.isfinite(errors).all() else math.inf

    def _notes(self):
        moments, notes = self.time * _CHECKED, super()._notes()
        later = np.maximum.accumulate(self._errors[::-1])[::-1]  # the largest error from each moment on
        for limit in (0.01, 0.05):
            fine = np.flatnonzero((later <= limit) & (_CHECKED <= 0.3))
            if len(fine) and later[0] > limit:
                return [text("fine_later", moment=f"{moments[fine[0]]:.4g}", error=percent(later[fine[0]])), *notes]
        return notes

    def _reference(self):
        """Linear finite elements in space, and in time a method of second order whose steps grow."""
        moments = self.time * _CHECKED
        rough, fine, change, faster = None, None, None, 2.5
        for level, (nodes, cells, fixed, fluxes) in enumerate(self._levels()):
            begins, source = self._initial(*_tensor(nodes.T)).numpy(), self._source(*_tensor(nodes.T)).numpy()
            rough, fine = fine, march(nodes, cells, self._spread, source / (self.density * self.heat_capacity), begins, fixed,
                                      [(faces, q * self._spread) for faces, q in fluxes], moments, 8 * 2**level)
            if rough is not None:
                before, change = change, self._mean_change(rough, fine).max()
                if before is not None and change:  # how much smaller the error gets each time
                    faster = min(max(before / change, 2.0), 4.0)
        used = np.setdiff1d(np.unique(cells), self._torn)
        spread = np.std(fine[:, used]) or np.abs(fine).max() or 1.0
        self._reference_doubt = float(change / spread / (faster - 1))
        self._finest = nodes, cells, fine
        return *(line[None] for line in nodes[used].T), moments[:, None], fine[:, used]


def march(nodes, cells, spread, source, begins, fixed, fluxes, moments, steps):
    """u_t = spread * laplacian(u) + source on cells, at the given moments.

    What is given on the outline holds from the first moment on. fluxes: [(faces, heat
    that enters divided by density * heat_capacity)]. steps: how many until each doubling of time.
    """
    size = mesh.measures(nodes, cells)
    good = size > 1e-6 * np.median(size)
    flat_cells, cells, size = cells[~good], cells[good], size[good]
    corners, count = cells.shape[1], len(nodes)

    def solver(matrix):
        if corners == 3:
            return splu(matrix.tocsc()).solve
        helper = diags(1 / matrix.diagonal())  # in solids elimination would take far more memory and time
        return lambda right: cg(matrix, right, rtol=1e-8, maxiter=5000, M=helper)[0]

    slopes = np.linalg.inv(np.concatenate([np.ones((len(cells), corners, 1)), nodes[cells]], axis=2))[:, 1:, :]
    where = np.repeat(cells, corners, axis=1).ravel(), np.tile(cells, corners).ravel()
    leads = coo_matrix(((spread * np.einsum("tki,tkj,t->tij", slopes, slopes, size)).ravel(), where), (count, count)).tocsr()
    share = (np.ones((corners, corners)) + np.eye(corners)) / (corners * (corners + 1))
    heaps = coo_matrix(((size[:, None, None] * share).ravel(), where), (count, count)).tocsr()
    if len(flat_cells):
        leads = leads + spread * mesh.ties(flat_cells, nodes[flat_cells], count)
        alone = np.setdiff1d(np.unique(flat_cells), cells)  # they weigh next to nothing
        heaps = heaps + coo_matrix((np.full(len(alone), 1e-3 * size.min()), (alone, alone)), (count, count))
    enters = heaps @ source
    for faces, values in fluxes:
        np.add.at(enters, faces, (values * mesh.face_sizes(nodes, faces) / faces.shape[1])[:, None])

    known, wanted = np.fromiter(fixed, int), np.fromiter(fixed.values(), float)
    free = np.setdiff1d(np.unique(np.vstack([cells, flat_cells])), known)
    inner_heaps, inner_leads = heaps[free][:, free], leads[free][:, free]
    enters = enters[free] - leads[free][:, known] @ wanted
    # The heat in the shape stays the same while the outline jumps to its temperature.
    u = begins[free] - solver(inner_heaps)(heaps[free][:, known] @ (wanted - begins[known]))

    # Two stages with the same matrix, exact to the second order, and calm after a sudden change (SDIRK2).
    part = 1 - 1 / math.sqrt(2)
    now, out, solved, last = 0.0, [], None, None
    first_doubling = moments[-1] * _SUDDEN
    for moment in moments:
        while now < moment * (1 - 1e-12):
            wish = first_doubling / steps * 2 ** math.floor(math.log2(max(now / first_doubling, 1.0)) + 1e-9)
            step = (moment - now) / math.ceil((moment - now) / wish - 1e-9)
            if last is None or abs(step / last - 1) > 1e-12:
                solved, last = solver(inner_heaps + part * step * inner_leads), step
            first = solved(enters - inner_leads @ u)
            second = solved(enters - inner_leads @ (u + (1 - part) * step * first))
            u = u + step * ((1 - part) * first + part * second)
            now += step
        whole = np.zeros(count)
        whole[free], whole[known] = u, wanted
        out.append(whole)
    return np.array(out)


@lru_cache
def _small_places(corners, cuts):
    """Many places in a cell that is cut a few times, as shares of its corners, and how much each counts for each of the usual places."""
    nodes, cells = np.vstack([np.zeros(corners - 1), np.eye(corners - 1)]), np.arange(corners)[None]
    for _ in range(cuts):
        nodes, cells, _ = mesh.refine(nodes, cells)
    middles = nodes[cells].mean(1)
    middles = np.column_stack([1 - middles.sum(1), middles])
    return middles, middles @ np.linalg.inv(SHARES[corners - 1]) * corners / len(middles)


def _soaks(away, moment, spread):
    """How far heat has come into a thick wall whose surface suddenly changes.

    Textbook answers for a given temperature and for a given flux (as a length): each with
    its slopes by the distance from the surface and by time.
    """
    root = np.sqrt(4 * spread * moment)
    z = away / root
    bell, value = np.exp(-(z**2)) / math.sqrt(math.pi), erfc(z)
    held = value, -2 * bell / root, bell * z / moment
    return held, (root * (bell - z * value), -value, 2 * spread * bell / root)


class _Near:
    """What the network gets to know: how the change at the outline spreads at first, as into a thick wall."""

    def __init__(self, problem, begins):
        self._problem = problem
        shape = problem.geometry
        changes = {node for node, value in problem._fixed.items() if abs(value - begins[node]) > 1e-3 * problem._scale}
        held = np.array([any(node in changes for node in face) and all(node in problem._fixed for node in face) for face in shape.faces.tolist()])
        entered = {tuple(face) for faces, flux in problem._fluxes for face, q in zip(faces.tolist(), flux) if q}
        entered = np.array([tuple(face) in entered for face in shape.faces.tolist()])
        self.walls = [(0, wall) for wall in self._smooth(held)] + [(1, wall) for wall in self._smooth(entered)]
        self._reach = float(self.away(shape.nodes[np.unique(shape.cells)]).max()) if self.walls else 1.0

    def _smooth(self, chosen):
        """The chosen faces, cut into walls without sharp corners."""
        shape = self._problem.geometry
        numbers = np.flatnonzero(chosen)
        beside, pairs = {}, []
        for index in numbers.tolist():
            face = sorted(shape.faces[index].tolist())
            for left_out in range(len(face)):  # what two neighbors share: a point, or an edge
                shared = tuple(face[:left_out] + face[left_out + 1 :])
                for other in beside.setdefault(shared, []):
                    if shape.normals[index] @ shape.normals[other] > 0.8:
                        pairs.append((index, other))
                beside[shared].append(index)
        pairs = np.array(pairs).reshape(-1, 2)
        size = len(shape.faces)
        wall = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (size, size)))[1][numbers]
        return [(shape.nodes[shape.faces[own]], shape.normals[own]) for own in (numbers[wall == one] for one in np.unique(wall))]

    def away(self, places):
        """The distance to the nearest place where something changes."""
        return np.min([_distance(places, *wall)[0] for _, wall in self.walls] or [np.full(len(places), 1e300)], axis=0)

    def __call__(self, places, moment):
        """Two numbers for each place, and their slopes along each axis and by time.

        moment: one for all places, or one for each.
        """
        problem, axes = self._problem, places.shape[1]
        rest, rest_slopes = np.ones(len(places)), np.zeros((axes + 1, len(places)))
        total, total_slopes = np.zeros(len(places)), np.zeros((axes + 1, len(places)))
        fast = 4 * problem._spread / (_FADES * self._reach) ** 2
        fade = np.exp(-fast * moment)
        reach = np.sqrt(4 * problem._spread * np.max(moment))
        for kind, wall in self.walls if np.max(fade) > 1e-9 else ():
            near, way = _distance(places, *wall, 5 * reach)
            value, by_distance, by_time = _soaks(near, moment, problem._spread)[kind]
            slopes = np.vstack([by_distance * way.T, by_time])
            if kind:
                total, total_slopes = total + value / problem._width, total_slopes + slopes / problem._width
            else:  # at a right corner this product is exact
                rest, rest_slopes = rest * (1 - value), rest_slopes * (1 - value) - rest * slopes
        # Later the change is felt everywhere, and distances have kinks: they fade out.
        values = np.stack([1 - rest * fade, total * fade])
        slopes = np.stack([-rest_slopes, total_slopes]) * fade
        slopes[:, axes] += fast * fade * np.stack([rest, -total])
        return _tensor(values), _tensor(slopes)


def _distance(places, faces, outward, limit=np.inf):
    """From places to the nearest of the faces, edges or triangles: how far, and in which direction it grows.

    Beyond the limit the distance is only known to be larger than that.
    """
    middles = faces.mean(1)
    size = np.linalg.norm(faces - middles[:, None], axis=2).max(1)
    away, close = cKDTree(middles).query(places, k=min(_CLOSE, len(faces)))
    away, close = away.reshape(len(places), -1), close.reshape(len(places), -1)
    near, slopes = away[:, 0].copy(), np.zeros(places.shape)
    here = near <= limit + size.max()
    foot, own = np.zeros(places.shape), np.zeros(len(places), int)
    near[here] = np.inf
    for distance, face in zip(away.T, close.T):
        # A face whose middle is too far away cannot be nearer than what is found.
        look = np.flatnonzero(here & (distance - size[face] < near))
        ends = faces[face[look]]
        for foot_here in ([_on_edge(places[look], ends)] if ends.shape[1] == 2 else _on_triangle(places[look], ends)):
            found = np.sqrt(_dot(places[look] - foot_here, places[look] - foot_here))
            better = found < near[look]
            near[look[better]], foot[look[better]], own[look[better]] = found[better], foot_here[better], face[look[better]]
    slopes[here] = (places - foot)[here] / np.maximum(near[here], 1e-300)[:, None]
    on_wall = here & (near < 1e-6 * size[own])
    slopes[on_wall] = -outward[own[on_wall]]
    return near, slopes


def _dot(one, two):
    return np.einsum("ij,ij->i", one, two)


def _on_edge(places, ends):
    """The nearest place on an edge, one edge for each place."""
    along = ends[:, 1] - ends[:, 0]
    share = np.clip(_dot(places - ends[:, 0], along) / _dot(along, along), 0, 1)
    return ends[:, 0] + share[:, None] * along


def _on_triangle(places, ends):
    """Places on a triangle one of which is the nearest: on its edges, and right below if that is inside."""
    found = [_on_edge(places, ends[:, pair]) for pair in ([0, 1], [1, 2], [2, 0])]
    one, two, way = ends[:, 1] - ends[:, 0], ends[:, 2] - ends[:, 0], places - ends[:, 0]
    a, b, c, d, e = _dot(one, one), _dot(one, two), _dot(two, two), _dot(way, one), _dot(way, two)
    flat = np.maximum(a * c - b**2, 1e-300)
    first, second = (c * d - b * e) / flat, (a * e - b * d) / flat
    inside = (first >= 0) & (second >= 0) & (first + second <= 1)
    below = ends[:, 0] + first[:, None] * one + second[:, None] * two
    return [*found, np.where(inside[:, None], below, found[0])]

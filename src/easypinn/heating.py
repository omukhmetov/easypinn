"""HeatingShape: how a flat or solid shape heats up and cools down.

density * heat_capacity * u_t = conductivity * (u_xx + u_yy + u_zz) + source

One network finds the temperature at all moments at once. It sees the logarithm of time, because
after a sudden change the temperature first changes fast and near the outline only.
"""

import copy
import math
import numbers
from dataclasses import replace
from functools import lru_cache, partial

import numpy as np
import torch
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import bicgstab, cg, splu
from scipy.spatial import cKDTree
from scipy.special import erfc, erfcx

from . import mesh
from .balance import SHARES, Balance, Cells, Part
from .inputs import DTYPE, at_home, field, require_finite
from .messages import fail, text
from .result import HeatingResult, percent
from .shape import _BALANCE, PoissonShape, _tensor
from .training import SOLID_HEATING_QUALITY

MOMENTS = {2: 16, 3: 10}  # at so many of them the balance is looked at together, usually: for flat shapes and for solids
_CHECKED = np.array([0.01, 0.02, 0.05, *np.arange(1, 11) / 10])  # shares of the time at which the answer is compared
_FADES = 0.7
_CLOSE = 12  # faces of a wall that are looked at for each place
_NEAR = 0.5  # share of the points that go where the change has come so far
_MOST_STEPS = 2000  # of the reference calculation, where a flow carries the heat
_LIVELY = 1.5
_SNAPSHOTS = 64  # the outline and the sources are looked at so often in each stage, and taken as even in between
_SWING = 1.5  # how much they may change in one stage, compared with their range
_MOST_STAGES = 20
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
        self._spread = self.conductivity / (self.density * self.heat_capacity)
        volume, border = mesh.measures(shape.nodes, shape.cells).sum(), mesh.face_sizes(shape.nodes, shape.faces).sum()
        self._width = shape.dimensions * volume / border
        self._usual = self._waviness, self._quality, self._extra_settings, self._scale
        self._stages = self._cut()
        self._looked_at = np.concatenate([start + (end - start) * _CHECKED for start, end in self._stages])
        if len(self._stages) > 1:
            self._networks = tuple(f"temperature@{number + 1}" for number in range(len(self._stages)))
        self._prepare(0.0, self.time)

    def _cut(self):
        """The stages of the calculation: a new one begins whenever something changes at once.

        A long swing up and down is cut too, so that each network has only a part of it to learn.
        """
        marks = sorted({0.0, self.time, *(moment for moment in self._switches if moment < self.time)})
        stages = []
        for start, end in zip(marks, marks[1:]):
            grid = _grid(start, end, 512)
            (_, groups, fluxes), source = self._over_grid(grid), self._sources(grid)
            tables = [np.array(list(group.values())) for group in groups if group] + [q for _, q in fluxes] + [source]
            swing = max(np.max(np.abs(np.diff(table, axis=1)).sum(1) / (np.ptp(table) or 1.0)) for table in tables)
            inner = np.linspace(start, end, max(math.ceil(swing / _SWING), 1) + 1)
            stages += zip(inner, inner[1:])
        if len(stages) > _MOST_STAGES:
            fail("many_stages", count=len(stages), most=_MOST_STAGES)
        return [(float(start), float(end)) for start, end in stages]

    def _over_grid(self, grid):
        """The given temperatures and fluxes, as in _levels(), each at all these moments."""
        shape = self.geometry

        def over(name, function, places):
            return np.stack([require_finite(name, function(*self._then(_tensor(places.T), moment))).numpy() for moment in grid], axis=1)

        groups = [dict(zip(members, over("temperature", function, shape.points[members]))) for members, function in self._changing[0]]
        fixed = {}
        for group in groups:
            for member, values in group.items():
                fixed.setdefault(member, values)
        if len(self._between_groups):
            groups.append({node: fixed[node] for node in np.unique(self._between_groups).tolist()})
        fluxes = [(faces, over("flux", function, shape.nodes[faces].mean(1)) / self.conductivity) for faces, function in self._changing[1]]
        return fixed, groups, fluxes

    def _sources(self, grid):
        places = _tensor(self.geometry.nodes.T)
        return np.stack([require_finite("source", self._source_over(*places, torch.full_like(places[0], moment))).numpy() for moment in grid], axis=1)

    def _prepare(self, start, end, initial=None):
        """Get ready for one stage. Its own time begins at 0."""
        shape = self.geometry
        self._waviness, self._quality, self._extra_settings, self._scale = self._usual
        self._start, self.time, self._initial = start, end - start, initial or self._initial
        begins = require_finite("initial", self._initial(*_tensor(shape.nodes.T))).numpy()
        self._sudden = self.time * _SUDDEN
        self._long = math.log1p(self.time / self._sudden)
        grid = _grid(start, end)
        fixed, groups, fluxes = self._outside = self._over_grid(grid)
        sources = self._sources(grid)
        self._moves = any(np.ptp(values) > 1e-12 * np.abs(values).max() for values in fixed.values()) or any(
            np.ptp(values, axis=1).max() > 1e-12 * np.abs(values).max() for values in (sources, *(q for _, q in fluxes)))
        self._even = bool(self._velocity) or self._moves  # whether time as it is matters as much as its logarithm
        # Jumps are measured where the temperatures on the outline differ most.
        most = int(np.ptp(np.array(list(fixed.values())), axis=0).argmax()) if fixed else 0
        self._value_groups = [{node: float(values[most]) for node, values in group.items()} for group in groups]
        self._fixed = {node: float(values[most]) for node, values in fixed.items()}
        self._torn = [node for node, values in fixed.items() if any(
            np.abs(group[node] - values).max() > 1e-9 * max(np.abs(values).max(), 1e-300) for group in groups if node in group)]

        # Rough size of the answer: the given temperatures, and what sources and fluxes can heat in this time.
        soaked = math.sqrt(4 * self._spread * self.time / math.pi)
        heated = max([float(np.abs(q).max()) * soaked for _, q in fluxes], default=0.0)
        entered = sum(float(np.abs(q).max(1) @ mesh.face_sizes(shape.nodes, faces)) for faces, q in fluxes) / mesh.measures(shape.nodes, shape.cells).sum()
        heated += (entered + float(np.abs(sources).max()) / self.conductivity) * self._spread * self.time
        if self._fixed:
            heated = min(heated, self._scale)
        everything = np.concatenate([begins, *fixed.values()])
        self._scale = max(float(np.ptp(everything)), heated) or 1.0
        self._find_jumps()
        pairs = [(fixed[i], fixed[j]) for i, j in self._jump_pairs + self._ramp_pairs]
        self._growth = [(there - here) / (there - here)[most] for here, there in pairs]
        # And time; where a flow carries the heat or the outline changes also time as it is.
        self._waviness = (*self._waviness, *[1.0] * (2 if self._even else 1))
        self._far, self._fine = _Near(self, begins), None
        if shape.dimensions == 3:
            self._quality = SOLID_HEATING_QUALITY
        flat = np.column_stack([np.ones(len(shape.nodes)), shape.nodes])
        waves = begins - flat @ np.linalg.lstsq(flat, begins, rcond=None)[0]
        if np.abs(waves).max() > 0.1 * self._scale:  # they take more cells
            self._quality = {name: replace(settings, points=2 * settings.points) for name, settings in self._quality.items()}
        self._rise = 0  # the start is known: nothing has to be switched on gently
        if shape.dimensions == 3:
            self._extra_settings = self._extra_settings | {"outline_weight": PoissonShape._extra_settings["outline_weight"]}
        if self._even:
            self._quality = busier(self._quality)

    def _read_settings(self, quality, network_settings):
        moments = network_settings.pop("moments", MOMENTS[2 if self._even else self.geometry.dimensions])
        if isinstance(moments, bool) or not isinstance(moments, numbers.Integral) or moments < 2:
            fail("whole_number", name="moments", least=2, value=repr(moments))
        settings, extra = super()._read_settings(quality, network_settings)
        return settings, extra | {"moments": int(moments)}

    # Time inside the network runs from 0 to 1.
    def _moment(self, part):
        return self._sudden * torch.expm1(part * self._long)

    def _part(self, moment):
        return torch.log1p(moment / self._sudden) / self._long

    def _spaced(self, share):
        """Moments for even numbers from 0 to 1. Half of them may be even in time as it is."""
        if not self._even:
            return share
        parts = np.linspace(0, 1, 1001)
        passed = np.expm1(parts * self._long) * self._sudden / self.time
        return np.interp(share, (parts + passed) / 2, parts)

    def _sharp_at(self, moment, *places):
        """The jumps on the outline at a moment, one for all places or one for each. Also how fast they grow."""
        if not self._moves:
            value, slopes = self._sharp(*places)
            return value, slopes, torch.zeros_like(value)
        share = moment.cpu().numpy() / self.time if isinstance(moment, torch.Tensor) else moment / self.time
        grid = np.linspace(0, 1, _SNAPSHOTS + 1)
        now = [_tensor(np.interp(share, grid, line)) for line in self._growth]
        value, slopes = self._sharp(*places, grown=now)
        piece = np.minimum(np.asarray(share * _SNAPSHOTS, int), _SNAPSHOTS - 1)
        rates = [_tensor(np.diff(line)[piece] * _SNAPSHOTS / self.time) for line in self._growth]
        return value, slopes, self._sharp(*places, grown=rates)[0]

    def _clocks(self, part):
        """What the network sees of time."""
        return [part, self._moment(part) / self.time] if self._even else [part]

    def _begin(self, network):
        super()._begin(network)
        layer, axes = network.layers[0], self.geometry.dimensions
        with torch.no_grad():
            # Every neuron also bends at a random moment.
            slopes, middle = torch.randn(layer.out_features, dtype=DTYPE), 2 * torch.rand(layer.out_features, dtype=DTYPE) - 1
            layer.weight[:, axes] = 1.5 * slopes
            layer.bias -= 1.5 * slopes * middle
            if self._even:
                half = torch.rand(layer.out_features, dtype=DTYPE) < 0.5  # these look at time as it is
                layer.weight[half, axes + 1] = _LIVELY * slopes[half]
                layer.bias[half] += (1.5 - _LIVELY) * (slopes * middle)[half]
                layer.weight[half, axes] = 0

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
        found = self._scale * network(*self._to_unit(*place), *self._clocks(self._part(moment)))
        if self._jumps or self._ramps:
            found[:, 1] += self._sharp_at(moment.detach(), *place)[0]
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
            self._fine = placing, sizes, None if middles is None or not self._far.walls else self._far.busy(middles)
        _, sizes, busy = self._fine
        parts = []
        for number, chance in enumerate(unit[axes][:moments].tolist()):
            part = float(self._spaced(min((number + chance) / (moments - 0.5), 1.0)))  # often right at the end
            if busy is not None:
                # Early on something happens near the outline only.
                placing.lean(sizes * busy(self._sudden * math.exp(part * self._long)), _NEAR)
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
        near, near_slopes = self._averages(cells, moment)
        near_slopes = near_slopes * _tensor([*[width] * axes, pace])[:, None]
        spots = [*self._to_unit(*places), *self._clocks(torch.full_like(places[0], part))]
        drift = torch.stack(self._drift(*places)) * width if self._velocity else None
        known = self._initial_slopes(cells.places) * width / scale
        known = torch.cat([known, -self._source_over(*self._then(places, self._start + moment))[None] * width**2 / (self.conductivity * scale)])
        if self._jumps or self._ramps:
            value, slopes, faster = self._sharp_at(moment, *places)
            known = known + value * near_slopes[0] / scale
            known[axes] += near[0] * faster * pace / scale
            known[:axes] += near[0] * torch.stack(slopes) * width / scale

        def heat(network, share, piece):
            """What flows through each cell along each axis, and what stays there without being brought."""
            cut = balance.cuts[piece]
            at = slice(cells.at_once * cut[0], cells.at_once * (cut[-1] + 1))
            now, d = network.with_slopes(*(line[at] for line in spots))
            by, there = near_slopes[:, :, at], near[:, at]
            rows = []
            if self._even:
                d = torch.cat([d[:axes], (d[axes] + d[axes + 1] / (quick * self.time))[None]])
            for k, rate in enumerate([*ratio, pace * quick]):
                row = grown * rate * d[k, :, 0] + known[k, at]
                rows.append(row + sum(there[j] * rate * d[k, :, 1 + j] + by[j, k] * now[:, 1 + j] for j in range(2)))
            rows[axes] = rows[axes] + pace * grows * now[:, 0]
            if drift is not None:
                rows[axes] = rows[axes] + share * sum(speed * slope for speed, slope in zip(drift[:, at], rows))
            return cells.means(torch.stack(rows))

        load = np.zeros(len(cells.nodes))
        for faces, flux in self._outside[2]:
            enters = _between(flux, moment / self.time) * width**2 / scale * mesh.face_sizes(shape.nodes, faces) / axes
            np.add.at(load, cells.numbers[faces], -enters[:, None])
        held = cells.numbers[np.fromiter(self._fixed, int)]
        held = np.append(held[held >= 0], cells.border + np.arange(cells.between))
        # A miss that lasts a short time only does less harm.
        weight = equation_weight * _BALANCE * math.sqrt(moment / (moment + pace))
        carried = None if drift is None else drift.unflatten(1, (-1, cells.at_once)).mean(2).cpu().numpy()
        balance = Balance(heat, "equation", cells, held, width, weight, (tuple(range(2 * axes + 1)),), True, load, carried,
                          uneven=cells.gives, stays=0 if self._fixed else pace / moment)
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
        return average(near), average(slopes)

    def _outline(self, chance, outline_weight):
        """The given temperatures, each place at several moments."""
        there, wanted = self._held_places(self._outside[1])
        copies = max(1, round(400 / len(there)))
        there = np.tile(there, (copies, 1))
        places = _tensor(there.T)
        when = (chance + torch.arange(len(there)) * 0.6180339887498949) % 1  # evenly spread
        if self._moves:
            when = _tensor(self._spaced(when.cpu().numpy()))
        wanted = _tensor(_between(np.tile(wanted, (copies, 1)), self._moment(when).cpu().numpy() / self.time)) - self._initial(*places)
        grown = -torch.expm1(-self._moment(when) / self._sudden)
        near, _ = self._far(there, self._moment(when).cpu().numpy())
        if self._jumps or self._ramps:
            wanted = wanted - near[0] * self._sharp_at(self._moment(when), *places)[0]
        wanted = wanted / self._scale
        fixed = [*self._to_unit(*places), *self._clocks(when)]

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
        moments, notes = self._looked_at, super()._notes()
        later = np.maximum.accumulate(self._errors[::-1])[::-1]  # the largest error from each moment on
        for limit in (0.01, 0.05):
            fine = np.flatnonzero((later <= limit) & (moments <= 0.3 * self.time))
            if len(fine) and later[0] > limit:
                return [text("fine_later", moment=f"{moments[fine[0]]:.4g}", error=percent(later[fine[0]])), *notes]
        return notes

    def _train(self, settings, extra, seed):
        """One network for each stage. Each begins with what the one before has found."""
        if len(self._stages) == 1:
            return super()._train(settings, extra, seed)
        answers, histories, initial = [], {}, self._initial
        for name, (start, end) in zip(self._networks, self._stages):
            stage = copy.copy(self)
            stage._stages, stage._networks = [(start, end)], (name,)
            stage._prepare(start, end, initial)
            _, answer, history = stage._train(settings, extra, seed)
            answers.append(answer)
            histories |= history
            initial = partial(at_home, partial(_at_the_end, answer, stage.time))
        starts = torch.tensor([start for start, _ in self._stages], dtype=DTYPE)

        def function(*place):
            stage = torch.searchsorted(starts, place[-1].contiguous(), right=True) - 1
            out = torch.zeros_like(place[0])
            for number, answer in enumerate(answers):
                here = stage == number
                if here.any():
                    out[here] = answer(*(part[here] for part in place[:-1]), place[-1][here] - starts[number])
            return out

        return self, function, histories

    def _reference(self):
        """Linear finite elements in space, and in time a method of second order whose steps grow."""
        nodes, cells, fine = self._march(_CHECKED)
        used = np.setdiff1d(np.unique(cells), self._torn)
        self._finest = nodes, cells, fine
        return *(line[None] for line in nodes[used].T), self._looked_at[:, None], fine[:, used]

    def _march(self, shares, most=None):
        """The classical answer at these shares of each stage: nodes, cells and a row for each moment. most: how many sizes of cells."""
        stages = []
        for start, end in self._stages:
            grid = _grid(start, end)
            stages.append((end - start, grid, self._over_grid(grid)))
        rough, fine, change, faster = None, None, None, 2.5
        for level, versions in enumerate(zip(*(self._levels(given) for _, _, given in stages))):
            (nodes, cells, _, _), places = versions[0], _tensor(versions[0][0].T)
            given = []
            for (length, grid, _), (_, _, fixed, fluxes) in zip(stages, versions):
                source = np.stack([self._source_over(*places, torch.full_like(places[0], moment)).numpy() for moment in grid], axis=1)
                given.append((length, source / (self.density * self.heat_capacity), fixed, [(faces, q * self._spread) for faces, q in fluxes]))
            rough, fine = fine, march(nodes, cells, self._spread, self._initial(*places).numpy(), given, shares, 8 * 2**level,
                                      self._reference_drift(nodes))
            if rough is not None:
                before, change = change, self._mean_change(rough, fine).max()
                if before is not None and change:  # how much smaller the error gets each time
                    faster = min(max(before / change, 2.0), 4.0)
            if level + 1 == most:
                break
        if change:
            used = np.setdiff1d(np.unique(cells), self._torn)
            spread = np.std(fine[:, used]) or np.abs(fine).max() or 1.0
            self._reference_doubt = float(change / spread / (faster - 1))
        return nodes, cells, fine


def busier(quality):
    """The usual settings where a flow carries the heat or the outline changes: that takes more cells and more steps."""
    return {name: replace(settings, points=2 * settings.points, newton_steps=3 * settings.newton_steps // 2) for name, settings in quality.items()}


def _at_the_end(answer, moment, *places):
    return answer(*places, torch.full_like(places[0], moment))


def _grid(start, end, parts=_SNAPSHOTS):
    """Even moments from start to end, the last one just before it: something else may begin there."""
    grid = np.linspace(start, end, parts + 1)
    grid[-1] -= 1e-9 * (end - start)
    return grid


def _between(table, share):
    """What a table with a column for each moment of a grid gives in between. share: 0 at the first column, 1 at the last."""
    place = np.clip(share, 0, 1) * (table.shape[1] - 1)
    left = np.minimum(place.astype(int) if isinstance(place, np.ndarray) else int(place), table.shape[1] - 2)
    if isinstance(place, np.ndarray):
        rows = np.arange(len(table))
        return table[rows, left] * (left + 1 - place) + table[rows, left + 1] * (place - left)
    return table[:, left] * (left + 1 - place) + table[:, left + 1] * (place - left)


def march(nodes, cells, spread, begins, stages, shares, steps, drift=None):
    """u_t + spread * drift . grad(u) = spread * laplacian(u) + source on cells.

    stages: for each its length, and for each moment of a grid in it a column of the source at the nodes,
    of the given temperatures, {node: values}, and of the heat that enters divided by density * heat_capacity,
    [(faces, values)]. The answer is given at these shares of each stage, the last one its end.
    steps: how many until each doubling of time.
    """
    size = mesh.measures(nodes, cells)
    good = size > 1e-6 * np.median(size)
    flat_cells, cells, size = cells[~good], cells[good], size[good]
    corners, count = cells.shape[1], len(nodes)

    def solver(matrix):
        if corners == 3:
            return splu(matrix.tocsc()).solve
        helper = diags(1 / matrix.diagonal())  # in solids elimination would take far more memory and time
        search = cg if drift is None else bicgstab
        return lambda right: search(matrix, right, rtol=1e-8, maxiter=5000, M=helper)[0]

    slopes = np.linalg.inv(np.concatenate([np.ones((len(cells), corners, 1)), nodes[cells]], axis=2))[:, 1:, :]
    where = np.repeat(cells, corners, axis=1).ravel(), np.tile(cells, corners).ravel()
    leads = coo_matrix(((spread * np.einsum("tki,tkj,t->tij", slopes, slopes, size)).ravel(), where), (count, count)).tocsr()
    share = (np.ones((corners, corners)) + np.eye(corners)) / (corners * (corners + 1))
    heaps = coo_matrix(((size[:, None, None] * share).ravel(), where), (count, count)).tocsr()
    calm, longest = heaps, math.inf  # the longest step
    if drift is not None:
        speed = drift(nodes[cells].mean(1))
        along, delay = mesh.upwind(speed, slopes)
        carried = (along[:, None, :] / corners + delay[:, None, None] * along[:, :, None] * along[:, None, :]) * (spread * size)[:, None, None]
        leads = leads + coo_matrix((carried.ravel(), where), (count, count)).tocsr()
        leans = np.repeat((delay * size / corners)[:, None] * along, corners, axis=1)
        heaps = heaps + coo_matrix((leans.ravel(), where), (count, count)).tocsr()
        # The flow should not pass more than one cell at once.
        longest = max(1 / (spread * np.quantile(np.abs(along).sum(1) / 2, 0.9) + 1e-300), sum(length for length, *_ in stages) / _MOST_STEPS)
    if len(flat_cells):
        leads = leads + spread * mesh.ties(flat_cells, nodes[flat_cells], count)
        alone = np.setdiff1d(np.unique(flat_cells), cells)  # they weigh next to nothing
        weight = coo_matrix((np.full(len(alone), 1e-3 * size.min()), (alone, alone)), (count, count))
        heaps, calm = heaps + weight, calm + weight
    known = np.fromiter(stages[0][2], int)
    free = np.setdiff1d(np.unique(np.vstack([cells, flat_cells])), known)
    inner_heaps, inner_leads, from_known = heaps[free][:, free], leads[free][:, free], heaps[free][:, known]
    calm_solver, calm_known = solver(calm[free][:, free]), calm[free][:, known]

    # Two stages with the same matrix, exact to the second order, and calm after a sudden change (SDIRK2).
    part = 1 - 1 / math.sqrt(2)
    out, u, on_outline = [], begins[free], begins[known]
    for length, source, fixed, fluxes in stages:
        wanted = np.array(list(fixed.values())).reshape(len(known), source.shape[1])
        enters = heaps @ source
        for faces, values in fluxes:
            np.add.at(enters, faces, (values * mesh.face_sizes(nodes, faces)[:, None] / faces.shape[1])[:, None])
        enters = enters[free] - leads[free][:, known] @ wanted
        moves = np.ptp(enters, axis=1).any() or np.ptp(wanted, axis=1).any()
        pull = from_known @ np.diff(wanted, axis=1) * (source.shape[1] - 1) / length  # the outline takes the heat near it along

        def right(moment):
            if not moves:
                return enters[:, 0]
            share = moment / length
            return _between(enters, share) - pull[:, min(int(share * pull.shape[1]), pull.shape[1] - 1)]

        # The heat in the shape stays the same while the outline jumps to its temperature.
        u = u - calm_solver(calm_known @ (wanted[:, 0] - on_outline))
        now, solved, last, first_doubling = 0.0, None, None, length * _SUDDEN
        slowest = min(longest, length / (8 * steps)) if moves else longest
        for moment in length * shares:
            while now < moment * (1 - 1e-12):
                wish = min(first_doubling / steps * 2 ** math.floor(math.log2(max(now / first_doubling, 1.0)) + 1e-9), slowest)
                step = (moment - now) / math.ceil((moment - now) / wish - 1e-9)
                if last is None or abs(step / last - 1) > 1e-12:
                    solved, last = solver(inner_heaps + part * step * inner_leads), step
                first = solved(right(now + part * step) - inner_leads @ u)
                second = solved(right(now + step) - inner_leads @ (u + (1 - part) * step * first))
                u = u + step * ((1 - part) * first + part * second)
                now += step
            whole = np.zeros(count)
            on_outline = _between(wanted, moment / length)
            whole[free], whole[known] = u, on_outline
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


def _carries(away, moment, spread, speed):
    """The same for a given temperature if everything moves away from the surface, or toward it with a speed below 0.

    One more slope tells what a higher speed changes.
    """
    root = np.sqrt(4 * spread * moment)
    front, back = (away - speed * moment) / root, (away + speed * moment) / root
    bell = np.exp(-(front**2)) / math.sqrt(math.pi)
    thin = np.exp(np.minimum(speed * away / spread, 0)) * erfc(np.minimum(back, 0))  # where the other form is too large
    other = np.where(back > 0, math.sqrt(math.pi) * bell * erfcx(np.maximum(back, 0)), thin)
    return ((erfc(front) + other) / 2, speed * other / (2 * spread) - 2 * bell / root, bell * away / (root * moment)), away * other / (2 * spread)


class _Near:
    """What the network gets to know: how the change at the outline spreads at first, as into a thick wall."""

    def __init__(self, problem, begins):
        self._problem = problem
        shape = problem.geometry
        changes = {node for node, values in problem._outside[0].items() if np.abs(values - begins[node]).max() > 1e-3 * problem._scale}
        held = np.array([any(node in changes for node in face) and all(node in problem._fixed for node in face) for face in shape.faces.tolist()])
        entered = {tuple(face) for faces, flux in problem._outside[2] for face, q in zip(faces.tolist(), flux) if q.any()}
        entered = np.array([tuple(face) in entered for face in shape.faces.tolist()])
        self.walls = [(0, wall) for wall in self._smooth(held)] + [(1, wall) for wall in self._smooth(entered)]
        self._ways = [self._way(kind, *wall) for kind, wall in self.walls]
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

    def _way(self, kind, faces, outward):
        """The direction into the shape if a flow crosses this wall."""
        problem = self._problem
        if kind or not problem._velocity:
            return None
        size = np.linalg.norm(np.diff(faces, axis=1)[:, 0], axis=1) ** (faces.shape[1] - 1)
        way = -(size @ outward) / size.sum()
        speed = np.abs(self._speed(faces.mean(1), way)[0]).max()
        return way / np.linalg.norm(way) if np.linalg.norm(way) > 0.8 and speed * problem._width > 1e-3 * problem._spread else None

    def _speed(self, places, way):
        """How fast the flow goes that way, and the slopes of that along each axis."""
        with torch.device("cpu"), torch.enable_grad():
            given = [place.requires_grad_() for place in _tensor(places.T).unbind(0)]
            speed = sum(part(*given) * share for part, share in zip(self._problem._velocity, way.tolist())) + 0 * sum(given)
            return speed.detach().numpy(), torch.stack(torch.autograd.grad(speed.sum(), given)).numpy()

    def away(self, places):
        """The distance to the nearest place where something changes."""
        return np.min([_distance(places, *wall)[0] for _, wall in self.walls] or [np.full(len(places), 1e300)], axis=0)

    def busy(self, places):
        """For these places a function of the moment: 1 where the change has just arrived, less elsewhere."""
        known = [(_distance(places, *wall)[0], 0.0 if way is None else np.maximum(self._speed(places, way)[0], 0))
                 for (_, wall), way in zip(self.walls, self._ways)]
        return lambda moment: np.max([np.exp(-((away - speed * moment) ** 2) / (4 * self._problem._spread * moment))
                                      for away, speed in known], axis=0)

    def __call__(self, places, moment):
        """Two numbers for each place, and their slopes along each axis and by time.

        moment: one for all places, or one for each.
        """
        problem, axes = self._problem, places.shape[1]
        moment = np.maximum(moment, 1e-9 * problem.time)
        rest, rest_slopes = np.ones(len(places)), np.zeros((axes + 1, len(places)))
        total, total_slopes = np.zeros(len(places)), np.zeros((axes + 1, len(places)))
        fast = 4 * problem._spread / (_FADES * self._reach) ** 2
        fade = np.exp(-fast * moment)
        reach = np.sqrt(4 * problem._spread * np.max(moment))
        for (kind, wall), through in zip(self.walls, self._ways) if np.max(fade) > 1e-9 else ():
            if through is None:
                near, way = _distance(places, *wall, 5 * reach)
                value, by_distance, by_time = _soaks(near, moment, problem._spread)[kind]
                slopes = np.vstack([by_distance * way.T, by_time])
            else:
                speed, faster = self._speed(places, through)
                near, way = _distance(places, *wall, 5 * reach + max(speed.max(), 0) * np.max(moment))
                (value, by_distance, by_time), by_speed = _carries(near, moment, problem._spread, speed)
                slopes = np.vstack([by_distance * way.T + by_speed * faster, by_time])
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

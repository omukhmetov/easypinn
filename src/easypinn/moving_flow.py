"""MovingFlow: how a flat flow starts and changes with time.

The time is cut into stages. For each one network finds the flow at several moments of it at once. Between
them the answer is a polynomial of time, and at each of them the forces have to be in balance with what speeds
the fluid up (the method of Radau, which is exact to a high order and calm). A stage begins with what the one
before has found.
"""

import copy
import math
import numbers
from dataclasses import replace
from functools import partial

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix

from . import mesh
from .flow import _LEVEL, _LOOSE, FlowShape, _tensor
from .messages import fail, text
from .result import MovingFlowResult, percent
from .inputs import DTYPE, require_finite, switches
from .moving_fluid import MovingFluid
from .training import EVENLY, MOVING_FLOW_QUALITY, train
from .warm_flow import WarmFlow

_CHECKED = np.array([0.02, 0.05, *np.arange(1, 11) / 10])  # shares of the time at which the answer is compared
_LONG = 1.5  # a stage: how often the fluid passes the usual width in it
_MOST_STAGES = 20
_GROWS = 3.5  # how much later a stage may end than it began, counted from the last sudden change
_SNAPSHOTS = 32  # the outline is looked at so often between two sudden changes, and taken as even in between


class MovingFlow(FlowShape):
    """What a FlowShape becomes when it is given `time`."""

    time_dependent = True
    _result_type = MovingFlowResult
    _quality = MOVING_FLOW_QUALITY
    _finds = (("stream", "pressure"),)  # what each network of a stage finds, at each of its moments
    _order = "stream", "pressure", "temperature"  # of the answers, for those who ask
    _moments = 4  # of each stage, at which the forces are looked at
    _starts = 1  # how many times more steps the first stage takes: nothing is known yet, and the flow changes most
    _own_steps = False
    _now = 0.0
    _turn, _now_known = 0, ()  # which network of the stage learns, and those that are finished

    def _hold(self, motion):
        given = [(f"{name}: {key}", value) for name, moves in motion.items() for key, value in moves.items() if not isinstance(value, bool)]
        self._switches = sorted({0.0, *(moment for name, value in given for moment in switches(name, value) if moment < self.time)})
        self._tables, everything = [], []
        for start, end in zip(self._switches, [*self._switches[1:], self.time]):
            grid = np.linspace(start, end, _SNAPSHOTS + 1)
            grid[-1] -= 1e-9 * (end - start)
            table = []
            for self._now in grid:
                super()._hold(motion)
                table.append(self._edge_values)
                if len(table) == 1 and not self._changes(motion):
                    break
            everything.append(np.array(table))
            self._tables.append((start, end, CubicSpline(grid, table) if len(table) > 1 else lambda moment, table=table: table[0]))
        everything = np.concatenate(everything)
        self._edge_values = everything[np.linalg.norm(everything, axis=3).max((1, 2)).argmax()]

    @property
    def _variables(self):
        return (*self.geometry.axes, "t")

    def _given(self, name, function, places):
        return require_finite(name, function(*_tensor(places.T), torch.full((len(places),), self._now, dtype=DTYPE))).numpy()

    def _changes(self, motion):
        return any(isinstance(value, str) and "t" in value or callable(value) or isinstance(value, dict)
                   for moves in motion.values() for value in moves.values() if not isinstance(value, bool))

    def _outline_at(self, moment):
        """The velocity on the outline."""
        return self._smooth(self._tables, moment, 0.0)

    def _smooth(self, tables, moment, before):
        """What is given on the outline at a moment, `before` at the start: a sudden change of it takes a short time."""
        for start, end, table in tables:
            now = min(moment, end)
            share = min((now - start) / self.starts_in, 1.0)
            before = before + (table(now) - before) * share**2 * (3 - 2 * share)
            if moment <= end:
                break
        return before

    def _over_time(self, starts_in):
        passes = self._width / self._speed
        self.starts_in = min(passes, 0.1 * self.time) if starts_in is None else starts_in
        marks = [*self._changes_at(), self.time]
        most = max(_LONG * passes, self.time / _MOST_STAGES)
        self._stages = []
        for start, end in zip(marks, marks[1:]):
            # The time in which something changes at once is a stage of its own.
            settled = min(start + self.starts_in, end)
            self._stages.append((start, settled))
            if settled > end - 1e-9 * self.time:
                continue
            # Soon after a change the flow alters quickly, later ever more slowly: the stages grow.
            first, last = settled - start, end - start
            grows, ends = max(_GROWS, (last / first) ** 0.25), [first]
            while ends[-1] < last * (1 - 1e-9):
                ends.append(ends[-1] + min(ends[-1] * (grows - 1), most))
            inner = settled + (np.array(ends) - first) * (last - first) / (ends[-1] - first)
            inner[-1] = end
            self._stages += zip(inner[:-1].tolist(), inner[1:].tolist())
        if len(self._stages) > _MOST_STAGES + 2 * len(marks):
            fail("many_stages", count=len(self._stages), most=_MOST_STAGES)
        self._networks = tuple(f"{'flow' if names[0].startswith('stream') else names[0]}@{k + 1}" for k in range(len(self._stages)) for names in self._finds)

    def _changes_at(self):
        return self._switches

    def _stretch(self):
        """How wavy the answer of the network that learns now may be along each of its inputs."""
        return self._waviness

    def _begin(self, network):
        super()._begin(network)
        if not self._earlier:
            return
        with torch.no_grad():  # begin with what the last network has seen, and with the last pressure
            old = self._earlier[-1][self._turn]
            for ours, theirs in zip(network.layers[:-1], old.layers[:-1]):
                ours.weight.copy_(theirs.weight)
                ours.bias.copy_(theirs.bias)
            moments, names = len(self._parts), self._finds[self._turn]
            if "pressure" in names:
                first = names.index("pressure") * moments
                network.layers[-1].weight[first : first + moments] = old.layers[-1].weight[first + moments - 1]
                network.layers[-1].bias[first : first + moments] = old.layers[-1].bias[first + moments - 1]

    def _make_residual(self, *unit, placing, **weights):
        moments = len(self._parts)
        count = len(unit[0]) // moments
        parts, usual, network = [], self._edge_values, self._network
        start, end = self._stage
        for number, part in enumerate(self._parts):
            self._set_moment(start + part * (end - start))
            moment = _Moment(self, None, number)
            self._network = moment.of(network)
            now = self._parts_now(*(line[number * count : (number + 1) * count] for line in unit[: self.geometry.dimensions]), placing=placing, **weights)
            parts += [_at(moment, one, math.sqrt(moments)) for one in map(self._with_storage, now)]
        self._edge_values, self._network = usual, network
        return parts

    def _parts_now(self, *unit, **settings):
        """What is looked at for one moment."""
        return super()._make_residual(*unit, **settings)

    def _set_moment(self, moment):
        self._edge_values = self._outline_at(moment)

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
            means, tilts = cells.kept(heavy * torch.stack([network.faster[1] * ratio[1], -network.faster[0] * ratio[0]]))
            return torch.cat([pushed[:3], means + pushed[3:] if len(pushed) > 3 else means, tilts])

        return balance.with_storage(forces, (3, 4), self.density * self._width**2 / (self.viscosity * (end - start)), ease=0.0)

    def _read_settings(self, quality, network_settings):
        moments = network_settings.pop("moments", self._moments)
        if isinstance(moments, bool) or not isinstance(moments, numbers.Integral) or not 2 <= moments <= 6:
            fail("few_moments", least=2, most=6, value=repr(moments))
        settings, extra = super()._read_settings(quality, network_settings)
        if settings.points < 100 * moments:
            fail("few_points", least=100 * moments, moments=moments)
        return settings, extra | {"moments": int(moments)}

    def solve(self, quality="normal", seed=0, quiet=False, heat=None, **network_settings):
        """Train a network for each stage in time, and one more for the heat if it does not move the fluid.

        The settings are the same as for a steady flow. After the first stage each network takes half of the steps.
        moments: at how many moments of each stage the forces are looked at. heat={"neurons": 40}
        sets the networks for the temperature apart.
        """
        manual = dict(network_settings)
        self._own_steps = "newton_steps" in manual  # the user has decided how many
        settings, extra = self._read_settings(quality, manual)
        if heat is not None and not isinstance(heat, dict):
            fail("heat_settings")
        if heat and len(self._finds) == 1:
            fail("one_network")
        warm = self._read_settings(quality, network_settings | (heat or {})) if heat else (settings, extra)
        if not quiet:
            print(self._announce(settings), flush=True)
        histories = self._learn([(settings, extra), warm], seed)
        errors = self._compare(self._reference())
        result = self._result_type(self, None, None, errors)
        result.history = histories
        if not quiet:
            print(result.message())
            for note in self._notes() + result.stops():
                print(note)
        return result

    def _learn(self, settings, seed):
        self._earlier, histories = [], {}  # for each stage that is done its networks
        names_left = iter(self._networks)
        for number, self._stage in enumerate(self._stages):
            self._now_known = []
            before = self._stages[number - 1] if number else (0, 0)
            # The network goes on from the last stage. After a change, or in a longer stage, little of that fits.
            goes_on = self._stage[0] not in self._changes_at() and np.ptp(self._stage) < 1.01 * np.ptp(before)
            for self._turn, names in enumerate(self._finds):
                use, extra = settings[self._turn]
                extra = dict(extra)
                self._parts, self._rates = radau(extra.pop("moments"))
                if self._known_flow and not self._turn:  # found before, for another heat
                    self._now_known.append(self._known_flow[number])
                    histories[next(names_left)] = self._known_flow[number].history
                    continue
                if not number and not self._own_steps:
                    use = replace(use, newton_steps=self._starts * use.newton_steps)
                if goes_on:
                    use = replace(use, newton_steps=max(use.newton_steps // 2, 1))
                network = train(partial(self._make_residual, **extra), use, seed, self._stretch(), outputs=len(names) * len(self._parts),
                                begin=self._begin, rise=0.0, evenly=1.0 if self._turn else EVENLY)
                self._now_known.append(network)
                histories[next(names_left)] = network.history
            self._earlier.append(self._now_known)
        self._found_flow = [networks[0] for networks in self._earlier]
        return histories

    def _compare(self, reference):
        """The largest error of each quantity among the moments, compared with how large it is at all."""
        places, corners, used, velocity, pressure, warmth = reference
        real, axes = np.concatenate([used, np.arange(corners, len(places))]), self.geometry.dimensions
        found = []
        with torch.no_grad():
            for moment in _CHECKED * self.time:
                found.append(torch.stack(self.everything(moment, *_tensor(places.T))).numpy())
        found = np.array(found)
        size = max(np.sqrt((velocity[:, real] ** 2).sum(2).mean()), self._least * self._speed)
        self._errors = {"velocity": np.sqrt(((found[:, :axes, real].transpose(0, 2, 1) - velocity[:, real]) ** 2).sum(2).mean(1)) / size}
        pushed, right = found[:, axes, self._pressure_places], pressure[:, self._pressure_places]
        if self._closed:  # only differences of pressure mean anything here
            pushed, right = pushed - pushed.mean(1, keepdims=True), right - right.mean(1, keepdims=True)
        spread = max(np.sqrt(((right - right.mean(1, keepdims=True)) ** 2).mean()), _LEVEL * self._force)
        self._errors["pressure"] = np.sqrt(((pushed - right) ** 2).mean(1)) / spread
        if warmth is not None:
            real = np.setdiff1d(real, self._heated._torn)
            spread = np.std(warmth[:, real]) or 1.0
            self._errors["temperature"] = np.sqrt(((found[:, axes + 1, real] - warmth[:, real]) ** 2).mean(1)) / spread
        return {name: float(errors.max()) if np.isfinite(errors).all() else math.inf for name, errors in self._errors.items()}

    def _notes(self):
        notes, worst = super()._notes(), np.max(list(self._errors.values()), axis=0)
        later = np.maximum.accumulate(worst[::-1])[::-1]  # the largest error from each moment on
        for limit in (0.01, 0.05):
            fine = np.flatnonzero((later <= limit) & (_CHECKED <= 0.5))
            if len(fine) and later[0] > limit:
                notes = [text("fine_later", moment=f"{_CHECKED[fine[0]] * self.time:.4g}", error=percent(later[fine[0]])), *notes]
                break
        return [text("starts_in", time=f"{self.starts_in:.3g}"), *notes]

    _keeps = ("stream",)  # what lasts from stage to stage

    def _start_state(self, places):
        """What lasts, at the start of this stage, with its derivatives, in the network's units."""
        out = self._first_state(places)
        for networks in self._earlier:
            for names, network in zip(self._finds, networks):
                now, d = network.with_second_derivatives(*places)
                ends = torch.cat([now[None], d]).unflatten(2, (len(names), -1))[..., -1]
                for k, name in enumerate(names):
                    if name in self._keeps:
                        out[name] = out[name] + ends[:, :, k]
        return out

    def _first_state(self, places):
        return {"stream": torch.zeros(6, len(places[0]), dtype=DTYPE)}

    def everything(self, moment, *place):
        """Velocity, pressure (and temperature) at one moment."""
        places = self._to_unit(*place)
        number = min(sum(end * (1 + 1e-12) < moment for _, end in self._stages), len(self._stages) - 1)
        start, end = self._stages[number]
        kept = self._earlier, self._now_known
        self._earlier, self._now_known = kept[0][:number], kept[0][number]
        try:
            shares = lagrange(self._parts, min((moment - start) / (end - start), 1.0))
            return self._told(_Moment(self, None, shares), places, moment, place)
        finally:
            self._earlier, self._now_known = kept

    def _told(self, network, places, moment, place):
        now, d = network.with_second_derivatives(*places)
        u = d[1, :, 0] * self._speed * self._width / self._extent[1]
        v = -d[0, :, 0] * self._speed * self._width / self._extent[0]
        return [u, v, now[:, 1] * self._pressure, *self._warmth(now, moment, place)]

    def _warmth(self, now, moment, places):
        return []

    def _reference_heat(self, *_):
        return None, None

    def _reference(self):
        """Classical answers: places, how many of them are corners of cells, those in use, and velocity, pressure and temperature at each moment."""
        *rough, fine = self.reference()
        velocity, pressure, places, corners, used, _, warmth = fine
        self._reference_doubt, self._growth, self._sharp_places, loose = 0.0, None, [], np.empty(0, int)
        if rough:
            before, pressed, _, old_corners, old, _, warm = rough[0]
            count = len(before[0])
            size = max(np.sqrt((velocity**2).sum(2).mean()), self._least * self._speed)
            doubts = [np.sqrt(((velocity[:, :count] - before) ** 2).sum(2).mean(1)).max() / size / 3]
            pressed, now = pressed[:, old], pressure[:, old]
            if self._closed:
                pressed, now = pressed - pressed.mean(1, keepdims=True), now - now.mean(1, keepdims=True)
            moved = np.abs(now - pressed) / max(np.sqrt(((now - now.mean(1, keepdims=True)) ** 2).mean()), _LEVEL * self._force)
            # At a sharp edge the pressure has no definite value, see _reference() of a steady flow.
            off = (moved.max(0) > _LOOSE) & self._near_edges(places[old])
            doubts.append(np.sqrt((moved[:, ~off] ** 2).mean(1)).max() / 2)
            loose = old[off]
            pairs, _ = mesh.middles(self._shape.cells, old_corners)
            loose = np.concatenate([loose, old_corners + np.flatnonzero(np.isin(pairs, loose).any(1))])
            if off.any():
                self._sharpest = places[old[np.argmax(moved.max(0) * off)]]
            if warm is not None:
                doubts.append(np.sqrt(((warmth[:, :count] - warm) ** 2).mean(1)).max() / (np.std(warmth) or 1.0) / 3)
            self._reference_doubt = float(max(doubts))
        self._used, self._pressure_places = used, np.setdiff1d(used, loose)
        self._sharp_places = places[np.intersect1d(used, loose)]
        return places, corners, used, velocity, pressure, warmth

    def reference(self, steps=25, moments=None, levels=2):
        """Classical answers on two sizes of cells: velocity at nodes and side middles, pressure at nodes. moments: when, usually at those that are compared."""
        shape = self.geometry
        nodes, cells = shape.nodes, shape.cells
        faces, edges = shape.faces[self._held], self._outline_at
        out, k = [], 0
        while True:
            count = len(nodes)
            pairs, middle = mesh.middles(cells, count)
            every = np.vstack([nodes, nodes[pairs].mean(1)])
            numbers = {pair: count + i for i, pair in enumerate(map(tuple, pairs.tolist()))}
            between = np.array([numbers[min(i, j), max(i, j)] for i, j in faces.tolist()])
            spots = np.concatenate([faces[:, 0], between, faces[:, 1]])
            held, first = np.unique(spots, return_index=True)
            unit = self._width / self._speed

            def held_at(moment, edges=edges, first=first):
                return edges(moment * unit).reshape(-1, 2)[first] / self._speed

            heat, openings = self._reference_heat(k, nodes, middle, cells, len(every), numbers)
            fluid = MovingFluid(nodes / self._width, cells, middle, len(every), 1 / self.reynolds, held, held_at, self._closed, heat, openings)
            ramp = self.starts_in / unit
            marks = np.array(self._changes_at()) / unit

            def longest(moment):
                since = moment - marks[marks <= moment * (1 + 1e-9)].max()
                return min(ramp / steps * (1 if since < ramp else 1.5), self.time / unit / (4 * steps)) / 2**k

            answer = fluid.march((_CHECKED * self.time if moments is None else moments) / unit, longest, ramp / steps / 8 / 2**k)
            if answer is None:
                fail("flow_breaks_up", value=f"{self.reynolds:.3g}")
            velocity, pressure, warmth = answer
            if warmth is not None:
                warmth = self._heated._middle + self._heated._scale * warmth
            out.append((velocity * self._speed, pressure * self.density * self._speed**2, every, count, np.unique(cells), fluid.taken, warmth))
            if len(cells) * 4 > 16000 or k or levels == 1:
                return out
            k += 1
            old = edges

            def edges(moment, old=old):
                start, half, end = old(moment)
                return np.concatenate([np.stack([start, (3 * start + 6 * half - end) / 8, half]),
                                       np.stack([half, (3 * end + 6 * half - start) / 8, end])], axis=1)

            faces = np.concatenate([np.stack([faces[:, 0], between], 1), np.stack([between, faces[:, 1]], 1)])
            nodes, cells, _ = mesh.refine(nodes, cells)


class MovingWarmFlow(MovingFlow, WarmFlow):
    """The same with the temperature, whether it moves the fluid or is only carried along."""

    _keeps = ("stream", "temperature")

    @property
    def _finds(self):
        """If the temperature does not move the fluid, a network of its own finds it afterwards."""
        together = ("stream", "pressure", "temperature")
        return (together,) if self.expansion else (together[:2], together[2:])

    @property
    def _alone(self):
        return not self.expansion and self._turn == 0

    def _make_residual(self, *unit, **settings):
        parts = super()._make_residual(*unit, **settings)
        if not self._turn:
            return parts
        return [part for part in parts if part.name in ("equation", "warmth", "leaves_warm")]  # the flow is known

    @property
    def _hints(self):
        return ("hint_cooler",) if self.expansion else ("hint_slower",)

    def _times(self):
        return {"time": self.time, "initial": self._initial}

    def _over_time(self, starts_in):
        warm = self._heated = self._warm
        self._heat_tables, self._heat_changes = [], sorted({0.0, *(moment for moment in warm._switches if moment < self.time)})
        for start, end in zip(self._heat_changes, [*self._heat_changes[1:], self.time]):
            grid = np.linspace(start, end, _SNAPSHOTS + 1)
            grid[-1] -= 1e-9 * (end - start)
            _, groups, fluxes = warm._over_grid(grid)
            table = np.concatenate([np.array(list(group.values())) for group in groups if group] + [flux for _, flux in fluxes]).T
            self._heat_tables.append((start, end, CubicSpline(grid, table)))
        self._heat_nodes = [list(group) for group in groups]
        self._heat_faces = [faces for faces, _ in fluxes]
        begins = [warm._initial(*_tensor(self._shape.nodes[nodes].T)).numpy() for nodes in self._heat_nodes if nodes]
        self._heat_before = np.concatenate([*begins, np.zeros(sum(map(len, self._heat_faces)))])
        super()._over_time(starts_in)

    def _changes_at(self):
        return sorted({*self._switches, *self._heat_changes})

    def _outline_heat(self, moment):
        """The given temperatures, group by group, and after them the fluxes."""
        return self._smooth(self._heat_tables, moment, self._heat_before)

    def _gaps_at(self, moment):
        """How large each jump of the temperature along the outline is, compared with usual."""
        warm, given = self._heated, self._outline_heat(moment)
        value = {}
        for node, now in zip([node for nodes in self._heat_nodes for node in nodes], given.tolist()):
            value.setdefault(node, now)
        return [(value[there] - value[here]) / (warm._fixed[there] - warm._fixed[here]) for here, there in warm._jump_pairs + warm._ramp_pairs]

    def _set_moment(self, moment):
        super()._set_moment(moment)
        near = 1e-4 * self.starts_in
        before, after = max(moment - near, 0.0), min(moment + near, self.time)
        self._gaps_grow = [(new - old) / (after - before) for old, new in zip(self._gaps_at(before), self._gaps_at(after))]
        self._warm = warm = copy.copy(self._heated)
        given, at = self._outline_heat(moment), 0
        warm._value_groups, warm._fluxes = [], []
        warm._sharp = partial(self._heated._sharp, grown=self._gaps_at(moment))
        for nodes in self._heat_nodes:
            warm._value_groups.append(dict(zip(nodes, given[at : at + len(nodes)].tolist())))
            at += len(nodes)
        for faces in self._heat_faces:
            warm._fluxes.append((faces, given[at : at + len(faces)]))
            at += len(faces)

    def _with_storage(self, balance):
        if balance.name != "equation":
            return super()._with_storage(balance)
        start, end = self._stage
        pace = self._width**2 * self.density * self.heat_capacity / (self.conductivity * (end - start))
        cells, plain = self._cells, balance.compute
        sharp = 0.0
        if self._gaps_grow:
            sharp = self._heated._sharp(*_tensor(cells.places.T), grown=self._gaps_grow)[0] * (end - start) / self._heated._scale
            sharp = sharp.reshape(-1, cells.at_once)

        def heat(network, share, piece):
            flows = plain(network, share, piece)
            more = sharp[balance.cuts[piece]].flatten() if self._heated._jump_pairs or self._heated._ramp_pairs else 0.0
            means, tilts = cells.kept(pace * (network.warmer + more)[None])
            return torch.cat([flows[:2], flows[2:] + means, tilts])

        return balance.with_storage(heat, (2,), pace)

    def _first_state(self, places):
        warm = self._heated
        spots = [part * extent + start for part, start, extent in zip(places, self._origin.tolist(), self._extent.tolist())]
        value = warm._initial(*spots) - warm._middle
        slopes = warm._initial_slopes(np.stack([part.detach().numpy() for part in spots], 1))
        if warm._jumps or warm._ramps:
            sharp, bends = warm._sharp(*spots, grown=self._gaps_at(0.0))
            value, slopes = value - sharp, slopes - torch.stack(bends)
        slopes = slopes * _tensor(self._extent)[:, None] / warm._scale
        state = torch.cat([value[None] / warm._scale, slopes, torch.zeros(len(places) * (len(places) + 1) // 2, len(value), dtype=DTYPE)])
        return super()._first_state(places) | {"temperature": state}

    def _warmth(self, now, moment, places):
        warm = self._heated
        smooth = warm._middle + warm._scale * now[:, 2]
        return [smooth + warm._sharp(*places, grown=self._gaps_at(moment))[0] if warm._jumps or warm._ramps else smooth]

    def _reference_heat(self, level, nodes, middle, cells, count, numbers):
        """The heat for MovingFluid: everything on the outline as shares of what is given at the points of the file."""
        warm = self._heated
        if not level:
            total = len(self._heat_before)
            at, self._shares, self._flows = 0, [], []
            for group in self._heat_nodes:
                self._shares.append({node: {at + k: 1.0} for k, node in enumerate(group)})
                at += len(group)
            self._edges_of = [faces for faces in warm._group_faces]
            for faces in self._heat_faces:
                self._flows.append((faces, at + np.arange(len(faces))))
                at += len(faces)
            self._open_level = self.geometry.faces[self._open], self.geometry.normals[self._open]
        total = len(self._heat_before)
        fixed = {}
        for group, faces in zip(self._shares, self._edges_of):
            for i, j in np.sort(faces, axis=1).tolist() if len(faces) else ():
                both = {}
                for node in (i, j):
                    for k, share in group[node].items():
                        both[k] = both.get(k, 0) + share / 2
                group[numbers[i, j]] = both
            for node, shares in group.items():
                fixed.setdefault(node, shares)
        held = np.array(sorted(fixed), int)
        rows = [(row, k, share) for row, node in enumerate(held.tolist()) for k, share in fixed[node].items()]
        rows = np.array(rows).reshape(-1, 3)
        given = coo_matrix((rows[:, 2], (rows[:, 0].astype(int), rows[:, 1].astype(int))), (len(held), total)).tocsr()
        brings = []
        for faces, source in self._flows:
            size = mesh.face_sizes(nodes, faces) * self.conductivity
            between = [numbers[i, j] for i, j in np.sort(faces, axis=1).tolist()]
            for spots, share in ((faces[:, 0], 1 / 6), (faces[:, 1], 1 / 6), (between, 4 / 6)):
                brings.append((np.asarray(spots), source, size * share))
        brings = [np.concatenate(part) for part in zip(*brings)] or [np.empty(0, int)] * 3
        enters = coo_matrix((brings[2], (brings[0], brings[1])), (count, total)).tocsr()
        faces, normals = self._open_level
        openings = np.array([[i, j, numbers[min(i, j), max(i, j)]] for i, j in faces.tolist()], int).reshape(-1, 3)
        # For the next level.
        self._edges_of = [mesh.refine_faces(faces, numbers) if len(faces) else faces for faces in self._edges_of]
        self._flows = [(mesh.refine_faces(faces, numbers), np.repeat(source, 2)) for faces, source in self._flows]
        self._open_level = np.concatenate([openings[:, [0, 2]], openings[:, [2, 1]]]), np.concatenate([normals] * 2)
        every = np.zeros((count, 2))
        every[: len(nodes)] = nodes
        for (i, j), number in numbers.items():
            every[number] = (nodes[i] + nodes[j]) / 2
        degree, shift, unit = warm._scale, warm._middle, self._width / self._speed
        carries = self.density * self.heat_capacity * self._speed * self._width
        return {
            "spread": self.conductivity / carries, "warm": held,
            "warm_at": lambda moment: (given @ self._outline_heat(moment * unit) - shift) / degree,
            "enters_at": lambda moment: enters @ self._outline_heat(moment * unit) / (carries * degree),
            "initial": (warm._initial(*_tensor(every.T)).numpy() - shift) / degree,
            "lift": self._lift * degree * self._width / (self.density * self._speed**2), "rest": (self._rest - shift) / degree,
        }, (openings, normals) if self.expansion else None


def radau(count):
    """The moments of a stage, as parts of it, and the table that tells how fast something changes at each of them.

    It starts from nothing, and what it is at these moments is multiplied by the table.
    """
    legendre = np.polynomial.legendre.Legendre.basis
    ends = (legendre(count) - legendre(count - 1)).roots()
    parts = np.sort((ends.real + 1) / 2)
    parts[-1] = 1.0
    powers = np.arange(1, count + 1)
    return parts.tolist(), (powers * parts[:, None] ** (powers - 1)) @ np.linalg.inv(parts[:, None] ** powers)


def lagrange(parts, part):
    """How much the values at the moments of a stage count in between: of what starts from nothing, and of the pressure."""
    parts, count = np.array(parts), len(parts)
    powers = np.arange(1, count + 1)
    return part**powers @ np.linalg.inv(parts[:, None] ** powers), part ** (powers - 1) @ np.linalg.inv(parts[:, None] ** (powers - 1))


class _Moment:
    """The answer at one moment of a stage, for whoever asks for it as for a network without time."""

    def __init__(self, problem, network, at, known=None):
        """network: the one that learns now, if any; the finished ones of this stage are used too.
        at: the number of a moment, or how much each moment counts."""
        self._problem, self._network, self._at = problem, network, at
        self._known = {} if known is None else known  # what is known already, for each place that was asked for

    def of(self, network):
        return _Moment(self._problem, network, self._at, self._known)

    def _look(self, network, names, places):
        """The answers of a network at this moment, with their derivatives, and how fast the values and first slopes change."""
        problem = self._problem
        # Of the temperature nobody asks for the second derivatives.
        now, d = (network.with_slopes if names == ("temperature",) else network.with_second_derivatives)(*places)
        whole = torch.cat([now[None], d]).unflatten(2, (len(names), -1))
        if isinstance(self._at, int):
            rates = torch.as_tensor(problem._rates[self._at], dtype=now.dtype)
            return {name: (whole[:, :, k, self._at], whole[: 1 + len(places), :, k] @ rates) for k, name in enumerate(names)}
        return {name: (whole[:, :, k] @ torch.as_tensor(self._at[name == "pressure"], dtype=now.dtype), None) for k, name in enumerate(names)}

    def _look_back(self, places):
        """What was at the start of the stage, and what its finished networks say. These stay on the processor."""
        problem, where = self._problem, places[0].device
        places = [place.cpu() for place in places]
        with torch.device("cpu"), torch.set_grad_enabled(self._network is None and places[0].requires_grad):
            found = {}
            for names, network in zip(problem._finds, problem._now_known):
                found |= self._look(network, names, places)
            state = problem._start_state(places)
        return ({name: value.to(where) for name, value in state.items()},
                {name: (value.to(where), fast if fast is None else fast.to(where)) for name, (value, fast) in found.items()})

    def with_second_derivatives(self, *places):
        problem = self._problem
        key = places[0].data_ptr(), len(places[0])
        if key not in self._known:
            self._known[key] = *self._look_back(places), places
        state, found, _ = self._known[key]
        if self._network is not None:
            found = found | self._look(self._network, problem._finds[problem._turn], places)
        kind = found[problem._finds[problem._turn if self._network is not None else 0][0]][0].dtype
        columns = []
        for name in problem._order:
            if name in found:
                value = found[name][0].to(kind)
                if name in state:
                    value = value + state[name][: len(value)].to(kind)
                columns.append(value)
        if isinstance(self._at, int):
            faster = [found[name][1][1:].to(kind) for name in problem._order if name.startswith("stream")]
            self.faster = faster[0] if len(faster) == 1 else faster  # how fast the slopes of the stream function change
            self.warmer = found["temperature"][1][0] if "temperature" in found else None
        rows = max(map(len, columns))
        whole = torch.stack([part if len(part) == rows else torch.cat([part, part.new_zeros(rows - len(part), part.shape[1])]) for part in columns], 2)
        return whole[0], whole[1:]


def _at(moment, part, share):
    """The same condition at this moment."""
    compute = part.compute
    part.compute = lambda network, much, piece: compute(moment.of(network), much, piece) / share
    part.strength = part.strength / share
    if getattr(part, "_load", None) is not None:
        part._load = part._load / share
    return part

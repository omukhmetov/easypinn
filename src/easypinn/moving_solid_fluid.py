"""Classical solver for a flow in a solid shape that changes with time.

The same method in time as in moving_fluid.py: second order, everything at the end of each step, only the velocity that
carries things along is extrapolated. In a solid the equations are too many to be solved at once: they are solved by trial
directions, helped by the approximate solution of their parts. Used only to check the network's answer.
"""

import math

import numpy as np
from scipy.sparse import coo_matrix, diags

from .mesh import face_sizes, measures
from .warm_fluid import STRAIGHT
from .solid_fluid import _PAIRS, _PLACES, _WEIGHTS, _directions, _exact, _quadratic

_COURANT = 1.0
_LOOK = 10
# Six places on a triangle that are exact for functions of the fourth degree, and the shares of corners and side middles there.
_A, _B = 0.445948490915965, 0.091576213509771
_ON = np.array([[1 - 2 * s if k == j else s for k in range(3)] for s in (_A, _B) for j in range(3)])
_FACE_WEIGHTS = np.repeat([0.223381589678011, 0.109951743655322], 3)
_ON_FACE = np.concatenate([_ON * (2 * _ON - 1), np.stack([4 * _ON[:, i] * _ON[:, j] for i, j in ((0, 1), (0, 2), (1, 2))], 1)], 1)


class MovingSolidFluid:
    """The equations on one set of tetrahedra, in natural units, see MovingFluid for the arguments."""

    def __init__(self, nodes, cells, middle, count, friction, held, held_at, closed, heat=None, openings=None):
        self._openings = None
        if openings is not None and len(openings[0]):
            numbers, normals = openings  # of corners and side middles of the faces where fluid may leave or come in
            self._openings = numbers, normals, _ON_FACE, face_sizes(nodes, numbers[:, :3])[:, None] * _FACE_WEIGHTS
        size = measures(nodes, cells)
        good = size > 1e-9 * np.median(size)
        cells, middle, size = cells[good], middle[good], size[good]
        self._slopes, self._hat, self._bent = _quadratic(nodes, cells)
        self._weight = size[:, None] * _WEIGHTS
        self._full = full = np.concatenate([cells, middle], axis=1)
        self._where = np.repeat(full, 10, axis=1).ravel(), np.tile(full, 10).ravel()
        self._count, self._corners, self._friction = count, len(nodes), friction
        rate = (self._bent * np.sqrt(self._weight)[:, :, None, None]).reshape(len(cells), -1, 10)
        stiff = self._gather(rate.transpose(0, 2, 1) @ rate)
        self._drag, self._heat = friction * stiff, heat
        if heat:
            self._leads = heat["spread"] * stiff
            self._cold = np.setdiff1d(np.unique(full), heat["warm"])
        self._mass = self._gather(np.einsum("tq,qi,qj->tij", self._weight, self._hat, self._hat, optimize=True))
        push = [coo_matrix(((-np.einsum("tq,qk,tqj->tkj", self._weight, _PLACES, self._bent[:, :, axis], optimize=True)).ravel(),
                            (np.repeat(cells, 10, axis=1).ravel(), np.tile(full, 4).ravel())), (self._corners, count)).tocsr() for axis in range(3)]
        self._held, self._held_at = np.asarray(held, int), held_at
        self._inside = np.setdiff1d(np.unique(full), self._held)
        used = np.unique(cells[~np.isin(full, self._held).all(1)])
        self._pressures, self._closed = used, closed
        self._gives = [part[self._pressures][:, self._inside] for part in push]
        self._pulls = [part.T.tocsr() for part in self._gives]
        self._from_held = [part[self._pressures][:, self._held] for part in push]
        lumps = coo_matrix(((size[:, None, None] * (np.ones((4, 4)) + np.eye(4)) / 20).ravel(),
                            (np.repeat(cells, 4, axis=1).ravel(), np.tile(cells, 4).ravel())), (self._corners,) * 2).tocsr()
        self._lumps = _exact(lumps[self._pressures][:, self._pressures])
        own = diags(1 / self._mass.diagonal()[self._inside])
        spread = sum(give @ own @ pull for give, pull in zip(self._gives, self._pulls)).tocsr()
        # Where the fluid leaves nowhere only differences of pressure are known: one is given, later the mean is taken away.
        self._first = int(closed)
        self._spread = _exact(spread[self._first :, self._first :])

    def _gather(self, local):
        return coo_matrix((local.ravel(), self._where), (self._count,) * 2).tocsr()

    def _carries(self, velocity):
        here = np.einsum("qi,tia->tqa", self._hat, velocity[self._full], optimize=True)
        along = np.einsum("tqa,tqai->tqi", here, self._bent, optimize=True) * self._weight[:, :, None]
        return self._gather(np.einsum("qi,tqj->tij", self._hat, along, optimize=True))

    courant = _COURANT  # how much of a cell the fluid may pass in a step

    def _longest(self, velocity):
        fast = np.quantile(np.abs(np.einsum("tia,tak->tik", velocity[self._full[:, :4]], self._slopes)).max((1, 2)), 0.95)
        return self.courant / max(2 * fast, 1e-300)

    def _comes_in(self, velocity):
        """What fluid that comes in through an opening pays, see MovingFluid."""
        numbers, normals, hat, weight = self._openings
        comes = np.minimum(np.einsum("qi,eia,ea->eq", hat, velocity[numbers], normals), 0)
        where = np.repeat(numbers, 6, axis=1).ravel(), np.tile(numbers, 6).ravel()

        def table(much):
            return coo_matrix((np.einsum("e,eq,eq,qi,qj->eij", much, weight, -comes, hat, hat, optimize=True).ravel(), where), (self._count,) * 2).tocsr()

        flat = np.eye(3) - normals[:, :, None] * normals[:, None]
        return [[table(np.eye(3)[a, b] / 2 + flat[:, a, b] * (STRAIGHT - 0.5)) for b in range(3)] for a in range(3)], table(np.ones(len(numbers)))

    def _flow(self, block, pace, right, given, guess, opened=None):
        """Velocity and pressure at the end of a step."""
        inside, moving = self._inside, len(self._inside)
        rows = block.tocsr()[inside]
        inner, outer = rows[:, inside], rows[:, self._held]
        wall = np.stack([sum(opened[a][b][inside][:, self._held] @ given[:, b] for b in range(3)) for a in range(3)], 1) if opened else 0.0
        opened = opened and [[part[inside][:, inside] for part in row] for row in opened]
        wanted = np.concatenate([(right[inside] - outer @ given - wall).T.ravel(), -sum(part @ given[:, a] for a, part in enumerate(self._from_held))])
        if self._closed:
            wanted[3 * moving :] -= wanted[3 * moving :].mean()

        def times(both):
            u, p = both[: 3 * moving].reshape(3, moving), both[3 * moving :]
            sides = (inner @ u.T).T + np.stack([pull @ p for pull in self._pulls])
            if opened:
                sides += np.stack([sum(part @ one for part, one in zip(row, u)) for row in opened])
            return np.concatenate([sides.ravel(), sum(give @ part for give, part in zip(self._gives, u))])

        solved = _calm(inner if not opened else inner + sum(opened[a][a] for a in range(3)))

        def helped(miss):
            leaks = miss[3 * moving :]
            p = np.zeros(len(leaks))
            p[self._first :] = -pace * self._spread.solve(leaks[self._first :])
            p -= self._friction * self._lumps.solve(leaks)
            if self._closed:
                p -= p.mean()
            rest = miss[: 3 * moving].reshape(3, moving) - np.stack([pull @ p for pull in self._pulls])
            return np.concatenate([solved(rest.T).T.ravel(), p])

        start = np.concatenate([guess[0][inside].T.ravel(), guess[1][self._pressures]])
        miss = wanted - times(start)
        change, good = _directions(times, miss, helped, 1e-7 * np.linalg.norm(wanted) + 1e-14, 80)
        self.rounds.append(good)
        found = start + change
        velocity, pressure = np.zeros((self._count, 3)), np.zeros(self._corners)
        velocity[self._held], velocity[inside] = given, found[: 3 * moving].reshape(3, moving).T
        pressure[self._pressures] = found[3 * moving :]
        return velocity, pressure

    def _warmth(self, block, right, given, guess):
        """The temperature at the end of a step."""
        cold, warm = self._cold, self._heat["warm"]
        rows = block.tocsr()[cold]
        inner = rows[:, cold]
        solved = _calm(inner)
        miss = right[cold] - rows[:, warm] @ given - inner @ guess[cold]
        size = np.linalg.norm(right[cold]) + np.linalg.norm(rows[:, warm] @ given)
        change, good = _directions(lambda one: inner @ one, miss, lambda one: solved(one[:, None])[:, 0], 1e-8 * size + 1e-14, 60)
        self.rounds.append(good)
        temperature = np.zeros(self._count)
        temperature[warm], temperature[cold] = given, guess[cold] + change
        return temperature

    def march(self, moments, longest, first, velocity=None):
        """Velocity, pressure and temperature at these moments, for a fluid that starts with this velocity, usually at rest."""
        heat = self._heat
        now = np.zeros((self._count, 4 if heat else 3))
        if velocity is not None:
            now[:, :3] = velocity
        if heat:
            now[:, 3] = heat["initial"]
        before, pressure, self.rounds = now, np.zeros(self._corners), []
        out, moment, last, courant, self.taken = [], 0.0, None, math.inf, 0
        for target in moments:
            while moment < target * (1 - 1e-12):
                if self.taken % _LOOK == 0:
                    courant = self._longest(now[:, :3])
                wish = first if last is None else min(2 * last, courant, longest(moment))
                step = first * 2.0 ** math.floor(math.log2(wish / first) + 1e-9)
                left = target - moment
                step = left if step > left * (1 - 1e-9) else left / 2 if step > left / 2 else step
                ratio = 0.0 if last is None else step / last
                a, b = (1 + ratio) / step, ratio**2 / (1 + ratio) / step
                right = self._mass @ (a * now - b * before)
                moment += step
                expected, pace = (1 + ratio) * now - ratio * before, (1 + 2 * ratio) / (1 + ratio) / step
                stays, new = pace * self._mass + self._carries(expected[:, :3]), np.zeros_like(now)
                opened, brings = None, 0.0 * self._mass
                if self._openings:
                    opened, brings = self._comes_in(expected[:, :3])
                    right[:, 3] += heat["rest"] * np.asarray(brings.sum(1)).ravel()
                if heat:
                    new[:, 3] = self._warmth(stays + self._leads + brings, right[:, 3] + heat["enters_at"](moment), heat["warm_at"](moment), expected[:, 3])
                    if heat["lift"]:
                        right[:, 2] += heat["lift"] * (self._mass @ (new[:, 3] - heat["rest"]))
                new[:, :3], pressure = self._flow(stays + self._drag, pace, right[:, :3], self._held_at(moment), (expected[:, :3], pressure), opened)
                before, now, last, self.taken = now, new, step, self.taken + 1
                if not np.isfinite(now).all() or np.abs(now[:, :3]).max() > 1e3:
                    return None
            out.append((now, pressure))
        answers = np.stack([part for part, _ in out])
        return answers[:, :, :3], np.stack([p for _, p in out]), answers[:, :, 3] if heat else None


def _calm(inner):
    """A function that nearly solves these equations. What stays in each place outweighs the rest, so a few steps of Chebyshev are enough."""
    own = 1 / inner.diagonal()[:, None]
    look = np.sin(np.arange(1.0, inner.shape[0] + 1) ** 2)[:, None]
    for _ in range(8):
        look = own * (inner @ (look / np.linalg.norm(look)))
    top = 1.2 * np.linalg.norm(look)
    middle, ratio = 0.53 * top, 0.47 / 0.53

    def solved(rest):
        step, share = own * rest / middle, ratio
        answer = step
        for _ in range(4):
            rest = rest - inner @ step
            new = 1 / (2 / ratio - share)
            step = new * share * step + 2 * new / (ratio * middle) * own * rest
            answer, share = answer + step, new
        return answer

    return solved

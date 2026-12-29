"""Classical solver for a flat flow that changes with time, with or without its temperature.

Velocity and temperature are quadratic in each triangle, pressure is linear. In time a method of second
order (BDF2) in which everything is taken at the end of each step; only the velocity that carries things along
is extrapolated to it from the two steps before. Used only to check the network's answer.
"""

import math

import numpy as np
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.linalg import LinearOperator, gmres, splu

from .fluid import _PAIRS, _PLACES, _WEIGHTS
from .mesh import measures
from .warm_fluid import STRAIGHT

_COURANT = 1.0  # how many cells the fluid may pass in one step, in most places
_PATIENCE = 12  # after so many rounds of the iterative solver the matrix is taken apart again
_LOOK = 10  # after so many steps the speed is looked at again


class MovingFluid:
    """The equations on one set of triangles, in natural units: width, speed and width / speed are 1.

    nodes, cells, middle, count: as in fluid.solve_flow. friction: viscosity / (density * speed * width).
    held: numbers of the nodes with a given velocity; held_at(moment) gives it, a row for each. closed: the fluid
    leaves nowhere. heat, if the temperature is wanted too: spread, conductivity / (density * heat_capacity * speed * width);
    warm, the numbers of the nodes with a given temperature, and warm_at(moment); enters_at(moment), the heat that comes in
    at each node; initial, the temperature at the start; and lift and rest: the force upward of one degree above rest.
    openings, with heat: numbers of start, end and middle of the edges where fluid may leave or come in, and their normals;
    what comes in has been at rest outside with the temperature rest, as in warm_fluid.py.
    """

    def __init__(self, nodes, cells, middle, count, friction, held, held_at, closed, heat=None, openings=None):
        size = measures(nodes, cells)
        good = size > 1e-9 * np.median(size)
        cells, middle, size = cells[good], middle[good], size[good]
        slopes = np.linalg.inv(np.concatenate([np.ones((len(cells), 3, 1)), nodes[cells]], axis=2))[:, 1:, :]
        share = _PLACES
        self._hat = hat = np.concatenate([share * (2 * share - 1), np.stack([4 * share[:, i] * share[:, j] for i, j in _PAIRS], 1)], axis=1)
        self._bent = bent = np.concatenate([
            np.einsum("qi,tai->tqai", 4 * share - 1, slopes),
            np.stack([4 * (np.einsum("q,ta->tqa", share[:, i], slopes[:, :, j]) + np.einsum("q,ta->tqa", share[:, j], slopes[:, :, i]))
                      for i, j in _PAIRS], axis=3),
        ], axis=3)
        self._weight, self._slopes = size[:, None] * _WEIGHTS, slopes
        self._full = full = np.concatenate([cells, middle], axis=1)
        where = np.repeat(full, 6, axis=1).ravel(), np.tile(full, 6).ravel()

        def gather(local):
            return coo_matrix((local.ravel(), where), (count, count)).tocsr()

        self._gather = gather

        self._mass = gather(np.einsum("tq,qi,qj->tij", self._weight, hat, hat))
        stiff = gather(np.einsum("tq,tqai,tqaj->tij", self._weight, bent, bent))
        self._drag = friction * stiff
        self._openings = None
        if openings is not None and len(openings[0]):
            numbers, normals = openings
            s, gauss = np.array([0.5 - 0.15**0.5, 0.5, 0.5 + 0.15**0.5]), np.array([5, 8, 5]) / 18
            length = np.linalg.norm(nodes[numbers[:, 1]] - nodes[numbers[:, 0]], axis=1)
            self._openings = numbers, normals, np.stack([(1 - s) * (1 - 2 * s), s * (2 * s - 1), 4 * s * (1 - s)], 1), length[:, None] * gauss
        corners = len(nodes)
        self._push = [coo_matrix((
            (-np.einsum("tq,qk,tqj->tkj", self._weight, share, bent[:, :, axis])).ravel(),
            (np.repeat(cells, 6, axis=1).ravel(), np.tile(full, 3).ravel())), (corners, count)).tocsr() for axis in range(2)]
        self._count, self._corners = count, corners
        self._held, self._held_at, self._heat = np.asarray(held, int), held_at, heat
        self._sum = coo_matrix((np.ones(full.size), (full.ravel(), np.arange(full.size))), (count, full.size)).tocsr()
        everywhere = np.unique(full)
        self._inside = np.setdiff1d(everywhere, self._held)
        used = np.unique(cells)
        self._pressures = used[1:] if closed else used
        if heat:
            self._leads = heat["spread"] * stiff
            self._cold = np.setdiff1d(everywhere, heat["warm"])

    def _carries(self, velocity):
        """The table that tells what this flow takes along."""
        here = np.einsum("qi,tia->tqa", self._hat, velocity[self._full])
        along = np.einsum("tqa,tqai->tqi", here, self._bent)
        return self._gather(np.einsum("tq,qi,tqj->tij", self._weight, self._hat, along))

    def _comes_in(self, velocity):
        """What fluid that comes in through an opening pays: tables for the velocity, a row and a column for each axis, and for the heat."""
        numbers, normals, hat, weight = self._openings
        comes = np.minimum(np.einsum("qi,eia,ea->eq", hat, velocity[numbers], normals), 0)
        where = np.repeat(numbers, 3, axis=1).ravel(), np.tile(numbers, 3).ravel()
        plain = coo_matrix((np.einsum("eq,eq,qi,qj->eij", weight, -comes, hat, hat).ravel(), where), (self._count,) * 2).tocsr()
        tables = [[None, None], [None, None]]
        for a in range(2):
            for b in range(2):
                much = np.eye(2)[a, b] / 2 + (np.eye(2)[a, b] - normals[:, a] * normals[:, b]) * (STRAIGHT - 0.5)
                tables[a][b] = coo_matrix((np.einsum("e,eq,eq,qi,qj->eij", much, weight, -comes, hat, hat).ravel(), where), (self._count,) * 2).tocsr()
        return tables, plain

    def _longest(self, velocity):
        """The step in which the fluid passes the allowed part of a cell."""
        here = np.einsum("qi,tia->tqa", self._hat, velocity[self._full])
        fast = np.quantile(np.abs(np.einsum("tqa,tai->tqi", here, self._slopes)).max((1, 2)), 0.95)
        return _COURANT / max(2 * fast, 1e-300)

    def _flow(self, block, right, given, guess, opened=None):
        """The velocity and pressure at the end of a step. block: what stays, spreads and is carried along."""
        inside, held, count = self._inside, self._held, self._count
        push = [part[self._pressures] for part in self._push]
        blocks = [[block, None], [None, block]]
        if opened is not None:
            blocks = [[opened[a][b] + block if a == b else opened[a][b] for b in range(2)] for a in range(2)]
        blocks = [[part if part is None else part.tocsr()[inside] for part in row] for row in blocks]
        whole = bmat([[*(part if part is None else part[:, inside] for part in row), push[a][:, inside].T] for a, row in enumerate(blocks)]
                     + [[push[0][:, inside], push[1][:, inside], None]])
        rows = [right[inside, a] - sum(part[:, held] @ given[:, b] for b, part in enumerate(blocks[a]) if part is not None) for a in range(2)]
        right = np.concatenate([*rows, -sum(push[a][:, held] @ given[:, a] for a in range(2))])
        found = self._solve("flow", whole, right, np.concatenate([guess[0][inside].T.ravel(), guess[1][self._pressures]]))
        velocity, pressure = np.zeros((count, 2)), np.zeros(self._corners)
        velocity[held], velocity[inside] = given, found[: 2 * len(inside)].reshape(2, -1).T
        pressure[self._pressures] = found[2 * len(inside) :]
        return velocity, pressure

    def _warmth(self, block, right, given, guess):
        warm, cold = self._heat["warm"], self._cold
        temperature = np.zeros(self._count)
        temperature[warm] = given
        temperature[cold] = self._solve("heat", block[cold][:, cold], right[cold] - block[cold][:, warm] @ given, guess[cold])
        return temperature

    def _solve(self, name, matrix, right, guess):
        """Iterations with the parts of an earlier matrix; when they get slow, this one is taken apart."""
        rounds = [0]
        for _ in range(2):
            if name in self._parts:
                helper = LinearOperator(matrix.shape, self._parts[name].solve)

                def count(_):
                    rounds[0] += 1

                found, trouble = gmres(matrix, right, guess, M=helper, rtol=1e-9, restart=3 * _PATIENCE, maxiter=1, callback=count, callback_type="pr_norm")
                if rounds[0] > _PATIENCE:
                    del self._parts[name]
                if not trouble:
                    return found
            self._parts[name] = splu(matrix.tocsc())
            guess = self._parts[name].solve(right)
        return guess

    def march(self, moments, longest, first, velocity=None):
        """Velocity, pressure and temperature at these moments, for a fluid that starts with this velocity, usually at rest.

        longest: no step is longer than longest(moment); first: the length of the first one.
        """
        heat, count = self._heat, self._count
        now = np.zeros((count, 3 if heat else 2))
        if velocity is not None:
            now[:, :2] = velocity
        if heat:
            now[:, 2] = heat["initial"]
        before, pressure = now, np.zeros(self._corners)
        self._parts = {}
        out, moment, last, courant, taken = [], 0.0, None, math.inf, 0
        for target in moments:
            while moment < target * (1 - 1e-12):
                if taken % _LOOK == 0:
                    courant = self._longest(now[:, :2])
                wish = first if last is None else min(2 * last, courant, longest(moment))
                # Steps are the first one doubled several times, so that few matrices are needed.
                step = first * 2.0 ** math.floor(math.log2(wish / first) + 1e-9)
                left = target - moment
                if step > left * (1 - 1e-9):
                    step = left
                elif step > left / 2:
                    step = left / 2
                ratio = 0.0 if last is None else step / last
                a, b = (1 + ratio) / step, ratio**2 / (1 + ratio) / step
                right = self._mass @ (a * now - b * before)
                moment += step
                expected = (1 + ratio) * now - ratio * before
                stays = (1 + 2 * ratio) / (1 + ratio) / step * self._mass + self._carries(expected[:, :2])
                new, opened = np.zeros_like(now), None
                if self._openings:
                    opened, plain = self._comes_in(expected[:, :2])
                if heat:
                    brings = 0
                    if opened:
                        brings, right[:, 2] = plain, right[:, 2] + heat["rest"] * np.asarray(plain.sum(1)).ravel()
                    new[:, 2] = self._warmth((stays + self._leads + brings).tocsr() if opened else (stays + self._leads).tocsr(), right[:, 2] + heat["enters_at"](moment), heat["warm_at"](moment), expected[:, 2])
                    if heat.get("lift"):
                        right[:, 1] += heat["lift"] * (self._mass @ (new[:, 2] - heat["rest"]))
                new[:, :2], pressure = self._flow((stays + self._drag).tocsr(), right[:, :2], self._held_at(moment), (expected[:, :2], pressure), opened)
                before, now, last, taken = now, new, step, taken + 1
                if not np.isfinite(now).all() or np.abs(now[:, :2]).max() > 1e3:
                    return None
            out.append((now, pressure))
        self.taken = taken
        answers = np.stack([part for part, _ in out])
        return answers[:, :, :2], np.stack([p for _, p in out]), answers[:, :, 2] if heat else None

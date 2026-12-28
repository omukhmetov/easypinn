"""Classical solver for a flat steady flow and its temperature together: warm fluid is lighter and rises.

Velocity and temperature are quadratic in each triangle, pressure is linear.
Used only to check the network's answer. See fluid.py for the flow alone.
"""

import numpy as np
from scipy.sparse import block_diag, bmat, coo_matrix, csr_matrix
from scipy.sparse.linalg import ArpackError, eigs, splu

from .fluid import _PAIRS, _PLACES, _WEIGHTS
from .mesh import measures

STRAIGHT = 10.0  # how strongly fluid that comes in through an opening is kept from sliding along it


def lean(share):
    """How far the lift leans sideways while only `share` of it counts.

    Fluid heated evenly from below could rest forever, but the slightest disturbance sets it
    going. This is that disturbance; nothing of it is left once the whole lift counts.
    """
    return 0.5 * (1 - share)


class WarmFluid:
    """The equations on one set of triangles.

    nodes, cells, middle, count: as in fluid.solve_flow. lift: force per volume along x (none) and y
    that one degree above `rest` gives. carried: density times heat capacity. held:
    {number: (velocity x, velocity y)}, warm: {number: temperature}. enters: heat that comes in at
    each corner and side middle. open_edges: numbers of start, end and middle of the edges where the
    fluid may leave or come in, with their normals. What comes in has been at rest outside, with the
    temperature `rest`: its speed is paid for by the pressure. The unknowns stand in one row: velocity x, velocity y,
    temperature, pressure.
    """

    def __init__(self, nodes, cells, middle, count, viscosity, density, conductivity, carried, lift, rest, held, warm, enters, closed, open_edges=None):
        size = measures(nodes, cells)
        good = size > 1e-9 * np.median(size)
        cells, middle, size = cells[good], middle[good], size[good]
        slopes = np.linalg.inv(np.concatenate([np.ones((len(cells), 3, 1)), nodes[cells]], axis=2))[:, 1:, :]
        share = _PLACES
        self._hat = hat = np.concatenate(
            [share * (2 * share - 1), np.stack([4 * share[:, i] * share[:, j] for i, j in _PAIRS], 1)], axis=1)
        self._bent = bent = np.concatenate([
            np.einsum("qi,tai->tqai", 4 * share - 1, slopes),
            np.stack([4 * (np.einsum("q,ta->tqa", share[:, i], slopes[:, :, j]) + np.einsum("q,ta->tqa", share[:, j], slopes[:, :, i]))
                      for i, j in _PAIRS], axis=3),
        ], axis=3)
        self._weight = weight = size[:, None] * _WEIGHTS
        self._full = full = np.concatenate([cells, middle], axis=1)
        self._rows, self._columns = np.repeat(full, 6, axis=1).ravel(), np.tile(full, 6).ravel()
        self._count, self._corners = count, len(nodes)
        self._density, self._carried = density, carried
        spread = self._gather(np.einsum("tq,tqai,tqaj->tij", weight, bent, bent))
        self._mass = self._gather(np.einsum("tq,qi,qj->tij", weight, hat, hat))
        self._drag, self._leads = viscosity * spread, conductivity * spread
        self._push = [coo_matrix((
            (-np.einsum("tq,qk,tqj->tkj", weight, share, bent[:, :, axis])).ravel(),
            (np.repeat(cells, 6, axis=1).ravel(), np.tile(full, 3).ravel()),
        ), shape=(self._corners, count)).tocsr() for axis in range(2)]
        self._lift, self._rest = lift, rest
        self._heaps = block_diag([density * self._mass] * 2 + [carried * self._mass, csr_matrix((self._corners,) * 2)]).tocsr()

        self._open = None
        if open_edges is not None and len(open_edges[0]):
            numbers, normals = open_edges
            s, gauss = np.array([0.5 - 0.15**0.5, 0.5, 0.5 + 0.15**0.5]), np.array([5, 8, 5]) / 18
            length = np.linalg.norm(nodes[numbers[:, 1]] - nodes[numbers[:, 0]], axis=1)
            self._open = numbers, normals, np.stack([(1 - s) * (1 - 2 * s), s * (2 * s - 1), 4 * s * (1 - s)], 1), length[:, None] * gauss

        used = np.unique(cells)
        fixed, hot = np.array(sorted(held), int), np.array(sorted(warm), int)
        self._known = np.concatenate([fixed, fixed + count, hot + 2 * count])
        self.answer = np.zeros(3 * count + self._corners)
        self.answer[self._known] = np.concatenate([
            np.array([held[n] for n in fixed.tolist()], float).reshape(-1, 2).T.ravel(), [warm[n] for n in hot.tolist()]])
        lonely = np.setdiff1d(np.arange(count), np.unique(full))
        idle = np.concatenate([lonely, lonely + count, lonely + 2 * count, 3 * count + np.setdiff1d(np.arange(self._corners), used)])
        if closed:
            idle = np.append(idle, 3 * count + used[0])
        self._free = np.setdiff1d(np.arange(len(self.answer)), np.concatenate([self._known, idle]))
        self._enters = np.zeros(len(self.answer))
        self._enters[2 * count : 3 * count] = enters

    def _gather(self, local):
        return coo_matrix((local.ravel(), (self._rows, self._columns)), shape=(self._count,) * 2).tocsr()

    def _system(self, answer, much, exact, leans=None):
        """The matrix and right side of the next step. much: how much of the lift counts. exact: Newton's step, else a safer one.
        leans: how far the lift leans, if not as usual."""
        count, hat, bent, weight, full = self._count, self._hat, self._bent, self._weight, self._full
        parts = answer[: 3 * count].reshape(3, count)
        here = np.einsum("qi,ati->atq", hat, parts[:2][:, full])
        change = np.einsum("tqbi,ati->abtq", bent, parts[:, full])  # slope of part a along b
        along = self._gather(np.einsum("tq,qi,tqj->tij", weight, hat, np.einsum("atq,tqaj->tqj", here, bent)))
        heavy = self._density, self._density, self._carried
        rows = [[self._drag + self._density * along, None, None], [None, self._drag + self._density * along, None],
                [None, None, self._leads + self._carried * along]]
        load = self._enters.copy()
        for axis in range(2):
            pull = much * (self._lift[1] if axis else self._lift[1] * (lean(much) if leans is None else leans))
            if pull:
                rows[axis][2] = -pull * self._mass
                load[axis * count : (axis + 1) * count] -= pull * self._rest * np.asarray(self._mass.sum(1)).ravel()
        if exact:
            for a in range(3):
                for b in range(2):
                    extra = self._gather(heavy[a] * np.einsum("tq,qi,tq,qj->tij", weight, hat, change[a, b], hat))
                    rows[a][b] = extra if rows[a][b] is None else rows[a][b] + extra
                np.add.at(load, full + a * count, heavy[a] * np.einsum("tq,qi,btq,btq->ti", weight, hat, here, change[a]))
        if self._open:
            self._entering(parts, rows, load, exact)
        return bmat([
            [*rows[0], self._push[0].T], [*rows[1], self._push[1].T], [*rows[2], None],
            [self._push[0], self._push[1], None, csr_matrix((self._corners,) * 2)],
        ]).tocsr(), load

    def _entering(self, parts, rows, load, exact):
        """What fluid that comes in through an opening brings along."""
        numbers, normals, hat, weight = self._open
        here = np.einsum("qi,aei->aeq", hat, parts[:, numbers])
        speed = np.einsum("aeq,ea->eq", here[:2], normals)
        comes = np.minimum(speed, 0)
        count = self._count
        where = np.repeat(numbers, 3, axis=1).ravel(), np.tile(numbers, 3).ravel()

        def gather(numbers_there):
            local = np.einsum("eq,eq,qi,qj->eij", weight, numbers_there, hat, hat)
            return coo_matrix((local.ravel(), where), shape=(count, count)).tocsr()

        # Straight in, the speed costs pressure; along the opening the fluid outside holds it back.
        slides = np.einsum("aeq,ea->eq", here[:2], np.stack([-normals[:, 1], normals[:, 0]], 1))
        for a in range(2):
            for b in range(2):
                across = (np.eye(2)[a, b] - normals[:, a] * normals[:, b])[:, None] * (STRAIGHT - 0.5) * self._density
                extra = gather(-across * comes)
                if exact:
                    tangent = np.stack([-normals[:, 1], normals[:, 0]], 1)[:, a : a + 1] * (STRAIGHT - 0.5) * self._density
                    extra = extra + gather(-tangent * (speed < 0) * slides * normals[:, b : b + 1])
                    np.add.at(load, numbers + a * count, -np.einsum("eq,eq,qi->ei", weight, tangent * comes * slides, hat) / 2)
                rows[a][b] = extra if rows[a][b] is None else rows[a][b] + extra
        heavy = self._density / 2, self._density / 2, self._carried
        outside = 0.0, 0.0, self._rest
        for a in range(3):
            rows[a][a] = rows[a][a] - gather(heavy[a] * comes)
            brings = here[a] if exact else np.full_like(here[a], outside[a])
            np.add.at(load, numbers + a * count, -heavy[a] * np.einsum("eq,eq,eq,qi->ei", weight, comes, brings, hat))
            if exact:
                for b in range(2):
                    extra = gather(-heavy[a] * (speed < 0) * (here[a] - outside[a]) * normals[:, b : b + 1])
                    rows[a][b] = extra if rows[a][b] is None else rows[a][b] + extra

    def settle(self, answer, much, safe=0, most=12):
        """Repeat steps until nothing moves: `safe` careful ones, then Newton's. Returns the answer and whether it was found."""
        moving, first = slice(0, 3 * self._count), None
        for step in range(most):
            matrix, load = self._system(answer, much, step >= safe)
            right = load - matrix[:, self._known] @ self.answer[self._known]
            new = self.answer.copy()
            new[self._free] = splu(matrix[self._free][:, self._free].tocsc()).solve(right[self._free])
            # Speed and temperature have different units, so each is compared with itself.
            moved = [np.linalg.norm(new[part] - answer[part]) / (np.linalg.norm(new[part]) or 1.0)
                     for part in (slice(0, 2 * self._count), slice(2 * self._count, 3 * self._count))]
            answer = new
            if not np.isfinite(sum(moved)):
                return answer, False
            if max(moved) < 1e-8 or not answer[: 2 * self._count].any() and moved[1] < 1e-8:
                return answer, True
            first = first or max(moved)
            if step > safe + 3 and max(moved) > first:
                return answer, False
        return answer, False

    def find(self, start):
        """Let the lift grow from nothing to its full size. start: the part of it that surely gives a slow flow.

        Returns the answer and the largest part of the lift for which a steady flow was found.
        """
        answer, found = self.settle(self.answer, 0.0, 6, 30)
        if not found:
            return answer, 0.0
        done, times = 0.0, 4.0
        while done < 1:
            much = min(1.0, start if done == 0 else done * times)
            new, found = self.settle(answer, much, 0 if done else 2)
            if found:
                answer, done, times = new, much, min(times**1.5, 6.0)
            elif done == 0:
                start /= 4
                if start < 1e-9:
                    break
            else:
                times = times**0.5
                if times < 1.02:
                    break
        return answer, done

    def disturb(self, answer, time, most=150):
        """Lean the lift for a while and then watch what the flow does. time: in which disturbances grow noticeably.

        Returns the flow that comes to rest in the end and whether one did.
        """
        for step in range(most):
            matrix, load = self._system(answer, 1.0, True, 0.3 if step < 3 else 0.0)
            matrix, load = matrix + self._heaps / time, load + self._heaps @ answer / time
            right = load - matrix[:, self._known] @ self.answer[self._known]
            new = self.answer.copy()
            new[self._free] = splu(matrix[self._free][:, self._free].tocsc()).solve(right[self._free])
            speeds = slice(0, 2 * self._count)
            moved = np.linalg.norm(new[speeds] - answer[speeds]) / (np.linalg.norm(new[speeds]) or 1.0)
            answer = new
            if not np.isfinite(moved):
                return answer, False
            if step > 10 and moved < 0.01:
                return self.settle(answer, 1.0)
        return answer, False

    def growth(self, answer, usual):
        """How fast the fastest small disturbance grows (above zero) or dies out, and how fast it swings. None if not found."""
        matrix = self._system(answer, 1.0, True)[0][self._free][:, self._free]
        mass, found = self._heaps[self._free][:, self._free], []
        for rate in (0.0, 1.0, 3.0):
            try:
                values = eigs(-matrix.astype(complex).tocsc(), k=6, M=mass.astype(complex).tocsc(), sigma=(0.05 + 1j * rate) * usual,
                              return_eigenvectors=False, v0=np.ones(len(self._free), complex), tol=1e-3, maxiter=60)
            except (RuntimeError, ArpackError):
                continue
            found += values[np.isfinite(values)].tolist()
        if not found:
            return None
        worst = max(found, key=lambda value: value.real)
        return worst.real, abs(worst.imag)

    def parts(self, answer):
        """Velocity and temperature at corners and side middles, pressure at corners."""
        count = self._count
        return answer[: 2 * count].reshape(2, count).T, answer[2 * count : 3 * count], answer[3 * count :]

    def heat_through(self, answer, numbers):
        """The heat that comes in through the places with these numbers, from the balance there."""
        count = self._count
        matrix, load = self._system(answer, 1.0, False)
        return float((matrix @ answer - load)[2 * count + np.asarray(numbers)].sum())

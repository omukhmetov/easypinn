"""Classical solver for steady flow of an incompressible fluid on tetrahedra.

Taylor-Hood finite elements, as in fluid.py: velocity is quadratic in each cell,
pressure is linear. In a solid the equations are too many to solve at once, so each
step is solved by trial directions, helped by the exact solution of its parts. Used
only to check the network's answer.
"""

from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, gmres, spilu, splu

from .mesh import face_sizes, measures

# Fourteen places in a tetrahedron and their weights: exact for polynomials of degree 5.
_PAIRS = list(combinations(range(4), 2))
_PLACES, _WEIGHTS = [], []
for _far, _part in ((0.31088591926330061, 0.11268792571801585), (0.092735250310891226, 0.073493043116361950)):
    for _k in range(4):
        _PLACES.append(np.where(np.arange(4) == _k, 1 - 3 * _far, _far))
        _WEIGHTS.append(_part)
for _pair in _PAIRS:
    _PLACES.append(np.where(np.isin(np.arange(4), _pair), 0.045503704125649649, 0.5 - 0.045503704125649649))
    _WEIGHTS.append(0.042546020777081466)
_PLACES, _WEIGHTS = np.array(_PLACES), np.array(_WEIGHTS)


def _quadratic(nodes, cells):
    """Slopes of the linear functions, values of the quadratic ones, and slopes of these: cell, place, axis, function."""
    system = np.concatenate([np.ones((len(cells), 4, 1)), nodes[cells]], axis=2)
    slopes = np.linalg.inv(system)[:, 1:, :]
    share = _PLACES
    hat = np.concatenate(
        [share * (2 * share - 1), np.stack([4 * share[:, i] * share[:, j] for i, j in _PAIRS], 1)], axis=1
    )
    bent = np.concatenate([
        np.einsum("qi,tai->tqai", 4 * share - 1, slopes),
        np.stack([
            4 * (np.einsum("q,ta->tqa", share[:, i], slopes[:, :, j]) + np.einsum("q,ta->tqa", share[:, j], slopes[:, :, i]))
            for i, j in _PAIRS
        ], axis=3),
    ], axis=3)
    return slopes, hat, bent


def solve_solid_flow(nodes, cells, middle, count, viscosity, density, held, guess=None):
    """Return velocity at corners and middles, pressure at corners, and how far it got.

    middle: numbers of the side middles of each cell; count: corners and middles together.
    held: the numbers where the velocity is given, and the velocities. Where nothing is held
    the fluid leaves freely. How far: 1 if the flow was found, else the largest part of the
    density for which it was. guess: velocity to start from.
    """
    size, corners = measures(nodes, cells), len(nodes)
    share = _PLACES
    slopes, hat, bent = _quadratic(nodes, cells)
    weight = size[:, None] * _WEIGHTS
    full = np.concatenate([cells, middle], axis=1)
    rows, columns = np.repeat(full, 10, axis=1).ravel(), np.tile(full, 10).ravel()

    def gather(local):
        return coo_matrix((local.ravel(), (rows, columns)), shape=(count, count)).tocsr()

    # Weighed functions, flat in the places: products of these are fast.
    rate = (bent * np.sqrt(weight)[:, :, None, None]).reshape(len(cells), -1, 10)
    friction = gather(viscosity * rate.transpose(0, 2, 1) @ rate)
    push = [
        coo_matrix(
            (-np.einsum("tq,qk,tqj->tkj", weight, share, bent[:, :, axis], optimize=True).ravel(),
             (np.repeat(cells, 10, axis=1).ravel(), np.tile(full, 4).ravel())),
            shape=(corners, count),
        ).tocsr()
        for axis in range(3)
    ]
    fixed, values = held
    loose = np.setdiff1d(np.unique(full), fixed)
    moving = len(loose)
    # Where the speed is given all around a corner, nothing tells the pressure: leave it at zero.
    used = np.unique(cells[~np.isin(full, fixed).all(1)])
    known = np.concatenate([fixed + axis * count for axis in range(3)])
    free = np.concatenate([*(loose + axis * count for axis in range(3)), used + 3 * count])
    answer = np.zeros(3 * count + corners)
    lumps = coo_matrix(
        ((size[:, None, None] * (np.ones((4, 4)) + np.eye(4)) / 20).ravel(),
         (np.repeat(cells, 4, axis=1).ravel(), np.tile(cells, 4).ravel())), shape=(corners, corners),
    ).tocsr()
    lumps = splu(lumps[used][:, used].tocsc())
    # A quadratic function from a linear one: the mean of both ends in the middle of a side.
    ends, middles = np.unique(middle, return_index=True)
    first, second = (cells[:, [pair[k] for pair in _PAIRS]].ravel()[middles] for k in (0, 1))
    simpler = coo_matrix(
        (np.concatenate([np.ones(corners), np.full(2 * len(ends), 0.5)]),
         (np.concatenate([np.arange(corners), ends, ends]), np.concatenate([np.arange(corners), first, second]))),
        shape=(count, corners),
    ).tocsr()[loose][:, loose[loose < corners]]
    pulls = [part.T.tocsr() for part in push]
    drains = [part[loose][:, used] for part in pulls]
    halves = {}

    def step(answer, density, exact):
        """The next answer. exact: Newton's step, else a safer one."""
        u = answer[: 3 * count].reshape(3, count)
        blocks = [[friction if a == b else None for b in range(3)] for a in range(3)]
        load = np.zeros(len(answer))
        if density:
            here = np.einsum("qi,ati->atq", hat, u[:, full], optimize=True)
            along = np.einsum("atq,tqaj->tqj", here, bent, optimize=True) * (density * weight)[:, :, None]
            carry = friction + gather(np.einsum("qi,tqj->tij", hat, along, optimize=True))
            blocks = [[carry if a == b else None for b in range(3)] for a in range(3)]
            if exact:
                change = np.einsum("tqbi,ati->abtq", bent, u[:, full], optimize=True)  # slope of part a along b
                both = np.einsum("qi,qj->qij", hat, hat).reshape(len(hat), -1)
                for a in range(3):
                    for b in range(3):
                        extra = gather((density * weight * change[a, b]) @ both)
                        blocks[a][b] = extra if blocks[a][b] is None else blocks[a][b] + extra
                    force = (density * weight * (here * change[a]).sum(0)) @ hat
                    np.add.at(load, full + a * count, force)

        def times(answer):
            """The left side of all equations. The table of it as a whole would need much memory."""
            u, pressure = answer[: 3 * count].reshape(3, count), answer[3 * count :]
            sides = [sum(block @ part for block, part in zip(row, u) if block is not None) + pull @ pressure
                     for row, pull in zip(blocks, pulls)]
            return np.concatenate([*sides, sum(part @ speed for part, speed in zip(push, u))])

        def inner(change):
            whole = np.zeros(len(answer))
            whole[free] = change
            return times(whole)[free]

        given = answer.copy()
        given[known] = values.T.ravel()
        miss = (load - times(given))[free]
        still = np.zeros(len(answer))
        still[known] = given[known]
        goal = max(1e-9 * np.linalg.norm((load - times(still))[free]), 1e-2 * np.linalg.norm(miss))

        def attempt(most):
            half = halves["speed"]

            def helped(miss):
                pressure = -viscosity * lumps.solve(miss[3 * moving :])
                rest = miss[: 3 * moving] - np.concatenate([pull @ pressure for pull in drains])
                return np.concatenate([half.solve(rest.reshape(3, moving).T).T.ravel(), pressure])

            return _directions(inner, miss, helped, goal, most)

        def factor():
            now = (blocks[0][0] if not exact else carry if density else friction)[loose][:, loose]
            halves["speed"] = _exact(now) if "exact" in halves else _Levels(now, simpler)

        # The solved part of an earlier step often helps well enough.
        change, good = attempt(60) if "speed" in halves and density else (None, False)
        if not good:
            factor()
            change, good = attempt(200)
        if not good and "exact" not in halves:
            # A fast flow needs the exact solution of this part, and more memory.
            halves["exact"] = True
            factor()
            change, _ = attempt(200)
        new = given
        new[free] += change
        return new

    def settle(answer, density, safe, most):
        """Repeat steps until nothing moves: `safe` careful ones, then Newton's."""
        for number in range(most):
            new = step(answer, density, number >= safe)
            moved, length = np.linalg.norm((new - answer)[: 3 * count]), np.linalg.norm(new[: 3 * count])
            answer = new
            if not np.isfinite(moved) or length == 0 or moved > 1e3 * length:
                break
            if moved < 1e-5 * length or not density:
                return answer, True
        return answer, False

    if guess is None:
        # Slow flow first, then the full equation.
        answer[known] = values.T.ravel()
        slow, _ = settle(answer, 0, 0, 1)
        answer, reached = settle(slow, density, 3, 12)
    else:
        answer[: 3 * count] = guess.T.ravel()
        answer[known] = values.T.ravel()
        answer, reached = settle(answer, density, 0, 8)
    if not reached and guess is None:
        # Let the inertia grow little by little, from one flow found to the next.
        answer, done, more = slow, 0.0, 0.2
        while done < 1 and more > 0.02:
            part = min(1.0, done + more)
            new, good = settle(answer, density * part**2, 0 if done else 3, 8)
            if good:
                answer, done, more = new, part, more * 1.5
            else:
                more /= 2
        reached = done**2
    return answer[: 3 * count].reshape(3, count).T, answer[3 * count :], float(reached)


def solve_solid_heat(nodes, cells, middle, drift, fixed, fluxes):
    """Heat carried by a flow: the temperature at corners and side middles, also quadratic in each cell.

    drift: velocity over diffusivity at corners and middles. fixed: {number: temperature}.
    fluxes: [(faces with their three side middles, slope of the temperature through each)].
    """
    count, size = len(drift), measures(nodes, cells)
    slopes, hat, bent = _quadratic(nodes, cells)
    full = np.concatenate([cells, middle], axis=1)
    weight = size[:, None] * _WEIGHTS
    speed = np.einsum("qi,tia->tqa", hat, drift[full], optimize=True)
    along = np.einsum("tqa,tqai->tqi", speed, bent, optimize=True)
    rate = (bent * np.sqrt(weight)[:, :, None, None]).reshape(len(cells), -1, 10)
    local = rate.transpose(0, 2, 1) @ rate + np.einsum("qi,tqj->tij", hat, along * weight[:, :, None], optimize=True)
    # A little more spreading along the flow, only where the equation is missed, stops false ripples.
    crossed = np.abs(np.einsum("ta,tai->ti", speed.mean(1), slopes)).sum(1)
    delay = 1 / np.sqrt((2 * crossed) ** 2 + (12 * (slopes**2).sum((1, 2))) ** 2)
    curved = np.concatenate([4 * (slopes**2).sum(1), np.stack([8 * (slopes[:, :, i] * slopes[:, :, j]).sum(1) for i, j in _PAIRS], 1)], 1)
    local += np.einsum("tqi,tqj->tij", along * (weight * delay[:, None])[:, :, None], along - curved[:, None], optimize=True)
    rows, columns = np.repeat(full, 10, axis=1).ravel(), np.tile(full, 10).ravel()
    matrix = coo_matrix((local.ravel(), (rows, columns)), shape=(count, count)).tocsr()
    load = np.zeros(count)
    for faces, values in fluxes:
        np.add.at(load, faces[:, 3:], (values * face_sizes(nodes, faces[:, :3]) / 3)[:, None])
    answer = np.zeros(count)
    known = np.fromiter(fixed, int)
    answer[known] = np.fromiter(fixed.values(), float)
    free = np.setdiff1d(np.unique(full), known)
    inner, right = matrix[free][:, free], (load - matrix @ answer)[free]
    try:
        helper = spilu(inner.tocsc(), drop_tol=1e-3, fill_factor=8)
        answer[free], left = gmres(inner, right, rtol=1e-8, maxiter=10, restart=50, M=LinearOperator(inner.shape, helper.solve))
    except RuntimeError:  # the rough factors do not exist
        left = 1
    if left:
        answer[free] = splu(inner.tocsc()).solve(right)
    return answer


def _exact(matrix):
    return splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})


class _Levels:
    """A good guess for the solution of matrix @ x = b.

    What changes slowly from place to place is found exactly with linear functions,
    what is left with a few simple steps. It needs far less memory than an exact solution.
    """

    _STEPS = 4

    def __init__(self, matrix, simpler):
        self._matrix, self._simpler = matrix, simpler
        self._own = 1 / matrix.diagonal()[:, None]
        self._coarse = _exact(simpler.T @ matrix @ simpler)
        look = np.random.default_rng(0).normal(size=(matrix.shape[0], 1))
        for _ in range(12):
            look /= np.linalg.norm(look)
            look = self._own * (matrix @ look)
        self._top = 1.15 * np.linalg.norm(look)

    def _smooth(self, answer, miss):
        """Steps of Chebyshev: they remove what changes quickly from place to place."""
        middle, reach = 0.55 * self._top, 0.45 * self._top
        ratio = reach / middle
        move = self._own * miss / middle
        for number in range(self._STEPS):
            answer = answer + move
            if number == self._STEPS - 1:
                return answer
            miss = miss - self._matrix @ move
            new = 1 / (2 * middle / reach - ratio)
            move = new * ratio * move + 2 * new / reach * self._own * miss
            ratio = new

    def solve(self, right):
        answer = self._smooth(np.zeros_like(right), right)
        miss = right - self._matrix @ answer
        answer = answer + self._simpler @ self._coarse.solve(self._simpler.T @ miss)
        return self._smooth(answer, right - self._matrix @ answer)


def _directions(matrix, miss, helped, goal, most):
    """Reduce the miss of matrix(change) = miss along directions that `helped` proposes (GMRES)."""
    start = np.linalg.norm(miss)
    if start <= goal:
        return np.zeros(len(miss)), True
    basis, table = np.empty((most + 1, len(miss))), np.zeros((most + 1, most))
    basis[0] = miss / start
    for k in range(most):
        new = matrix(helped(basis[k]))
        for _ in range(2):
            along = basis[: k + 1] @ new
            new = new - along @ basis[: k + 1]
            table[: k + 1, k] += along
        table[k + 1, k] = np.linalg.norm(new)
        basis[k + 1] = new / max(table[k + 1, k], 1e-300)
        wanted = np.zeros(k + 2)
        wanted[0] = start
        shares = np.linalg.lstsq(table[: k + 2, : k + 1], wanted, rcond=None)[0]
        good = np.linalg.norm(table[: k + 2, : k + 1] @ shares - wanted) <= goal
        if good or table[k + 1, k] < 1e-14 * start:
            break
    return helped(shares @ basis[: k + 1]), bool(good)

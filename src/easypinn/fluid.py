"""Classical solver for steady flow of an incompressible fluid on triangles.

Taylor-Hood finite elements: velocity is quadratic in each triangle, pressure is
linear. Used only to check the network's answer.
"""

import numpy as np
from scipy.sparse import block_diag, bmat, coo_matrix, csr_matrix
from scipy.sparse.linalg import ArpackError, eigs, splu

from .mesh import measures

# Seven places in a triangle and their weights: exact for polynomials of degree 5.
_A, _B = (6 - np.sqrt(15)) / 21, (6 + np.sqrt(15)) / 21
_PLACES = np.array(
    [[1 / 3] * 3]
    + [np.roll([1 - 2 * _A, _A, _A], k) for k in range(3)]
    + [np.roll([1 - 2 * _B, _B, _B], k) for k in range(3)]
)
_WEIGHTS = np.array([9 / 40] + [(155 - np.sqrt(15)) / 1200] * 3 + [(155 + np.sqrt(15)) / 1200] * 3)
_PAIRS = [(0, 1), (0, 2), (1, 2)]


def solve_flow(nodes, cells, middle, count, viscosity, density, held, pin_pressure, guess=None, grows=None):
    """Return velocity at corners and middles, pressure at corners, how far it got, and how it grows.

    middle: numbers of the side middles of each cell; count: corners and middles
    together. held: {number: (velocity x, velocity y)}. Where nothing is held the
    fluid leaves freely. pin_pressure: set the pressure to zero at one node, needed
    when the fluid leaves nowhere. How far: 1 if the flow was found, else the largest
    part of the density for which it was. guess: velocity to start from. grows: a usual rate of
    change, speed over width; then the last answer says how fast a small disturbance
    of this flow grows (above zero) or dies out, and how fast it swings. Else it is None.
    """
    good = measures(nodes, cells) > 1e-9 * np.median(measures(nodes, cells))
    cells, middle = cells[good], middle[good]
    size = measures(nodes, cells)
    system = np.concatenate([np.ones((len(cells), 3, 1)), nodes[cells]], axis=2)
    slopes = np.linalg.inv(system)[:, 1:, :]
    share = _PLACES
    hat = np.concatenate(
        [share * (2 * share - 1), np.stack([4 * share[:, i] * share[:, j] for i, j in _PAIRS], 1)], axis=1
    )
    # Slopes of the quadratic functions: cell, place, axis, function.
    bent = np.concatenate([
        np.einsum("qi,tai->tqai", 4 * share - 1, slopes),
        np.stack([
            4 * (np.einsum("q,ta->tqa", share[:, i], slopes[:, :, j]) + np.einsum("q,ta->tqa", share[:, j], slopes[:, :, i]))
            for i, j in _PAIRS
        ], axis=3),
    ], axis=3)
    weight = size[:, None] * _WEIGHTS
    full = np.concatenate([cells, middle], axis=1)
    rows, columns = np.repeat(full, 6, axis=1).ravel(), np.tile(full, 6).ravel()

    def gather(local):
        return coo_matrix((local.ravel(), (rows, columns)), shape=(count, count)).tocsr()

    friction = gather(viscosity * np.einsum("tq,tqai,tqaj->tij", weight, bent, bent))
    corners = len(nodes)
    push = [
        coo_matrix(
            (-np.einsum("tq,qk,tqj->tkj", weight, share, bent[:, :, axis]).ravel(),
             (np.repeat(cells, 6, axis=1).ravel(), np.tile(full, 3).ravel())),
            shape=(corners, count),
        ).tocsr()
        for axis in range(2)
    ]
    used = np.unique(cells)
    fixed = np.array(sorted(held), int)
    values = np.array([held[number] for number in fixed.tolist()], float)
    known = np.concatenate([fixed, fixed + count])
    lonely = np.setdiff1d(np.arange(count), np.unique(full))
    idle = np.concatenate([lonely, lonely + count, 2 * count + np.setdiff1d(np.arange(corners), used)])
    if pin_pressure:
        idle = np.append(idle, 2 * count + used[0])
    answer = np.zeros(2 * count + corners)
    answer[known] = values.T.ravel()
    free = np.setdiff1d(np.arange(len(answer)), np.concatenate([known, idle]))

    def system(answer, density, exact):
        """The matrix and right side of the next step. exact: Newton's, else a safer one."""
        u = answer[: 2 * count].reshape(2, count)
        here = np.einsum("qi,ati->atq", hat, u[:, full])
        change = np.einsum("tqbi,ati->abtq", bent, u[:, full])  # slope of part a along b
        blocks = [[friction, None], [None, friction]]
        load = np.zeros(len(answer))
        if density:
            along = np.einsum("atq,tqaj->tqj", here, bent)
            carry = gather(density * np.einsum("tq,qi,tqj->tij", weight, hat, along))
            blocks = [[friction + carry, None], [None, friction + carry]]
            if exact:
                for a in range(2):
                    for b in range(2):
                        extra = gather(density * np.einsum("tq,qi,tq,qj->tij", weight, hat, change[a, b], hat))
                        blocks[a][b] = extra if blocks[a][b] is None else blocks[a][b] + extra
                    force = density * np.einsum("tq,qi,btq,btq->ti", weight, hat, here, change[a])
                    np.add.at(load, full + a * count, force)
        matrix = bmat([
            [blocks[0][0], blocks[0][1], push[0].T],
            [blocks[1][0], blocks[1][1], push[1].T],
            [push[0], push[1], csr_matrix((corners, corners))],
        ]).tocsr()
        return matrix, load

    def settle(answer, density, safe, most):
        """Repeat steps until nothing moves: `safe` careful ones, then Newton's."""
        for step in range(most):
            matrix, load = system(answer, density, step >= safe)
            right = load - matrix[:, known] @ answer[known]
            new = answer.copy()
            new[free] = splu(matrix[free][:, free].tocsc()).solve(right[free])
            moved, size = (np.linalg.norm(part) for part in (new[: 2 * count] - answer[: 2 * count], new[: 2 * count]))
            answer = new
            if not np.isfinite(moved) or size == 0:
                break
            if moved < 1e-8 * size or not density:
                return answer, True
        return answer, False

    if guess is None:
        # Slow flow first, then the full equation.
        slow, reached = settle(answer, 0, 0, 1)
        answer, reached = settle(slow, density, 4, 16)
    else:
        slow = None
        answer[: 2 * count] = guess.T.ravel()
        answer[known] = values.T.ravel()
        answer, reached = settle(answer, density, 0, 12)
    if not reached and slow is not None:
        # Let the inertia grow little by little, from one flow found to the next.
        answer, done, step = slow, 0.0, 0.1
        while done < 1 and step > 0.004:
            share = min(1.0, done + step)
            new, good = settle(answer, density * share**2, 0 if done else 3, 9)
            if good:
                answer, done, step = new, share, step * 1.5
            else:
                step /= 2
        reached = done**2
    growth = None
    if grows and reached == 1 and density:
        growth = _growth(system(answer, density, True)[0][free][:, free], free, 2 * count, grows, block_diag(
            [gather(density * np.einsum("tq,qi,qj->tij", weight, hat, hat))] * 2 + [csr_matrix((corners, corners))]
        ).tocsr()[free][:, free])
    return answer[: 2 * count].reshape(2, count).T, answer[2 * count :], float(reached), growth


def _growth(matrix, free, moving, usual, mass):
    """The fastest growing small disturbance: how fast it grows and how fast it swings."""
    found = []
    # Look near several rates of swinging: none, and those usual behind obstacles.
    for rate in (0.0, 1.0, 2.5, 5.0):
        try:
            values = eigs(-matrix.astype(complex).tocsc(), k=6, M=mass.astype(complex).tocsc(), sigma=(0.05 + 1j * rate) * usual, return_eigenvectors=False,
                          v0=np.ones(len(free), complex), tol=1e-3, maxiter=60)
        except (RuntimeError, ArpackError):
            continue
        found += values[np.isfinite(values)].tolist()
    if not found:
        return None
    worst = max(found, key=lambda value: value.real)
    return worst.real, abs(worst.imag)

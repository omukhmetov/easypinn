"""The balance of forces and of heat, summed over small cells between the training points.

At a sharp edge the terms of the equation grow without limit, so a network that
looks at them in single points is misled there. Sums over the cells around a point
stay finite: what goes in must come out. All these sums together count as much as
the false motion, or the false heat, that they would cause.
"""

import warnings

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.spatial import Delaunay

from . import mesh
from .inputs import DTYPE

_PIECE = {"cpu": 1200, "cuda": 9600}  # cells looked at together: more would need much memory, a graphics card is slow with small ones
# Places in each cell, as shares of its corners: 3 in a triangle, 4 in a tetrahedron.
SHARES = {2: np.full((3, 3), 1 / 6) + np.eye(3) / 2, 3: np.full((4, 4), 0.1381966) + np.eye(4) * 0.4472136}
AT_ONCE = len(SHARES[2])


class Part:
    """One kind of condition that Newton's steps look at.

    compute(network, share, piece) gives a table with a row for each condition and a
    column for each place; it asks the network once. pieces: into how many tables it is cut.
    together: how many places in a row are summed up. gather(piece, numbers) turns the
    numbers of a table, one below the other, into misses, and weigh changes them so
    that the sum of their squares counts. name: what the condition is called in the
    history of the training; strength: by how much weigh has made the misses larger.
    """

    pieces, together = 1, 1

    def __init__(self, compute, name=None, strength=1.0):
        self.compute, self.name, self.strength = compute, name, strength

    def gather(self, piece, numbers):
        return numbers

    def collect(self, piece, separate, table):
        """How each miss depends on the weights, from a table that `separate` has answered, see _Separate."""
        return self.gather(piece, separate.backward(table))

    def weigh(self, misses):
        return misses

    def misses(self, network, share):
        """All weighed misses for these weights of the network."""
        return self.weigh(sum(
            self.gather(k, self.compute(network, share, k).reshape(-1, 1)) for k in range(self.pieces)
        ))[:, 0]


class Mean(Part):
    """The mean of the numbers at all places must be zero."""

    def gather(self, piece, numbers):
        return numbers.mean(0, keepdim=True)


class Alike(Part):
    """Numbers that must all be the same within each chain; what they are is not known."""

    def __init__(self, compute, chain, *known):
        super().__init__(compute, *known)
        self._chain = torch.as_tensor(chain)
        self._count = torch.bincount(self._chain)[:, None]

    def gather(self, piece, numbers):
        sums = torch.zeros(len(self._count), numbers.shape[1], dtype=numbers.dtype)
        return numbers - (sums.index_add_(0, self._chain, numbers) / self._count)[self._chain]


class Cells:
    """Triangles or tetrahedra between the outline of a shape and the given places inside it."""

    def __init__(self, shape, places, between=()):
        """between: further places on the outline."""
        border = np.unique(shape.faces)
        places = places[~shape.hugs(places)]
        nodes = np.vstack([shape.nodes[border], *([between] if len(between) else []), places])
        corners = shape.dimensions + 1
        cells = Delaunay(nodes).simplices
        size = mesh.measures(nodes, cells)
        good = (size > 1e-6 * np.median(size)) & shape.fills(nodes, cells, np.arange(len(nodes)) < len(border) + len(between))
        self.nodes, self.cells, self.size = nodes, cells[good], size[good]
        self.border, self.between = len(border), len(between)  # these nodes come first
        self.numbers = np.full(len(shape.nodes), -1)
        self.numbers[border] = np.arange(len(border))  # from the shape's nodes to ours
        self.at_once = corners
        self.places = (SHARES[shape.dimensions] @ nodes[self.cells]).reshape(-1, corners - 1)
        system = np.concatenate([np.ones((len(self.cells), corners, 1)), nodes[self.cells]], axis=2)
        self.slopes = np.linalg.inv(system)[:, 1:, :]  # of the function that is 1 at one node
        # What is lost in a cell belongs to its corners as near as it happens to them: for each corner
        # but the last one, how much more than an even share of each place it gets, and who gets that.
        self.tilts = SHARES[shape.dimensions][:, :-1] - 1 / corners
        self.gives = np.repeat(np.eye(corners)[:-1, None] - np.eye(corners)[-1], len(self.cells), axis=1)

    def means(self, rows):
        """The table that Balance wants, with sources, link and uneven=gives: rows has a column for each place."""
        rows = rows.unflatten(1, (-1, self.at_once))
        return torch.cat([rows.mean(2), (rows[-1, :, :, None] * _tensor(self.tilts)).mean(1).T])


    def kept(self, rows):
        """What stays in each cell, and how unevenly it does, for quantities with a row each: see gives."""
        rows = rows.unflatten(1, (-1, self.at_once))
        tilts = _tensor(self.tilts)
        return rows.mean(2), torch.cat([(row[:, :, None] * tilts).mean(1).T for row in rows])


class Balance(Part):
    """Sums over the cells around each node, except the `held` ones where the answer is given.

    compute gives, for each place in a cell, `across` pairs of numbers: what goes along x
    and along y; and if sources is set, one more row with what appears there.
    carried: how fast the flow takes the quantity along through each cell, compared with
    how fast it spreads by itself. A miss that is soon carried away counts less.
    uneven: for further rows of compute, how much each cell gives to each of its corners.
    stays: how much of a miss the shape keeps as heat, for shapes without a given temperature.
    """

    def __init__(self, compute, name, cells, held, unit, strength, link, sources=False, load=None, carried=None, uneven=(), stays=0):
        super().__init__(compute, name, strength)
        self._made = cells, held, unit, strength, link, load, carried
        self.together, axes = cells.at_once, cells.nodes.shape[1]
        nodes, size = cells.nodes, cells.size
        free = np.setdiff1d(np.unique(cells.cells), held)
        number = np.full(len(nodes), -1)
        number[free] = np.arange(len(free))
        rows, columns = number[cells.cells].ravel(), np.repeat(np.arange(len(size)), axes + 1)
        own = rows >= 0

        def table(values):
            return coo_matrix((values.ravel()[own], (rows[own], columns[own])), (len(free), len(size))).tocsr()

        weights = np.asarray(table(np.repeat(size[:, None] / (axes + 1), axes + 1, axis=1)).sum(1)).ravel() if stays else None
        slopes = [table(cells.slopes[:, axis] * size[:, None] * unit) for axis in range(axes)]
        stiff = sum(part @ coo_matrix((1 / size, (range(len(size)),) * 2)).tocsr() @ part.T for part in slopes)
        if carried is not None:
            along = sum(part @ coo_matrix((speed / np.sqrt(size), (range(len(size)),) * 2)).tocsr() for part, speed in zip(slopes, carried))
            stiff = stiff + along @ along.T
        if stays:
            stiff = stiff + coo_matrix((stays * weights, (range(len(free)),) * 2))
        # With this the squares add up to the energy of the false motion that the misses cause.
        half = torch.linalg.cholesky(torch.as_tensor(stiff.toarray()))
        half = torch.linalg.solve_triangular(half, torch.eye(len(half), dtype=DTYPE), upper=False)
        self._half = half * strength / np.sqrt(size.sum())
        self._rough = self._half.float()
        shares = table(np.repeat(size[:, None] / (axes + 1), axes + 1, axis=1)) if sources else None
        self._load = None if load is None else load[free]
        given, uneven = uneven, [table(part * size[:, None]) for part in uneven]
        self._link, self._equations = link, len(link)
        self._number, self._local = torch.as_tensor(number[cells.cells]), []
        for part in (*(cells.slopes[:, axis] * size[:, None] * unit for axis in range(axes)),
                     *([np.repeat(size[:, None] / (axes + 1), axes + 1, axis=1)] if sources else []), *(part * size[:, None] for part in given)):
            self._local.append(torch.as_tensor(part, dtype=torch.float32))
        cuts = np.array_split(np.arange(len(size)), len(size) // _PIECE[self._half.device.type] + 1)
        self.pieces, self.cuts = len(cuts), cuts
        self._sums = []
        for cut in cuts:
            both = [_sparse(part[:, cut]) for part in (*slopes, *([shares] if sources else []), *uneven)]
            self._sums.append([
                [(k, both[axis]) for axis, k in enumerate(row) if k is not None] for row in link
            ])

    def with_storage(self, compute, rows, stays, ease=1.0):
        """The same balance if the shape also stores something, for each equation: compute gives further rows for what is stored.

        rows: for each equation the number of its row of means; after them come, for each, the rows of cells.gives.
        """
        cells, held, unit, strength, link, load, carried = self._made
        strength = strength / (1 + stays) ** (0.5 * ease)  # a miss that lasts a short time only does less harm
        axes, last = cells.nodes.shape[1], max(rows) + 1
        link = tuple((*line[:axes], row, *range(last + k * axes, last + (k + 1) * axes)) for k, (line, row) in enumerate(zip(link, rows)))
        return Balance(compute, self.name, cells, held, unit, strength, link, True, load, carried, cells.gives, stays)

    def gather(self, piece, numbers):
        kinds = numbers.unflatten(0, (-1, len(self.cuts[piece])))
        out = torch.cat([sum(part[numbers.dtype] @ kinds[k] for k, part in row) for row in self._sums[piece]])
        if self._load is not None and piece == 0 and numbers.shape[1] == 1:
            out = out + torch.as_tensor(np.tile(self._load, self._equations)[:, None])
        return out

    def collect(self, piece, separate, table):
        """The same as gather() for the slopes. Each cell gives its share to its corners first: there are fewer of these than rows."""
        cut, free = self.cuts[piece], len(self._half)
        at = slice(cut[0], cut[-1] + 1)
        corners = [sum(self._local[axis][at] * table[k][:, None] for axis, k in enumerate(row) if k is not None) for row in self._link]
        place = torch.stack([torch.where(self._number[at] < 0, self._equations * free, self._number[at] + k * free) for k in range(self._equations)], 1)
        place, out = place.flatten(1), None
        for start, stop, rows in separate.pieces(torch.cat(corners, 1).T):
            if out is None:
                out = torch.zeros(self._equations * free + 1, rows.shape[2], dtype=rows.dtype)
            out.index_add_(0, place[start:stop].flatten(), rows.flatten(0, 1))
        return out[:-1]

    def weigh(self, misses):
        half = self._half if misses.dtype == DTYPE else self._rough
        return torch.cat([half @ part for part in misses.chunk(self._equations)])


def _tensor(array):
    return torch.tensor(np.asarray(array), dtype=DTYPE)


def _sparse(table):
    """The same table for torch, in both precisions."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch calls these tables new
        exact = torch.sparse_csr_tensor(torch.as_tensor(table.indptr), torch.as_tensor(table.indices),
                                        torch.as_tensor(table.data), table.shape)
    return {DTYPE: exact, torch.float32: exact.to(torch.float32)}

"""Triangles (in 2D) and tetrahedra (in 3D). Everything works for both.

A cell is a row of 3 or 4 node numbers; a face is a side of a cell on the
outline: an edge in 2D, a triangle in 3D.
"""

import math
from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import LinearOperator, cg, gmres, spilu, spsolve


def measures(nodes, cells):
    """Area of each triangle or volume of each tetrahedron."""
    corners = nodes[cells]
    sides = corners[:, 1:] - corners[:, :1]
    return np.abs(np.linalg.det(sides)) / math.factorial(nodes.shape[1])


def outline(cells):
    """Faces that belong to one cell only, and the node of that cell opposite to each."""
    size = cells.shape[1]
    faces = np.concatenate([np.delete(cells, k, axis=1) for k in range(size)])
    behind = np.concatenate([cells[:, k] for k in range(size)])
    faces = np.sort(faces, axis=1)
    unique, first, count = np.unique(faces, axis=0, return_index=True, return_counts=True)
    return unique[count == 1], behind[first[count == 1]]


def face_sizes(nodes, faces):
    """Length of each edge or area of each triangle."""
    sides = nodes[faces[:, 1:]] - nodes[faces[:, :1]]
    gram = np.einsum("fik,fjk->fij", sides, sides)
    return np.sqrt(np.abs(np.linalg.det(gram))) / math.factorial(faces.shape[1] - 1)


def outward_normals(nodes, faces, behind):
    sides = nodes[faces[:, 1:]] - nodes[faces[:, :1]]
    if nodes.shape[1] == 2:
        normal = np.stack([sides[:, 0, 1], -sides[:, 0, 0]], axis=1)
    else:
        normal = np.cross(sides[:, 0], sides[:, 1])
    normal = normal / np.linalg.norm(normal, axis=1)[:, None]
    inward = ((nodes[behind] - nodes[faces[:, 0]]) * normal).sum(1) > 0
    return np.where(inward[:, None], -normal, normal)


def middles(cells, first):
    """Number the middles of all sides, starting from first.

    Returns the pairs of nodes the middles lie between, and the middles of each
    cell in the order of combinations(corners, 2).
    """
    pairs = list(combinations(range(cells.shape[1]), 2))
    sides = np.sort(cells[:, pairs].reshape(-1, 2), axis=1)
    unique, place = np.unique(sides, axis=0, return_inverse=True)
    return unique, place.reshape(-1, len(pairs)) + first


def refine(nodes, cells):
    """Cut every triangle into 4 or tetrahedron into 8.

    Returns the new nodes and cells, and the pairs of old nodes that the added
    nodes lie between, in order.
    """
    size = cells.shape[1]
    pairs = list(combinations(range(size), 2))
    unique, middle = middles(cells, len(nodes))
    m = {pair: middle[:, k] for k, pair in enumerate(pairs)}
    corner = [cells[:, k] for k in range(size)]
    if size == 3:
        parts = [
            (corner[0], m[0, 1], m[0, 2]), (corner[1], m[0, 1], m[1, 2]),
            (corner[2], m[0, 2], m[1, 2]), (m[0, 1], m[1, 2], m[0, 2]),
        ]
    else:
        parts = [
            (corner[0], m[0, 1], m[0, 2], m[0, 3]), (corner[1], m[0, 1], m[1, 2], m[1, 3]),
            (corner[2], m[0, 2], m[1, 2], m[2, 3]), (corner[3], m[0, 3], m[1, 3], m[2, 3]),
            (m[0, 1], m[2, 3], m[0, 2], m[0, 3]), (m[0, 1], m[2, 3], m[0, 3], m[1, 3]),
            (m[0, 1], m[2, 3], m[1, 3], m[1, 2]), (m[0, 1], m[2, 3], m[1, 2], m[0, 2]),
        ]
    finer = np.concatenate([np.stack(part, axis=1) for part in parts])
    return np.vstack([nodes, nodes[unique].mean(1)]), finer, unique


def refine_faces(faces, numbers):
    """Cut faces the same way. numbers maps a sorted pair of nodes to the node between them."""
    out = []
    for face in faces.tolist():
        if len(face) == 2:
            m = numbers[tuple(sorted(face))]
            out += [(face[0], m), (m, face[1])]
        else:
            a, b, c = sorted(face)
            ab, bc, ac = numbers[a, b], numbers[b, c], numbers[a, c]
            out += [(a, ab, ac), (b, ab, bc), (c, ac, bc), (ab, bc, ac)]
    return np.array(out)


def without_flat_cells(nodes, cells):
    """The same solid without completely flat tetrahedra.

    A flat cell joins two different cuts of one quadrilateral. Left out, it leaves a
    slit that a flow escapes through. So both sides get the same cut: a node is added
    where the two diagonals cross. Returns the nodes, with the added ones last, the cells, and for
    each added node the corners it lies between.
    """
    nodes, added, parents = np.asarray(nodes, float), [], []
    limit = 1e-6 * np.median(measures(nodes, cells))
    living = {number: tuple(cell) for number, cell in enumerate(cells.tolist())}
    around = {}
    for number, cell in living.items():
        for node in cell:
            around.setdefault(node, set()).add(number)

    def place(node):
        return nodes[node] if node < len(nodes) else added[node - len(nodes)]

    def cut(corners, new):
        """Every cell that holds all these corners becomes several that meet at the new node."""
        for number in set.intersection(*(around[corner] for corner in corners)):
            cell = living.pop(number)
            for node in cell:
                around[node].discard(number)
            for corner in corners:
                part = tuple(new if node == corner else node for node in cell)
                if len(set(part)) == 4:
                    enter(part)

    def enter(cell):
        number = enter.last = enter.last + 1
        living[number] = cell
        for node in cell:
            around.setdefault(node, set()).add(number)
        sides = np.array([place(node) for node in cell[1:]]) - place(cell[0])
        if abs(np.linalg.det(sides)) / 6 <= limit:
            waiting.append(number)

    enter.last = len(cells)
    waiting = np.flatnonzero(measures(nodes, cells) <= limit).tolist()
    for _ in range(20 * len(waiting) + 1):
        if not waiting:
            break
        number = waiting.pop(0)
        if number not in living:
            continue
        cell = living[number]
        corners = np.array([place(node) for node in cell])
        middle = corners - corners.mean(0)
        system = np.vstack([np.ones(4), middle.T / np.abs(middle).max()])
        relation = np.linalg.svd(system)[2][-1]
        relation = relation / np.abs(relation).max()
        one, other = np.flatnonzero(relation > 1e-3), np.flatnonzero(relation < -1e-3)
        if len(one) > len(other):
            one, other = other, one
        if len(one) == 1:  # a corner inside the triangle or on the edge of the others
            cut([cell[k] for k in other], cell[one[0]])
        elif len(one) == 2:
            shares = relation[one] / relation[one].sum()
            added.append(shares @ corners[one])
            parents.append([cell[k] for k in one])
            parents[-1] += [cell[k] for k in other]
            new = len(nodes) + len(added) - 1
            cut([cell[k] for k in one], new)
            cut([cell[k] for k in other], new)
    kept = np.array(list(living.values()))
    nodes = np.vstack([nodes, *added]) if added else nodes
    return nodes, kept[measures(nodes, kept) > limit], parents


def ties(cells, corners, count):
    """Stiffness of completely flat cells.

    Such a cell joins two different cuts of the same quadrilateral. As its volume
    goes to zero it only demands that u agrees where the two cuts cross.
    """
    step = np.linalg.norm(corners[:, 1:] - corners[:, :1], axis=2).max(1)
    placed = (corners - corners.mean(1, keepdims=True)) / step[:, None, None]
    system = np.concatenate([np.ones((*corners.shape[:2], 1)), placed], axis=2)
    relation = np.linalg.svd(system.transpose(0, 2, 1))[2][:, -1, :]
    local = relation[:, :, None] * relation[:, None, :] * 5 * step[:, None, None]
    size = cells.shape[1]
    rows, columns = np.repeat(cells, size, axis=1).ravel(), np.tile(cells, size).ravel()
    return coo_matrix((local.ravel(), (rows, columns)), shape=(count, count)).tocsr()


def interpolate(nodes, cells, values, places):
    """Values at places inside the cells, linear between the nodes."""
    size = measures(nodes, cells)
    cells = cells[size > 1e-6 * np.median(size)]
    system = np.concatenate([np.ones((*cells.shape, 1)), nodes[cells]], axis=2)
    slopes = np.linalg.inv(system)
    out = []
    for place in places:
        shares = np.einsum("k,tkj->tj", np.append(1.0, place), slopes)
        best = shares.min(1).argmax()  # the cell the place is in, or just beside
        out.append(shares[best] @ values[cells[best]])
    return np.array(out)


def upwind(speed, slopes):
    """For each cell how fast the flow passes its hat functions, and how much they lean against it (SUPG)."""
    along = np.einsum("tk,tki->ti", speed, slopes)
    reach = 2 / np.maximum(np.abs(along).sum(1), 1e-300)  # crossing time of the cell
    half = np.minimum((speed**2).sum(1) * reach / 4, 1e6)
    return along, reach / 2 * np.where(half > 1e-3, 1 / np.tanh(np.maximum(half, 1e-3)) - 1 / np.maximum(half, 1e-3), half / 3)


def finite_elements(nodes, cells, source, fixed, fluxes, drift=None):
    """Solve -laplacian(u) + drift . grad(u) = source with linear finite elements.

    source: function of places. fixed: {node: value}. fluxes: [(faces, values)].
    drift: for heat carried by a flow, a vector for each node or a function of places.
    """
    corners = nodes[cells]
    size = measures(nodes, cells)
    good = size > 1e-6 * np.median(size)
    flat_cells, flat_corners = cells[~good], corners[~good]
    corners, size, cells = corners[good], size[good], cells[good]
    count = cells.shape[1]
    system = np.concatenate([np.ones((len(cells), count, 1)), corners], axis=2)
    slopes = np.linalg.inv(system)[:, 1:, :]  # how each hat function changes in space
    local = np.einsum("tki,tkj->tij", slopes, slopes) * size[:, None, None]
    heat = source(corners.mean(1))
    push = (heat * size / count)[:, None] * np.ones(count)
    if drift is not None:
        # Streamline upwinding (SUPG) keeps a fast flow free of false ripples.
        along, delay = upwind(drift(corners.mean(1)) if callable(drift) else drift[cells].mean(1), slopes)
        local += (along[:, None, :] / count + delay[:, None, None] * along[:, :, None] * along[:, None, :]) * size[:, None, None]
        push = push + (delay * heat * size)[:, None] * along
    rows, columns = np.repeat(cells, count, axis=1).ravel(), np.tile(cells, count).ravel()
    matrix = coo_matrix((local.ravel(), (rows, columns)), shape=(len(nodes),) * 2).tocsr()
    if len(flat_cells):
        matrix = matrix + ties(flat_cells, flat_corners, len(nodes))

    load = np.zeros(len(nodes))
    np.add.at(load, cells, push)
    for faces, values in fluxes:
        np.add.at(load, faces, (values * face_sizes(nodes, faces) / faces.shape[1])[:, None])

    u = np.zeros(len(nodes))
    known = np.fromiter(fixed, int)
    u[known] = np.fromiter(fixed.values(), float)
    # Nodes of flat cells only take part too: their neighbors are tied to them.
    free = np.setdiff1d(np.unique(np.vstack([cells, flat_cells])), known)
    if len(free):
        inner, right = matrix[free][:, free], (load - matrix @ u)[free]
        if nodes.shape[1] == 2:
            u[free] = spsolve(inner.tocsc(), right)
        elif drift is not None:
            helper = spilu(inner.tocsc(), drop_tol=1e-3, fill_factor=8)
            u[free], _ = gmres(inner, right, rtol=1e-8, maxiter=200, M=LinearOperator(inner.shape, helper.solve))
        else:
            u[free], _ = cg(inner, right, rtol=1e-8, maxiter=5000, M=diags(1 / inner.diagonal()))
    return u

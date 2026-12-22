"""PoissonShape: steady state on any flat shape read from a CSV file."""

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .geometry import Geometry, outline_edges
from .inputs import DTYPE, field, require_finite
from .messages import fail
from .problem import Problem
from .result import ShapeResult

# How much more a miss on the outline counts than a miss inside.
OUTLINE_WEIGHT = 30.0


class Flux:
    """Heat entering through a group of points: Flux(5). Flux(0) is an insulated edge.

    In formulas it is the slope of u along the outward normal. A number or a
    string with x and y.
    """

    def __init__(self, value):
        self.value = value


class PoissonShape(Problem):
    """Steady state on a shape from a CSV file: -(u_xx + u_yy) = source.

    geometry: name of the CSV file, or a Geometry.
    source: a number or a string with x and y. A positive source heats the shape.
    boundary: a condition for each group in the file, such as
        {"hole": 100, "outer": "20 + x", "top": Flux(0)}.
    Groups that have numbers in the file's value column may be left out.
    """

    _hints = ("hint_smoother",)
    _result_type = ShapeResult

    def __init__(self, geometry, source, boundary=None):
        self.geometry = shape = geometry if isinstance(geometry, Geometry) else Geometry(geometry)
        self._source = field("source", source, ("x", "y"))
        self._collect(dict(boundary or {}))

        self._origin = torch.tensor(shape.nodes.min(0), dtype=DTYPE)
        heating = require_finite("source", self._source(*torch.tensor(shape.nodes.T, dtype=DTYPE)))
        fixed = np.array(list(self._fixed.values()))
        # Rough size of the answer: values on the outline, source and flux.
        thickness = 2 * shape_area(shape.nodes, shape.triangles) / outline_length(shape.nodes, shape.edges)
        flux = max((float(np.abs(q).max()) for _, q in self._fluxes), default=0.0)
        spread = float(np.ptp(fixed))
        rise = float(heating.abs().max()) * thickness**2 / 2 + flux * shape.size
        self._middle = float((fixed.max() + fixed.min()) / 2)
        self._scale = max(spread, rise) or 1.0

    def _collect(self, boundary):
        """Turn conditions on groups into fixed node values and fluxes through edges."""
        shape = self.geometry
        for name in boundary:
            if name not in shape.groups:
                fail("unknown_group", group=name, groups=", ".join(shape.groups))
        self._fixed, fluxes = {}, {}
        self._value_groups = []
        for name, members in shape.groups.items():
            condition = boundary.get(name)
            if condition is None:
                values = [shape.file_values[name][member] for member in members]
                if any(value is None for value in values):
                    fail("no_condition", group=name)
            elif isinstance(condition, Flux):
                fluxes[name] = field(name, condition.value, ("x", "y"))
                continue
            else:
                places = torch.tensor(shape.points[members].T, dtype=DTYPE)
                values = require_finite(name, field(name, condition, ("x", "y"))(*places)).tolist()
            self._value_groups.append(dict(zip(members, values)))
        for group in self._value_groups:
            for member, value in group.items():
                self._fixed.setdefault(member, value)
        if not self._fixed:
            fail("only_flux")

        # An edge belongs to a flux group when both ends do, or when it joins that
        # group to a neighbor that has fixed values.
        self._fluxes = []
        members = {name: set(shape.groups[name]) for name in fluxes}
        taken = set()
        for strict in (True, False):
            for name, function in fluxes.items():
                chosen = []
                for place, (i, j) in enumerate(shape.edges.tolist()):
                    inside = (i in members[name]) + (j in members[name])
                    both_fixed = any(i in group and j in group for group in self._value_groups)
                    if place in taken or both_fixed or inside < (2 if strict else 1):
                        continue
                    chosen.append((i, j))
                    taken.add(place)
                if chosen:
                    chosen = np.array(chosen)
                    middle = torch.tensor(shape.nodes[chosen].mean(1).T, dtype=DTYPE)
                    self._fluxes.append((chosen, require_finite(name, function(*middle)).numpy()))

    def _to_unit(self, x, y):
        return (x - self._origin[0]) / self.geometry.size, (y - self._origin[1]) / self.geometry.size

    def _answer(self, network, x, y):
        return self._middle + self._scale * network(*self._to_unit(x, y))

    def _make_residual(self, a, b):
        shape = self.geometry
        size = shape.size

        # Points inside: pick a triangle by its area, then a place in it.
        corners = shape.nodes[shape.triangles]
        total = np.cumsum(triangle_areas(shape.nodes, shape.triangles))
        target = a.numpy() * total[-1]
        chosen = np.minimum(np.searchsorted(total, target), len(total) - 1)
        before = np.where(chosen > 0, total[chosen - 1], 0.0)
        along = np.sqrt(np.clip((target - before) / (total[chosen] - before), 0, 1))[:, None]
        across = b.numpy()[:, None]
        p, q, r = corners[chosen].transpose(1, 0, 2)
        x, y = torch.tensor(((1 - along) * p + along * (1 - across) * q + along * across * r).T)
        inside = self._to_unit(x, y)
        load = self._source(x, y) * size**2 / self._scale

        # Fixed values: on the points and between neighbors of the same group.
        places, wanted = [], []
        for group in self._value_groups:
            pairs = [(i, j) for i, j in shape.edges.tolist() if i in group and j in group]
            for i, j in pairs:
                for part in (0.25, 0.75):
                    places.append((1 - part) * shape.nodes[i] + part * shape.nodes[j])
                    wanted.append((1 - part) * group[i] + part * group[j])
            for i in group.keys() - {i for pair in pairs for i in pair}:
                places.append(shape.nodes[i])
                wanted.append(group[i])
        fixed = self._to_unit(*torch.tensor(np.array(places).T))
        wanted = (torch.tensor(wanted, dtype=DTYPE) - self._middle) / self._scale

        through = None
        if self._fluxes:
            edges = np.concatenate([edges for edges, _ in self._fluxes])
            normal = torch.tensor(outward_normals(shape, edges).T)
            middle = self._to_unit(*torch.tensor(shape.nodes[edges].mean(1).T))
            flux = torch.tensor(np.concatenate([q for _, q in self._fluxes])) * size / self._scale
            through = middle, normal, flux

        def residual(network):
            _, _, _, u_xx, u_yy = network.with_derivatives(*inside)
            parts = [u_xx + u_yy + load, OUTLINE_WEIGHT * (network(*fixed) - wanted)]
            if through:
                middle, normal, flux = through
                _, u_x, u_y, _, _ = network.with_derivatives(*middle)
                parts.append(OUTLINE_WEIGHT * (u_x * normal[0] + u_y * normal[1] - flux))
            # Each part counts by its mean square, however many points it has.
            return torch.cat([part * (sum(map(len, parts)) / len(part)) ** 0.5 for part in parts])

        return residual

    def _reference(self):
        """Linear finite elements on the triangles between the points, refined twice.

        The change made by the last refinement tells how far to trust this check.
        """
        nodes, triangles = self.geometry.nodes, self.geometry.triangles
        fixed = dict(self._fixed)
        fluxes = [(edges, q) for edges, q in self._fluxes]
        answers = []
        for level in range(3):
            if level:
                nodes, triangles, fixed, fluxes = self._refine(nodes, triangles, fixed, fluxes)
            answers.append(self._finite_elements(nodes, triangles, fixed, fluxes))
            if level and len(nodes) > 60000:
                break
        count = len(answers[-2])
        fine = answers[-1][:count]
        spread = np.std(fine) or np.abs(fine).max() or 1.0
        self._reference_doubt = float(np.sqrt(np.mean((answers[-2] - fine) ** 2)) / spread)
        return nodes[:, 0], nodes[:, 1], answers[-1]

    def _refine(self, nodes, triangles, fixed, fluxes):
        """Cut every triangle into four."""
        sides = np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        unique, place = np.unique(sides, axis=0, return_inverse=True)
        middle = place.reshape(-1, 3) + len(nodes)
        numbers = {tuple(pair): i + len(nodes) for i, pair in enumerate(unique.tolist())}
        a, b, c = triangles.T
        ab, bc, ca = middle.T
        finer = np.concatenate([
            np.stack(part, axis=1) for part in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
        ])

        def split(edges):
            new = np.array([numbers[tuple(sorted(pair))] for pair in edges.tolist()])
            return np.concatenate([np.stack([edges[:, 0], new], 1), np.stack([new, edges[:, 1]], 1)])

        flux_edges = {tuple(sorted(pair)) for edges, _ in fluxes for pair in edges.tolist()}
        fixed = dict(fixed)
        for i, j in outline_edges(triangles).tolist():
            if i in fixed and j in fixed and (i, j) not in flux_edges:
                fixed[numbers[(i, j)]] = (fixed[i] + fixed[j]) / 2
        fluxes = [(split(edges), np.concatenate([q, q])) for edges, q in fluxes]
        return np.vstack([nodes, nodes[unique].mean(1)]), finer, fixed, fluxes

    def _finite_elements(self, nodes, triangles, fixed, fluxes):
        corners = nodes[triangles]
        area = triangle_areas(nodes, triangles)
        opposite = np.roll(corners, -2, axis=1) - np.roll(corners, -1, axis=1)
        local = np.einsum("tik,tjk->tij", opposite, opposite) / (4 * area[:, None, None])
        rows = np.repeat(triangles, 3, axis=1).ravel()
        columns = np.tile(triangles, 3).ravel()
        matrix = coo_matrix((local.ravel(), (rows, columns)), shape=(len(nodes),) * 2).tocsr()

        centers = torch.tensor(corners.mean(1).T)
        load = np.zeros(len(nodes))
        np.add.at(load, triangles, (self._source(*centers).numpy() * area / 3)[:, None])
        for edges, q in fluxes:
            length = np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1)
            np.add.at(load, edges, (q * length / 2)[:, None])

        u = np.zeros(len(nodes))
        known = np.fromiter(fixed, int)
        u[known] = np.fromiter(fixed.values(), float)
        free = np.setdiff1d(np.arange(len(nodes)), known)
        if len(free):
            u[free] = spsolve(matrix[free][:, free].tocsc(), (load - matrix @ u)[free])
        return u


def triangle_areas(nodes, triangles):
    a, b, c = nodes[triangles].transpose(1, 0, 2)
    return np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2


def shape_area(nodes, triangles):
    return float(triangle_areas(nodes, triangles).sum())


def outline_length(nodes, edges):
    return float(np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1).sum())


def outward_normals(shape, edges):
    """Unit normals of outline edges, pointing away from the triangle behind each edge."""
    behind = {}
    for a, b, c in shape.triangles.tolist():
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            behind[(min(i, j), max(i, j))] = k
    start, end = shape.nodes[edges[:, 0]], shape.nodes[edges[:, 1]]
    third = shape.nodes[[behind[(min(i, j), max(i, j))] for i, j in edges.tolist()]]
    along = end - start
    normal = np.stack([along[:, 1], -along[:, 0]], axis=1) / np.linalg.norm(along, axis=1)[:, None]
    return normal * np.where(((third - start) * normal).sum(1) > 0, -1.0, 1.0)[:, None]

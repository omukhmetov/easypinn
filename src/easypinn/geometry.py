"""Geometry: a flat or solid shape read from a CSV file with a cloud of points.

The file needs columns x, y and group; a column z makes the shape solid (3D).
Points on the outline carry the name of their group ("hole", "left", ...);
points inside have an empty group. Order does not matter. Optional columns:
value (the boundary value of a point) and nx, ny, nz (direction outward).
"""

import copy
import csv

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree

from .mesh import measures, outline, outward_normals, without_flat_cells
from .messages import fail, text
from .tables import Table

_COLUMNS = {
    "x": "x", "y": "y", "z": "z", "group": "group", "value": "value", "nx": "nx", "ny": "ny", "nz": "nz",
    "х": "x", "у": "y", "группа": "group", "значение": "value",  # Cyrillic
}
_INSIDE = {"", "inside", "interior", "внутри"}


class Geometry:
    """A shape from a CSV file. Call plot() to check that it was understood correctly."""

    def __init__(self, file):
        table = Table(file, _COLUMNS, ("x", "y", "group"))
        self.name = table.name
        self.axes = ("x", "y", "z") if "z" in table.columns else ("x", "y")
        self.dimensions = len(self.axes)
        directions = [f"n{axis}" for axis in self.axes]
        has_normals = set(directions) <= set(table.columns)

        points, labels, values, normals = [], [], [], []
        for line, record in table.rows:
            points.append([table.number(line, record, axis) for axis in self.axes])
            label = record.get("group", "")
            labels.append("" if label.lower() in _INSIDE else label)
            values.append(table.number(line, record, "value") if record.get("value") else None)
            if has_normals:
                given = labels[-1] and any(record.get(name) for name in directions)
                normals.append([table.number(line, record, name) if given else 0.0 for name in directions])
        least = 8 if self.dimensions == 2 else 20
        if len(points) < least:
            fail("few_outline", name=self.name, count=len(points), least=least)
        self._merge(np.array(points), labels, values, np.array(normals) if has_normals else None)
        if len(self._outline) < least:
            fail("few_outline", name=self.name, count=len(self._outline), least=least)

        spots = self.points[self._outline]
        self.spacing = float(np.median(cKDTree(spots).query(spots, k=2)[0][:, 1]))
        if self.dimensions == 2 and self._normals is None:
            inside = _Loops(self.name, spots)
        else:
            groups = [np.searchsorted(self._outline, members) for members in self.groups.values()]
            inside = _Surface(self.name, self.points, self._outline, self._normals, groups)
        self._make_mesh(inside)

    def __repr__(self):
        counts = ", ".join(f"{name} ({len(self.groups[name])})" for name in self.groups)
        inside = len(self.points) - len(self._outline)
        return text("geometry", name=self.name, dimensions=self.dimensions, inside=inside, groups=counts)

    def plot(self, save=None):
        """Draw the points, colored by group. save="file.png" writes it to a file."""
        from .drawing import draw_groups

        return draw_groups(self, {name: name for name in self.groups}, save)

    def save_conditions(self, file):
        """Write a conditions file with one line per group, ready to be filled in."""
        with open(file, "w", newline="", encoding="utf-8-sig") as out:
            writer = csv.writer(out)
            writer.writerow(["group", "type", "value"])
            writer.writerows([name, "temperature", ""] for name in self.groups)

    def contains(self, *place):
        """Whether each point is inside the shape or on its outline."""
        places = np.stack(np.broadcast_arrays(*(np.asarray(p, float) for p in place)), axis=-1)
        flat = places.reshape(-1, self.dimensions)
        found = self._delaunay.find_simplex(flat, tol=1e-9)
        inside = (found >= 0) & self._kept[found]
        if len(flat) <= 50:
            # On an inner outline the search may pick the empty side: look at every cell.
            corners = self.nodes[self.cells[measures(self.nodes, self.cells) > 1e-7 * self.spacing**self.dimensions]]
            system = np.concatenate([np.ones((*corners.shape[:2], 1)), corners], axis=2)
            shares = np.linalg.inv(system)
            for i in np.flatnonzero(~inside):
                inside[i] = (np.einsum("k,tkj->tj", [1.0, *flat[i]], shares) > -1e-7).all(1).any()
        return inside.reshape(places.shape[:-1])

    def _merge(self, points, labels, values, normals):
        """Join points given twice: a corner may belong to two groups."""
        extent = np.ptp(points, axis=0)
        self.size = float(extent.max())
        if not self.size > 0 or extent.min() < 1e-9 * self.size:
            fail("flat_cloud", name=self.name)
        unique, places = np.unique(
            np.round((points - points.min(0)) / (self.size * 1e-7)), axis=0, return_inverse=True
        )
        places = places.ravel()
        self.points = np.zeros((len(unique), self.dimensions))
        self.points[places] = points
        self._normals = None
        if normals is not None:
            length = np.linalg.norm(normals, axis=1)[:, None]
            self._normals = np.zeros_like(self.points)
            np.add.at(self._normals, places, np.divide(normals, length, where=length > 0, out=np.zeros_like(normals)))
        self.groups, self.file_values = {}, {}
        for place, label, value in zip(places.tolist(), labels, values):
            if not label:
                continue
            members = self.groups.setdefault(label, [])
            if place not in self.file_values.setdefault(label, {}):
                members.append(place)
            self.file_values[label][place] = value
        if not self.groups:
            fail("no_groups", name=self.name)
        self._outline = sorted({place for members in self.groups.values() for place in members})

    def _make_mesh(self, inside):
        # Whether places are inside, by the outline alone, and whether they almost touch it.
        self.encloses, self.hugs, self.fills = inside.contains, inside.hugs, inside.cells
        nodes = self.points
        on_outline = np.zeros(len(nodes), bool)
        on_outline[self._outline] = True
        outside = np.flatnonzero(~on_outline)
        outside = outside[inside.clearly_outside(nodes[outside])]
        if len(outside):
            self._no_group(nodes[outside])

        enough = len(self._outline) // 2 if self.dimensions == 2 else len(self._outline) // 4
        if (~on_outline).sum() < enough:
            # Only an outline, or nearly so: fill the inside with a grid of our own.
            low, high = nodes.min(0), nodes.max(0)
            step = max(self.spacing, (np.prod(high - low) / 4000) ** (1 / self.dimensions))
            grid = np.stack(np.meshgrid(*(np.arange(a + step / 2, b, step) for a, b in zip(low, high))), -1)
            grid = grid.reshape(-1, self.dimensions)
            grid = grid[cKDTree(nodes).query(grid)[0] > 0.6 * step]
            nodes = np.vstack([nodes, grid[inside.contains(grid)]])
        # A point almost touching the outline from inside would push cells through it.
        tree = cKDTree(nodes[self._outline])
        gap = tree.query(nodes[self._outline], k=3)[0][:, 1:].mean(1)
        distance, near = tree.query(nodes)
        clear = (distance > 0.45 * gap[near]) & ~inside.hugs(nodes)
        chosen = np.flatnonzero(clear | np.isin(np.arange(len(nodes)), self._outline))
        self._delaunay = Delaunay(nodes[chosen])
        cells = chosen[self._delaunay.simplices]
        on_outline = np.append(on_outline, np.zeros(len(nodes) - len(on_outline), bool))
        solid = measures(nodes, cells) > 1e-7 * self.spacing**self.dimensions
        # Completely flat cells have no inside. One between other kept cells holds
        # them together; one lying on the surface only blurs the outline.
        self._kept = kept = ~solid | inside.cells(nodes, cells, on_outline)
        while True:
            beside = self._delaunay.neighbors
            open_side = ((beside < 0) | ~kept[beside]).any(1)
            drop = kept & ~solid & open_side
            if not drop.any():
                break
            kept[drop] = False
        if not self._kept.any():
            fail("flat_cloud", name=self.name)
        self.nodes, self.cells = nodes, cells[self._kept]
        self.faces, self._behind = outline(self.cells)
        self.normals = outward_normals(nodes, self.faces, self._behind)

        used = np.unique(self.faces)
        bare = used[~on_outline[used]]
        lost = np.setdiff1d(self._outline, used)
        if self.dimensions == 2 and len(bare):
            self._no_group(nodes[bare])
        if self.dimensions == 3:
            # A few odd cells at the surface do no harm; many mean a misread shape.
            if len(bare) > 0.03 * len(self._outline):
                self._no_group(nodes[bare])
            if len(lost) > 0.03 * len(self._outline):
                fail("unclear_surface", name=self.name, place=self.place(nodes[lost[0]]))

    def without_slits(self):
        """The same solid made of cells that all have a volume, for a fluid that must not get between them."""
        nodes, cells, parents = without_flat_cells(self.nodes, self.cells)
        whole = copy.copy(self)
        whole.nodes, whole.cells = nodes, cells
        whole.faces, whole._behind = outline(cells)
        whole.normals = outward_normals(nodes, whole.faces, whole._behind)
        surface = set(whole.faces.ravel().tolist())
        whole.groups = {}
        for name, members in self.groups.items():
            own = set(members)
            for number, corners in enumerate(parents, len(self.nodes)):
                if number in surface and own.issuperset(corners):
                    own.add(number)
            whole.groups[name] = [*members, *sorted(own - set(members))]
        whole.points = nodes
        whole.file_values = {
            name: {member: self.file_values[name].get(member) for member in members} for name, members in whole.groups.items()
        }
        return whole

    def _no_group(self, places):
        fail("no_group_point", name=self.name, count=len(places), place=self.place(places[0]))

    def place(self, point):
        return ", ".join(f"{axis}={value:.4g}" for axis, value in zip(self.axes, point))


class _Loops:
    """The inside of a flat shape: outline points are connected into closed loops.

    Each point is joined to its nearest neighbor and to the nearest one that
    lies in a clearly different direction.
    """

    def __init__(self, name, spots):
        distance, near = cKDTree(spots).query(spots, k=min(len(spots), 24))
        edges = set()
        for i in range(len(spots)):
            first = near[i, 1]
            direction = (spots[first] - spots[i]) / distance[i, 1]
            edges.add((min(i, first), max(i, first)))
            for j, length in zip(near[i, 2:], distance[i, 2:]):
                if (spots[j] - spots[i]) @ direction / length < 0.6:
                    edges.add((min(i, j), max(i, j)))
                    break
        count = np.bincount(np.array(list(edges)).ravel(), minlength=len(spots))
        if (count != 2).any():
            x, y = spots[int(np.argmax(count != 2))]
            fail("open_outline", name=name, place=f"x={x:.4g}, y={y:.4g}")
        self._loops = np.array([(spots[i], spots[j]) for i, j in edges])
        self._middle = self._loops.mean(1)
        self._half = np.linalg.norm(self._loops[:, 1] - self._loops[:, 0], axis=1) / 2

    def contains(self, places):
        """Even-odd rule: a ray from an inside point crosses the outline an odd number of times."""
        (x1, y1), (x2, y2) = self._loops[:, 0].T, self._loops[:, 1].T
        x, y = places[:, :1], places[:, 1:]
        crosses = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            right = x < (x2 - x1) * (y - y1) / (y2 - y1) + x1
        return (crosses & right).sum(1) % 2 == 1

    def clearly_outside(self, places):
        """Whether each place is outside, or right on the outline: then its group was forgotten.

        A place that almost touches an edge may be on the wrong side by rounding alone.
        """
        start, along = self._loops[:, 0], self._loops[:, 1] - self._loops[:, 0]
        away = np.empty(len(places))
        for part in np.array_split(np.arange(len(places)), len(places) // 1000 + 1):
            to = places[part, None] - start
            share = np.clip((to * along).sum(2) / (along**2).sum(1), 0, 1)
            away[part] = (np.linalg.norm(to - share[..., None] * along, axis=2) / (2 * self._half)).min(1, initial=np.inf)
        return (away < 1e-6) | ~self.contains(places) & (away > 0.1)

    def hugs(self, places):
        """Whether a place would push the cells through an edge of the outline."""
        near = np.zeros(len(places), bool)
        for part in np.array_split(np.arange(len(places)), len(places) // 1000 + 1):
            away = np.linalg.norm(places[part, None] - self._middle, axis=2)
            near[part] = (away < 1.05 * self._half).any(1)
        return near

    def cells(self, nodes, cells, on_outline):
        return self.contains(nodes[cells].mean(1))


class _Surface:
    """The inside of a solid shape, found from the outward direction at each surface point.

    The direction comes from the file (nx, ny, nz) or is estimated: a plane is
    fitted to the neighbors, and the points inside tell which side is inner.
    """

    def __init__(self, name, points, outline_points, normals, groups=()):
        self._spots = spots = points[outline_points]
        self._d = d = points.shape[1]
        self._planes = None  # directions of the flat faces that each point lies on
        self._tree = cKDTree(spots)
        # Ignore copies of neighbors lying across a thin wall: use few of them.
        k = min(9 if d == 3 else 4, len(spots) - 1)
        distance, near = self._tree.query(spots, k=k + 1)
        self._gap = distance[:, 1 : d + 1].mean(1)
        # Share of the surface that belongs to each point.
        reach = distance[:, -1]
        self._share = np.pi * reach**2 / (k + 0.5) if d == 3 else 2 * reach / (k + 0.5)

        inner = np.delete(points, outline_points, axis=0)
        if normals is not None:
            self._normals = normals[outline_points]
            empty = np.linalg.norm(self._normals, axis=1) < 1e-9
            if empty.any():
                place = ", ".join(f"{a}={v:.4g}" for a, v in zip("xyz", spots[np.argmax(empty)]))
                fail("no_normal", name=name, place=place)
        else:
            if len(inner) < max(len(spots) // 20, 5):
                fail("need_inside", name=name)
            away, close = cKDTree(inner).query(spots, k=min(6, len(inner)))
            weight = 1 / away**2
            toward = ((inner[close] - spots[:, None]) * weight[..., None]).sum(1)
            toward /= np.linalg.norm(toward, axis=1)[:, None]
            few = near[:, : 7 if d == 3 else 3]
            offsets = spots[few] - spots[few].mean(1, keepdims=True)
            size, axes = np.linalg.eigh(np.einsum("ipk,ipl->ikl", offsets, offsets))
            flat = axes[:, :, 0]
            flat = flat * np.where((flat * toward).sum(1) > 0, -1.0, 1.0)[:, None]
            # On a sharp edge the neighbors do not form a plane: take the middle
            # direction between the flat parts that meet there.
            sharp = size[:, 0] > 0.02 * size[:, 1]
            around = (flat[near] * ~sharp[near][..., None]).sum(1)
            lost = np.linalg.norm(around, axis=1) < 0.3
            around[lost] = -toward[lost]
            self._normals = np.where(sharp[:, None], around, flat)
            if d == 3:
                own = self._by_group(groups, toward)
                clear = np.linalg.norm(own, axis=1) > 0.3
                self._normals[clear] = own[clear]
                own = self._by_planes(toward)
                known = self._normals / np.linalg.norm(self._normals, axis=1)[:, None]
                fits = (np.abs(np.einsum("ipk,ik->ip", self._planes, known)) > 0.9).any(1)
                clear = (np.linalg.norm(own, axis=1) > 0.3) & ~fits
                self._normals[clear] = own[clear]
        self._normals = self._normals / np.linalg.norm(self._normals, axis=1)[:, None]

    def _by_group(self, groups, toward):
        """Outward direction at each point judged by neighbors of its own group only.

        Groups usually meet at sharp edges, so this keeps the sides of an edge
        apart. Rows stay zero where a group is too small or not smooth.
        """
        total = np.zeros_like(self._spots)
        for members in groups:
            if len(members) < 8:
                continue
            spots = self._spots[members]
            near = cKDTree(spots).query(spots, k=7)[1]
            offsets = spots[near] - spots[near].mean(1, keepdims=True)
            size, axes = np.linalg.eigh(np.einsum("ipk,ipl->ikl", offsets, offsets))
            smooth = (size[:, 0] <= 0.12 * size[:, 1]) & (size[:, 1] > 0.05 * size[:, 2])
            flat = axes[:, :, 0]
            flat = flat * np.where((flat * toward[members]).sum(1) > 0, -1.0, 1.0)[:, None]
            total[members] += flat * smooth[:, None]
        return total

    def _by_planes(self, toward):
        """Outward direction at points that lie on flat faces, even small ones; zero elsewhere.

        A face is a plane through the point, two of its closest neighbors and one more.
        Where several meet, their directions are added. Points with a close neighbor on
        none of these planes lie on a curved surface and are left out.
        """
        total = np.zeros_like(self._spots)
        self._planes = np.zeros((len(total), 3, 3))
        distance, near = self._tree.query(self._spots, k=min(15, len(self._spots)))
        for point in range(len(total)):
            gap = distance[point, 1:4].mean()
            around = distance[point, 1:] < 1.7 * gap
            offsets = (self._spots[near[point, 1:][around]] - self._spots[point]) / gap
            close = np.flatnonzero(distance[point, 1:][around] < 1.35 * gap)
            first, second = (close[k] for k in np.triu_indices(len(close), 1))
            ways = np.cross(offsets[first], offsets[second])
            size = np.linalg.norm(ways, axis=1)
            ways = ways[size > 0.3] / size[size > 0.3][:, None]
            flat = np.abs(ways @ offsets.T) < 0.05
            chosen, covered = [], np.zeros(len(offsets), bool)
            for index in np.argsort(-flat.sum(1), kind="stable"):
                if flat[index].sum() < 3 or len(chosen) == 3:
                    break
                way = ways[index] * (1 if ways[index] @ toward[point] < 0 else -1)
                if all(abs(way @ other) < 0.95 for other in chosen):
                    chosen.append(way)
                    covered |= flat[index]
            if len(chosen) == 1:
                # A plane across a tube also holds a ring of points, but others lie straight behind it.
                more = self._spots[near[point, 1:][distance[point, 1:] < 2.5 * gap]] - self._spots[point]
                if (np.abs(more @ chosen[0]) > 0.9 * np.linalg.norm(more, axis=1)).any():
                    continue
            if chosen and covered[close].all():
                total[point] = np.sum(chosen, axis=0)
                self._planes[point, : len(chosen)] = chosen
        return total

    def hugs(self, places):
        """Whether each place, meant to be inside, almost lies on the surface."""
        distance, near = self._tree.query(places)
        return (distance < 1.5 * self._gap[near]) & (self._height(places) > -0.15 * self._gap[near])

    def _winding(self, places):
        """How many times the surface wraps around a place: 1 inside, 0 outside."""
        full = 4 * np.pi if self._d == 3 else 2 * np.pi
        out = []
        for part in np.array_split(places, len(places) // 500 + 1):
            to = self._spots[None] - part[:, None]
            length = np.linalg.norm(to, axis=2) + 1e-300
            out.append((((to * self._normals).sum(2) / length**self._d) * self._share).sum(1) / full)
        return np.concatenate(out)

    def _height(self, places):
        """Signed distance to the nearby surface, positive outside."""
        distance, near = self._tree.query(places, k=2 * self._d)
        weight = 1 / (distance**2 + (0.1 * self._gap[near]) ** 2)
        lift = ((places[:, None] - self._spots[near]) * self._normals[near]).sum(2)
        return (lift * weight).sum(1) / weight.sum(1)

    def contains(self, places):
        if not len(places):
            return np.zeros(0, bool)
        distance, near = self._tree.query(places)
        # The sum over points is exact only at a distance from them.
        return np.where(distance > self._gap[near], self._winding(places) > 0.5, self._height(places) < 0)

    def clearly_outside(self, places):
        """Close to the surface the user's word is better than our estimate."""
        distance, near = self._tree.query(places)
        return (distance > 1.5 * self._gap[near]) & (self._winding(places) < 0.5)

    def cells(self, nodes, cells, on_outline):
        centers = nodes[cells].mean(1)
        distance, near = self._tree.query(centers)
        has_inner = ~on_outline[cells].all(1)
        # A cell with a corner inside gets the benefit of the doubt. In a solid, leaving
        # one out next to a curved surface makes a hollow that a flow would escape into.
        limit = np.where(has_inner, (0.4 if self._d == 3 else 0.1) * self._gap[near], 0.0)
        inside = np.where(
            distance > self._gap[near], self._winding(centers) > 0.5, self._height(centers) < limit
        )
        return inside if self._planes is None else self._spread(nodes, cells, has_inner, inside)

    def _spread(self, nodes, cells, has_inner, inside):
        """Judge the cells between points of flat faces by going from cell to cell.

        What cannot be reached from the cells inside without passing a flat face of the outline is outside.
        """
        away, spot = self._tree.query(nodes)
        planes = np.where((away < 1e-9 + 1e-6 * self._gap[spot])[:, None, None], self._planes[spot], 0)
        clear = ~has_inner & (np.abs(planes[cells]).max(axis=(2, 3)) > 0).all(1)
        if not clear.any():
            return inside
        sides = np.concatenate([np.delete(cells, k, axis=1) for k in range(4)])
        owner = np.tile(np.arange(len(cells)), 4)
        order = np.lexsort(np.sort(sides, axis=1).T)
        sides, owner = np.sort(sides, axis=1)[order], owner[order]
        pair = np.flatnonzero((sides[1:] == sides[:-1]).all(1))
        one, two, corners = owner[pair], owner[pair + 1], nodes[sides[pair]]
        way = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        way /= np.maximum(np.linalg.norm(way, axis=1), 1e-300)[:, None]
        wall = (np.abs(np.einsum("fcpk,fk->fcp", planes[sides[pair]], way)).max(2) > 0.98).all(1)
        one, two = one[~wall], two[~wall]
        between = clear[one] & clear[two]
        piece = connected_components(
            coo_matrix((np.ones(between.sum()), (one[between], two[between])), (len(cells),) * 2), directed=False
        )[1]
        inner = inside & ~clear
        entered = np.zeros(len(cells), bool)
        entered[piece[one[inner[two] & clear[one]]]] = entered[piece[two[inner[one] & clear[two]]]] = True
        # A cell that pokes through the outline may lead outside. A piece that mostly seemed
        # to be outside before is left as it was.
        size = measures(nodes, cells) * clear
        seemed = np.bincount(piece, size * inside, len(cells)) >= np.bincount(piece, size, len(cells)) / 2
        return np.where(clear, entered[piece] & (seemed[piece] | inside), inside)

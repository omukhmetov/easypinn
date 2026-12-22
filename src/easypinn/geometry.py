"""Geometry: a flat shape read from a CSV file with a cloud of points.

The file needs columns x, y and group. Points on the outline carry the name of
their group ("hole", "left", ...); points inside have an empty group. Order does
not matter. An optional column value holds the boundary value of each point.
"""

import csv
import io
import math
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from .messages import fail, text

_COLUMNS = {
    "x": "x", "y": "y", "group": "group", "value": "value",
    "х": "x", "у": "y", "группа": "group", "значение": "value",  # Cyrillic
}
_INSIDE = {"", "inside", "interior", "внутри"}


class Geometry:
    """A shape from a CSV file. Call plot() to check that it was understood correctly."""

    def __init__(self, file):
        self.name = Path(file).name
        points, labels, values = _read(file)
        self._merge(points, labels, values)
        self._find_outline()
        self._make_mesh()

    def __repr__(self):
        inside = len(self.points) - len(self._outline)
        counts = ", ".join(f"{name} ({len(self.groups[name])})" for name in self.groups)
        return text("geometry", name=self.name, inside=inside, groups=counts)

    def plot(self, save=None):
        """Draw the points, colored by group. save="file.png" writes it to a file."""
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
        axes.triplot(*self.nodes.T, self.triangles, color="#d9d9d9", linewidth=0.5, zorder=0)
        colors = plt.get_cmap("tab10")
        for number, (name, members) in enumerate(self.groups.items()):
            axes.scatter(*self.points[members].T, s=14, color=colors(number % 10), label=name)
        axes.set_aspect("equal")
        axes.set_xlabel(text("position"))
        axes.set_ylabel(text("position_y"))
        axes.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        if save is not None:
            figure.savefig(save, dpi=150, bbox_inches="tight")
        elif plt.isinteractive() or plt.get_backend().lower() != "agg":
            plt.show()
        return figure

    def contains(self, x, y):
        """Whether each point is inside the shape or on its outline."""
        places = np.stack(np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)), axis=-1)
        flat = places.reshape(-1, 2)
        corners = self.nodes[self.triangles]
        a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
        area = _cross(b - a, c - a)
        out = np.empty(len(flat), bool)
        for i, p in enumerate(flat):
            parts = np.stack([_cross(b - a, p - a), _cross(c - b, p - b), _cross(a - c, p - c)]) / area
            out[i] = (parts >= -1e-9).all(0).any()
        return out.reshape(places.shape[:-1])

    def _merge(self, points, labels, values):
        """Join points given twice: a corner may belong to two groups."""
        size = float(np.ptp(points, axis=0).max())
        if not size > 0 or np.ptp(points, axis=0).min() < 1e-9 * size:
            fail("flat_cloud", name=self.name)
        self.size = size
        unique, places = np.unique(
            np.round((points - points.min(0)) / (size * 1e-7)), axis=0, return_inverse=True
        )
        places = places.ravel()
        self.points = np.zeros((len(unique), 2))
        self.points[places] = points
        self.groups, self.file_values = {}, {}
        for place, label, value in zip(places.tolist(), labels, values):
            if label.lower() in _INSIDE:
                continue
            members = self.groups.setdefault(label, [])
            if place not in self.file_values.setdefault(label, {}):
                members.append(place)
            self.file_values[label][place] = value
        if not self.groups:
            fail("no_groups", name=self.name)
        self._outline = sorted({place for members in self.groups.values() for place in members})

    def _find_outline(self):
        """Connect outline points into closed loops, using only their positions.

        Each point is joined to its nearest neighbor and to the nearest one that
        lies in a clearly different direction.
        """
        spots = self.points[self._outline]
        if len(spots) < 8:
            fail("few_outline", name=self.name, count=len(spots))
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
            fail("open_outline", name=self.name, x=f"{x:.4g}", y=f"{y:.4g}")
        self._loops = np.array([(spots[i], spots[j]) for i, j in edges])
        self.spacing = float(np.median(np.linalg.norm(self._loops[:, 0] - self._loops[:, 1], axis=1)))

    def _in_loops(self, places):
        """Even-odd rule: a ray from an inside point crosses the outline an odd number of times."""
        (x1, y1), (x2, y2) = self._loops[:, 0].T, self._loops[:, 1].T
        x, y = places[:, :1], places[:, 1:]
        crosses = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            right = x < (x2 - x1) * (y - y1) / (y2 - y1) + x1
        return (crosses & right).sum(1) % 2 == 1

    def _make_mesh(self):
        nodes = self.points
        if len(nodes) - len(self._outline) < len(self._outline) // 2:
            # Only an outline, or nearly so: fill the inside with a grid of our own.
            low, high = nodes.min(0), nodes.max(0)
            step = max(self.spacing, math.sqrt(np.prod(high - low) / 3000))
            grid = np.stack(np.meshgrid(*(np.arange(a + step / 2, b, step) for a, b in zip(low, high))), -1)
            grid = grid.reshape(-1, 2)
            grid = grid[self._in_loops(grid)]
            if len(grid):
                grid = grid[cKDTree(nodes).query(grid)[0] > 0.6 * step]
            nodes = np.vstack([nodes, grid])
        triangles = Delaunay(nodes).simplices
        corners = nodes[triangles]
        area = np.abs(_cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
        keep = self._in_loops(corners.mean(1)) & (area > 1e-9 * self.size**2)
        self.nodes, self.triangles = nodes, triangles[keep]
        if not keep.any():
            fail("flat_cloud", name=self.name)

        on_outline = np.zeros(len(nodes), bool)
        on_outline[self._outline] = True
        self.edges = outline_edges(self.triangles)
        stray = np.unique(self.edges)[~on_outline[np.unique(self.edges)]]
        outside = np.flatnonzero(~self._in_loops(self.points) & ~on_outline[: len(self.points)])
        stray = np.concatenate([stray, outside])
        if len(stray):
            x, y = nodes[stray[0]]
            fail("no_group_point", name=self.name, count=len(stray), x=f"{x:.4g}", y=f"{y:.4g}")


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def outline_edges(triangles):
    """Edges that belong to one triangle only."""
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    return unique[count == 1]


def _read(file):
    path = Path(file)
    if not path.is_file():
        fail("no_file", name=path)
    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw.decode("cp1251", errors="replace")  # Excel on Russian Windows
    first_line = next((line for line in content.splitlines() if line.strip()), "")
    separator = max(";\t,", key=first_line.count)
    rows = csv.reader(io.StringIO(content), delimiter=separator)

    header, points, labels, values = None, [], [], []
    for row in rows:
        cells = [cell.strip() for cell in row]
        if not any(cells):
            continue
        if header is None:
            header = [_COLUMNS.get(cell.lower()) for cell in cells]
            if not {"x", "y", "group"} <= set(header):
                fail("no_columns", name=path.name, found=", ".join(cells))
            continue
        record = dict(zip(header, cells))

        def read_number(column):
            cell = record.get(column, "")
            try:
                # With ";" or tabs between columns, Excel may write 0,5 for 0.5.
                value = float(cell.replace(",", ".") if separator != "," else cell)
            except ValueError:
                value = math.nan
            if not math.isfinite(value):
                fail("bad_cell", name=path.name, line=rows.line_num, column=column, cell=cell)
            return value

        points.append((read_number("x"), read_number("y")))
        labels.append(record.get("group", ""))
        values.append(read_number("value") if record.get("value") else None)
    if len(points) < 8:
        fail("few_outline", name=path.name, count=len(points))
    return np.array(points), labels, values

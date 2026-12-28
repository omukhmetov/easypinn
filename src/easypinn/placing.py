"""Where inside a shape the network must satisfy the equation.

These training points are not those of points.csv, which give the shape itself.
"""

import numpy as np
from scipy.spatial import cKDTree

from .inputs import number
from .mesh import measures, refine
from .messages import fail

LAYOUTS = ("auto", "even", "grid", "walls")
SETTINGS = ("layout", "near", "zone", "zone_share")
_FINE = 20000  # cells to which the density of the points is cut, at least


class Placing:
    """A way to spread training points over a shape.

    layout: "auto" is what the problem finds best, "even" the same density
        everywhere at random, "grid" straight rows and columns (they shift as a
        whole during training), "walls" denser near the outline.
    near: for "walls", the group or list of groups to be denser at; all by default.
    zone: limits along each axis, such as ((0.8, 1.2), (0, 0.5)), of a box that
        gets more points; zone_share of them, from 0 to 1, by default 0.3.
    follow: for "auto", which share of the points goes where the file has many.
    """

    def __init__(self, shape, follow=0.0, layout="auto", near=None, zone=None, zone_share=None):
        self._shape = shape
        if layout not in LAYOUTS:
            fail("choose_from", name="layout", value=repr(layout), known=", ".join(LAYOUTS))
        self.layout = layout
        if near is not None and layout != "walls":
            fail("near_needs_walls")
        near = list(shape.groups) if near is None else [near] if isinstance(near, str) else list(near)
        for group in near:
            if group not in shape.groups:
                fail("unknown_group", group=group, groups=", ".join(shape.groups))
        if zone_share is not None and zone is None:
            fail("share_needs_zone")
        self._share = 0.3 if zone_share is None else number("zone_share", zone_share)
        if not 0 < self._share < 1:
            fail("zone_share", value=self._share)
        self._zone = None if zone is None else self._read_zone(zone)
        if layout != "grid":
            self._prepare(follow, near)

    def _read_zone(self, zone):
        axes = self._shape.axes
        try:
            box = np.array([[number("zone", end) for end in ends] for ends in zone])
        except TypeError:
            box = np.empty(0)
        if box.shape != (len(axes), 2) or not (box[:, 0] < box[:, 1]).all():
            fail("bad_zone", count=len(axes), axes=", ".join(axes))
        return box

    def _in_zone(self, places):
        return ((places >= self._zone[:, 0]) & (places <= self._zone[:, 1])).all(1)

    def _prepare(self, follow, near):
        """Cut the cells of the shape small and give each its chance to get a point."""
        shape = self._shape
        nodes, cells = shape.nodes, shape.cells
        sizes = measures(nodes, cells)
        chance = sizes / sizes.sum()
        if self.layout == "auto" and follow:
            real = sizes > 1e-12 * shape.size**shape.dimensions
            chance = (1 - follow) * chance + follow * real / real.sum()
        if self.layout == "walls" or self._zone is not None:
            density = chance / np.maximum(sizes, 1e-300)
            while len(cells) < _FINE:
                before = len(cells)
                nodes, cells, _ = refine(nodes, cells)
                density = np.tile(density, len(cells) // before)
            sizes = measures(nodes, cells)
            chance = density * sizes
            centers = nodes[cells].mean(1)
            if self.layout == "walls":
                own = np.isin(shape.faces, np.concatenate([shape.groups[group] for group in near])).all(1)
                spots = shape.nodes[shape.faces[own]]
                if not len(spots):
                    fail("no_wall", group=", ".join(near))
                mix = np.random.default_rng(0).dirichlet(np.ones(shape.dimensions), 24)
                away = cKDTree((mix @ spots).reshape(-1, shape.dimensions)).query(centers)[0]
                crowd = sizes / (away + 0.02 * shape.size)
                chance = 0.4 * chance / chance.sum() + 0.6 * crowd / crowd.sum()
            if self._zone is not None:
                inside = self._in_zone(centers)
                if not chance[inside].sum() > 0:
                    fail("zone_misses")
                if chance[~inside].sum() > 0:
                    chance = np.where(inside, self._share * chance / chance[inside].sum(),
                                      (1 - self._share) * chance / chance[~inside].sum())
        self._nodes, self._cells, self._total = nodes, cells, np.cumsum(chance)
        self._chance = chance / chance.sum()

    def cut(self):
        """Cut the cells into small ones without changing where the points go; return their middles and sizes."""
        if self.layout != "auto" or self._zone is not None:
            return None, None  # the user has decided where the points go
        density = self._chance / np.maximum(measures(self._nodes, self._cells), 1e-300)
        while len(self._cells) < _FINE:
            before = len(self._cells)
            self._nodes, self._cells, _ = refine(self._nodes, self._cells)
            density = np.tile(density, len(self._cells) // before)
        sizes = measures(self._nodes, self._cells)
        self._chance = density * sizes / (density @ sizes)
        self._total = np.cumsum(self._chance)
        return self._nodes[self._cells].mean(1), sizes

    def lean(self, need, share):
        """Send this share of the points where `need`, a number for each cell, is large.

        Only for layout "auto" without a zone: otherwise the user has decided.
        """
        if self.layout == "auto" and self._zone is None and need.sum() > 0:
            self._total = np.cumsum((1 - share) * self._chance + share * need / need.sum())

    def spread(self, *unit):
        """Turn points of the unit square or cube into points of the shape."""
        if self.layout == "grid":
            return self._grid(len(unit[0]), np.array([float(part[0]) for part in unit]))
        target = unit[0].numpy() * self._total[-1]
        chosen = np.minimum(np.searchsorted(self._total, target), len(self._total) - 1)
        before = np.where(chosen > 0, self._total[chosen - 1], 0.0)
        first = np.clip((target - before) / (self._total[chosen] - before), 0, 1)
        # Gaps between sorted random numbers are even shares of the corners.
        cuts = np.sort(np.stack([first, *(part.numpy() for part in unit[1:])], axis=1), axis=1)
        shares = np.diff(cuts, axis=1, prepend=0.0, append=1.0)
        return np.einsum("pk,pkj->pj", shares, self._nodes[self._cells[chosen]])

    def _grid(self, count, shift):
        """shift: where in its step the first row lies. It changes from draw to draw: a
        network that always meets the same few places learns to be right only there."""
        low, high = self._shape.nodes.min(0), self._shape.nodes.max(0)
        if self._zone is None:
            return self._rows(count, shift, low, high, lambda places: np.ones(len(places), bool))
        box = np.maximum(self._zone[:, 0], low), np.minimum(self._zone[:, 1], high)
        if not (box[0] < box[1]).all():
            fail("zone_misses")
        dense = self._rows(max(round(self._share * count), 1), shift, *box, self._in_zone)
        if not len(dense):
            fail("zone_misses")
        return np.concatenate([dense, self._rows(count - len(dense), shift, low, high, lambda places: ~self._in_zone(places))])

    def _rows(self, count, shift, low, high, wanted):
        """About `count` points in straight rows."""
        sides = high - low
        found = np.empty((0, len(low)))
        if count < 1:
            return found
        tried = count
        for _ in range(4):  # part of the box may lie outside the shape: make the rows denser
            step = (sides.prod() / tried) ** (1 / len(sides))
            numbers = np.maximum(np.round(sides / step).astype(int), 1)
            lines = [a + (np.arange(n) + start) * side / n for a, start, n, side in zip(low, shift, numbers, sides)]
            places = np.stack(np.meshgrid(*lines, indexing="ij"), -1).reshape(-1, len(low))
            places = places[wanted(places)]
            places = places[self._shape.contains(*places.T)]
            if abs(len(places) - count) < abs(len(found) - count):
                found = places
            if abs(len(places) - count) <= 0.03 * count:
                break
            tried = min(round(tried * count / max(len(places), 1)), 50 * count)
        return found

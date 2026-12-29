"""Pairs of CSV files to start from: a block or plate with a hole, channels, and measurements."""

import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

from .messages import fail, text

_CENTER, _RADIUS = np.array([0.8, 0.5]), 0.22
_WIDTH, _DEPTH, _HEIGHT = 2.0, 1.0, 0.5

_CONDITIONS = [
    ("hole", "temperature", 100), ("left", "temperature", 20), ("right", "temperature", 20),
    ("front", "insulated", ""), ("back", "insulated", ""),
]


# What sensors in the flow of make_flow_template would feel, off at random by about half a degree.
_IN_FLOW = [(1.0, 0.75), (1.3, 0.5), (1.6, 0.6), (2.2, 0.45), (2.8, 0.7), (3.5, 0.5)]
_FELT_OVER_TIME = [  # after 1, 2, 3 and 4 seconds
    [53.0, 52.8, 52.0, 51.7],
    [64.2, 65.7, 64.5, 65.5],
    [46.0, 50.2, 50.3, 50.4],
    [28.2, 46.3, 46.6, 47.4],
    [19.8, 36.2, 44.0, 44.8],
    [19.6, 26.4, 40.6, 44.4],
]
_FELT = [52.4, 65.7, 51.0, 46.8, 44.7, 45.3]


def make_template(folder=".", dimensions=3, quiet=False):
    """Write points.csv and conditions.csv: a block (3D) or a plate (2D) with a hole.

    They work as they are; replace the numbers with your own shape.
    """
    if dimensions not in (2, 3):
        fail("dimensions", value=repr(dimensions))
    points, conditions = _new_files(folder)
    step = 0.05 if dimensions == 2 else 1 / 12
    rows = _flat_outline(step)
    if dimensions == 3:
        levels = np.linspace(0, _HEIGHT, round(_HEIGHT / step) + 1)
        rows = [(x, y, z, name) for z in levels for x, y, name in rows]
        inner = _grid(step)
        for name, z in (("bottom", 0.0), ("top", _HEIGHT)):
            rows += [(x, y, z, name) for x, y in inner]
    rows += _inside(rows, dimensions, 0.4 * step, 500 if dimensions == 2 else 1200)

    axes = ["x", "y", "z"][:dimensions]
    _write(points, [*axes, "group"], [[f"{c:.5g}" for c in row[:-1]] + [row[-1]] for row in rows])
    lines = list(_CONDITIONS)
    if dimensions == 3:
        lines += [("bottom", "insulated", ""), ("top", "insulated", "")]
    _write(conditions, ["group", "type", "value"], lines)
    if not quiet:
        print(text("template", points=points, conditions=conditions))


def make_channel_template(folder=".", quiet=False):
    """Write points.csv and conditions.csv: a flat channel 4 x 1 with hot walls.

    Fluid enters at 20 on the left, from y=-0.5 to y=0.5, and leaves on the right.
    """
    points, conditions = _new_files(folder)
    step, length = 0.1, 4.0
    across, along = np.linspace(-0.5, 0.5, 11), np.linspace(0, length, 41)[1:-1]
    rows = [(x, y, name) for x, name in ((0.0, "inlet"), (length, "outlet")) for y in across]
    rows += [(x, y, "walls") for y in (-0.5, 0.5) for x in along]
    places = qmc.Sobol(2, scramble=True, seed=0).random(1024) * [length, 1] - [0, 0.5]
    clear = cKDTree(np.array([row[:-1] for row in rows])).query(places)[0] > 0.5 * step
    rows += [(*place, "") for place in places[clear]]
    _write(points, ["x", "y", "group"], [(f"{x:.5g}", f"{y:.5g}", name) for x, y, name in rows])
    _write(conditions, ["group", "type", "value"],
           [("inlet", "inlet", 20), ("walls", "temperature", 100), ("outlet", "outlet", "")])
    if not quiet:
        print(text("template", points=points, conditions=conditions))


def make_flow_template(folder=".", dimensions=2, quiet=False):
    """Write points.csv and conditions.csv for FlowShape: a hot pipe across a flat channel 4 x 1.

    Cold fluid enters on the left, flows around the pipe and leaves on the right.
    dimensions=3 makes a hot ball in a channel 2 x 1 x 1 instead.
    """
    if dimensions not in (2, 3):
        fail("dimensions", value=repr(dimensions))
    points, conditions = _new_files(folder)
    if dimensions == 3:
        _write(points, ["x", "y", "z", "group"], [[f"{c:.5g}" for c in row[:-1]] + [row[-1]] for row in _ball_in_channel()])
        _write(conditions, ["group", "type", "value"], [
            ("inlet", "speed", "16*y*(1-y)*z*(1-z)"), ("inlet", "temperature", 20),
            ("walls", "wall", ""), ("walls", "insulated", ""),
            ("ball", "wall", ""), ("ball", "temperature", 80),
            ("outlet", "outlet", ""),
        ])
        if not quiet:
            print(text("template", points=points, conditions=conditions))
        return
    length, center, radius, step = 4.0, np.array([1.0, 0.5]), 0.18, 1 / 14
    across, along = np.linspace(0, 1, 15), np.linspace(0, length, 57)[1:-1]
    rows = [(x, y, name) for x, name in ((0.0, "inlet"), (length, "outlet")) for y in across]
    rows += [(x, y, "walls") for y in (0.0, 1.0) for x in along]
    # Finer near the pipe, where the flow and the temperature change fastest.
    for ring, count in ((1.0, 32), (1.25, 32), (1.6, 32)):
        angles = 2 * np.pi * (np.arange(count) + (ring == 1.25) / 2) / count
        name = "pipe" if ring == 1 else ""
        rows += [(*(center + ring * radius * np.array([np.cos(a), np.sin(a)])), name) for a in angles]
    places = qmc.Sobol(2, scramble=True, seed=0).random(2048) * [length, 1]
    clear = cKDTree(np.array([row[:-1] for row in rows])).query(places)[0] > 0.6 * step
    clear &= np.hypot(*(places - center).T) > 1.6 * radius
    rows += [(*place, "") for place in places[clear][:900]]
    _write(points, ["x", "y", "group"], [(f"{x:.5g}", f"{y:.5g}", name) for x, y, name in rows])
    _write(conditions, ["group", "type", "value"], [
        ("inlet", "speed", "6*y*(1-y)"), ("inlet", "temperature", 20),
        ("walls", "wall", ""), ("walls", "insulated", ""),
        ("pipe", "wall", ""), ("pipe", "temperature", 80),
        ("outlet", "outlet", ""),
    ])
    if not quiet:
        print(text("template", points=points, conditions=conditions))


def make_convection_template(folder=".", quiet=False, dimensions=2):
    """Write points.csv and conditions.csv for FlowShape with expansion: a hot pipe in a cool closed box 2 x 2 cm.

    Nothing blows: the air itself rises above the pipe and sinks along the walls.
    dimensions=3 makes a hot ball in the middle of a cube instead; there up is along z.
    """
    if dimensions not in (2, 3):
        fail("dimensions", value=repr(dimensions))
    points, conditions = _new_files(folder)
    if dimensions == 3:
        rows = _ball_in_box(1.0, 9, np.array([0.5, 0.5, 0.5]), lambda grid: np.full(len(grid), "box"))
        _write(points, ["x", "y", "z", "group"], [[f"{0.02 * c:.5g}" for c in row[:-1]] + [row[-1]] for row in rows])
        _write(conditions, ["group", "type", "value"], [
            ("ball", "wall", ""), ("ball", "temperature", 50), ("box", "wall", ""), ("box", "temperature", 20)])
        if not quiet:
            print(text("template", points=points, conditions=conditions))
        return
    size, radius, parts = 0.02, 0.004, 20
    center, step = np.array([size / 2, size / 2]), size / parts
    along = np.linspace(0, size, parts + 1)
    rows = [(x, y, "box") for x in (0.0, size) for y in along] + [(x, y, "box") for y in (0.0, size) for x in along[1:-1]]
    for ring, count in ((1.0, 36), (1.2, 36), (1.5, 36)):
        angles = 2 * np.pi * (np.arange(count) + (ring == 1.2) / 2) / count
        rows += [(*(center + ring * radius * np.array([np.cos(a), np.sin(a)])), "pipe" if ring == 1 else "") for a in angles]
    places = qmc.Sobol(2, scramble=True, seed=0).random(1024) * size
    clear = cKDTree(np.array([row[:-1] for row in rows])).query(places)[0] > 0.6 * step
    clear &= np.hypot(*(places - center).T) > 1.5 * radius
    rows += [(*place, "") for place in places[clear][:600]]
    _write(points, ["x", "y", "group"], [(f"{x:.5g}", f"{y:.5g}", name) for x, y, name in rows])
    _write(conditions, ["group", "type", "value"], [
        ("pipe", "wall", ""), ("pipe", "temperature", 50), ("box", "wall", ""), ("box", "temperature", 20)])
    if not quiet:
        print(text("template", points=points, conditions=conditions))


def _ball_in_channel():
    return _ball_in_box(2.0, 9, np.array([0.7, 0.5, 0.5]), lambda grid: np.where(
        (np.minimum(grid[:, 1:], 1 - grid[:, 1:]) < 1e-9).any(1), "walls", np.where(grid[:, 0] < 1, "inlet", "outlet")))


def _ball_in_box(length, count, center, name_of):
    """Points of a box length x 1 x 1 around a ball. name_of: the groups of points on the outside of the box."""
    radius, parts = 0.2, count - 1
    axes = [np.linspace(0, length, round(length * parts) + 1), *[np.linspace(0, 1, count)] * 2]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    outside = (np.minimum(grid, [length, 1, 1] - grid) < 1e-9).any(1)
    rows = [(*place, name) for place, name in zip(grid[outside], name_of(grid[outside]))]
    for size, many, name in ((1.0, 60, "ball"), (1.3, 80, ""), (1.7, 110, "")):
        # A spiral from pole to pole spreads points evenly over a ball.
        number = np.arange(many) + 0.5
        down, around = np.arccos(1 - 2 * number / many), np.pi * (1 + 5**0.5) * number
        way = np.stack([np.cos(around) * np.sin(down), np.sin(around) * np.sin(down), np.cos(down)], 1)
        rows += [(*place, name) for place in center + size * radius * way]
    inner = grid[~outside]
    inner = inner + np.random.default_rng(0).uniform(-0.15, 0.15, inner.shape) / parts
    clear = np.linalg.norm(inner - center, axis=1) > 2.1 * radius
    return rows + [(*place, "") for place in inner[clear]]


def make_sensor_template(folder=".", quiet=False, over_time=False, flow=False):
    """Write points.csv, conditions.csv and sensors.csv: find the conductivity of a plate.

    A known flux enters through the hole. The twelve temperatures were computed for a
    conductivity of 50 and shifted at random by about half a degree, as sensors would.
    over_time=True: the hole becomes hot at once, and four sensors measure for an hour. That goes with
    density=7800, heat_capacity=480, time=3600, initial=20.
    flow=True: the hot pipe in a flow of make_flow_template instead, for a FlowShape with viscosity=0.05, density=1,
    heat_capacity=1; the conductivity was 0.05. Over time it goes with time=4, initial=20.
    """
    from . import mesh
    from .shape import PoissonShape

    sensors = Path(folder) / "sensors.csv"
    if sensors.exists():
        fail("exists", name=sensors)
    if flow:
        make_flow_template(folder, quiet=True)
        if over_time:
            _write(sensors, ["x", "y", "t", "temperature"],
                   [(*place, moment, u) for place, line in zip(_IN_FLOW, _FELT_OVER_TIME) for moment, u in zip((1, 2, 3, 4), line)])
        else:
            _write(sensors, ["x", "y", "temperature"], [(*place, u) for place, u in zip(_IN_FLOW, _FELT)])
        if not quiet:
            print(text("template", points=Path(folder) / "points.csv", conditions=f"{Path(folder) / 'conditions.csv'}, {sensors}"))
        return
    make_template(folder, dimensions=2, quiet=True)
    points, conditions = Path(folder) / "points.csv", Path(folder) / "conditions.csv"
    if over_time:
        problem = PoissonShape(points, conditions, conductivity=50, density=7800, heat_capacity=480, time=3600, initial=20)
        moments, places = np.arange(1, 9) * 450, np.array([(1.2, 0.5), (0.3, 0.2), (1.7, 0.8), (0.9, 0.85)])
        nodes, cells, found = problem._march(moments / 3600)
        values = mesh.interpolate(nodes, cells, found.T, places)
        values += np.random.default_rng(0).normal(0, 0.5, values.shape)
        _write(sensors, ["x", "y", "t", "temperature"],
               [(*place, moment, f"{u:.1f}") for place, line in zip(places.tolist(), values) for moment, u in zip(moments.tolist(), line)])
        if not quiet:
            print(text("template", points=points, conditions=f"{conditions}, {sensors}"))
        return
    lines = [("hole", "flux", 5000)] + _CONDITIONS[1:]
    _write(conditions, ["group", "type", "value"], lines)
    problem = PoissonShape(points, conditions, conductivity=50)
    problem._reference()
    random = np.random.default_rng(0)
    shape = problem.geometry
    inside = np.setdiff1d(np.arange(len(shape.points)), shape._outline)
    places = shape.points[np.sort(random.choice(inside, 12, replace=False))]
    values = mesh.interpolate(*problem._finest, places) + random.normal(0, 0.5, len(places))
    _write(sensors, ["x", "y", "temperature"], [(f"{x:.5g}", f"{y:.5g}", f"{t:.1f}") for (x, y), t in zip(places, values)])
    if not quiet:
        print(text("template", points=points, conditions=f"{conditions}, {sensors}"))


def _new_files(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = folder / "points.csv", folder / "conditions.csv"
    for file in files:
        if file.exists():
            fail("exists", name=file)
    return files


def _flat_outline(step):
    along, across = round(_WIDTH / step), round(_DEPTH / step)
    x, y = np.linspace(0, _WIDTH, along + 1), np.linspace(0, _DEPTH, across + 1)
    rows = [(0.0, b, "left") for b in y] + [(_WIDTH, b, "right") for b in y]
    rows += [(a, 0.0, "front") for a in x[1:-1]] + [(a, _DEPTH, "back") for a in x[1:-1]]
    count = round(2 * np.pi * _RADIUS / step * 1.2)
    angles = 2 * np.pi * np.arange(count) / count
    return rows + [(*(_CENTER + _RADIUS * np.array([np.cos(a), np.sin(a)])), "hole") for a in angles]


def _grid(step):
    x = np.linspace(0, _WIDTH, round(_WIDTH / step) + 1)[1:-1]
    y = np.linspace(0, _DEPTH, round(_DEPTH / step) + 1)[1:-1]
    return [(a, b) for a in x for b in y if np.hypot(a - _CENTER[0], b - _CENTER[1]) > _RADIUS + 0.4 * step]


def _inside(rows, dimensions, gap, count):
    size = np.array([_WIDTH, _DEPTH, _HEIGHT])[:dimensions]
    places = qmc.Sobol(dimensions, scramble=True, seed=0).random(4096) * size
    far = np.hypot(*(places[:, :2] - _CENTER).T) > _RADIUS + 0.3 * gap
    clear = cKDTree(np.array([row[:-1] for row in rows], float)).query(places)[0] > gap
    return [(*place, "") for place in places[far & clear][:count]]


def _write(file, header, rows):
    with open(file, "w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)

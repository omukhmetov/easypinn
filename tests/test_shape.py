"""Shapes from CSV files: reading, mistakes in files, and accuracy."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from easypinn import EasyPinnError, Flux, Geometry, PoissonShape
from easypinn.result import relative_error
from easypinn.mesh import measures
from easypinn.training import QUALITY, Settings


def circle(radius, count, group, center=(0, 0)):
    angles = 2 * np.pi * np.arange(count) / count
    return [(center[0] + radius * np.cos(a), center[1] + radius * np.sin(a), group) for a in angles]


def polygon(corners, groups, step):
    rows = []
    for start, end, group in zip(corners, corners[1:] + corners[:1], groups):
        count = round(np.hypot(end[0] - start[0], end[1] - start[1]) / step)
        rows += [(*(np.array(start) + (np.array(end) - start) * k / count), group) for k in range(count + 1)]
    return rows


def filled(rows, count, box, keep, gap=0.02):
    random = np.random.default_rng(0)
    outline = np.array([row[:2] for row in rows])
    inside = []
    while len(inside) < count:
        p = random.uniform(box[:2], box[2:])
        if keep(*p) and np.hypot(*(outline - p).T).min() > gap:
            inside.append((*p, ""))
    rows = rows + inside
    return [rows[i] for i in random.permutation(len(rows))]


def ring_rows():
    rows = circle(1, 120, "outer") + circle(0.4, 50, "inner")
    return filled(rows, 700, (-1, -1, 1, 1), lambda x, y: 0.4 < np.hypot(x, y) < 1)


SQUARE = polygon([(0, 0), (1, 0), (1, 1), (0, 1)], ["bottom", "right", "top", "left"], 0.1)
CORNER = polygon([(0, 0), (1, 0), (1, 0.5), (0.5, 0.5), (0.5, 1), (0, 1)],
                 ["bottom", "right", "notch", "notch", "top", "left"], 0.05)


@pytest.fixture
def write(tmp_path):
    def save(rows, header="x,y,group", separator=",", encoding="utf-8", decimal="."):
        lines = [header.replace(",", separator)]
        for row in rows:
            cells = [str(c) if isinstance(c, str) else f"{c:.8f}".replace(".", decimal) for c in row]
            lines.append(separator.join(cells))
        path = tmp_path / "shape.csv"
        path.write_bytes("\n".join(lines).encode(encoding))
        return path
    return save


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setitem(QUALITY, "fast", Settings(layers=1, neurons=8, points=64, adam_steps=5, lbfgs_steps=5))


def area(shape):
    return measures(shape.nodes, shape.cells).sum()


def test_ring_with_shuffled_points(write):
    shape = Geometry(write(ring_rows()))
    assert {name: len(members) for name, members in shape.groups.items()} == {"outer": 120, "inner": 50}
    assert area(shape) == pytest.approx(np.pi * (1 - 0.16), rel=0.01)
    assert not shape.contains(0, 0) and shape.contains(0.7, 0)


def test_inner_corner_is_not_cut_off(write):
    rows = filled(CORNER, 300, (0, 0, 1, 1), lambda x, y: x < 0.5 or y < 0.5)
    assert area(Geometry(write(rows))) == pytest.approx(0.75)


def test_outline_alone_is_enough(write):
    shape = Geometry(write(CORNER))
    assert area(shape) == pytest.approx(0.75)
    assert len(shape.nodes) > len(shape.points)


def test_russian_excel_file(write):
    rows = [(x, y, "край") for x, y, _ in SQUARE]
    shape = Geometry(write(rows, header="X,Y,Группа", separator=";", decimal=",", encoding="cp1251"))
    assert list(shape.groups) == ["край"] and area(shape) == pytest.approx(1)


@pytest.mark.parametrize("rows, header, words", [
    (SQUARE, "a,b,c", "must name the columns x, y, group"),
    ([(0.5, "abc", "left")] + SQUARE, "x,y,group", 'line 2, column y: "abc" is not a number'),
    ([(x, y, "") for x, y, _ in SQUARE], "x,y,group", "group column is empty"),
    (SQUARE[:5], "x,y,group", "only 5 points"),
    (SQUARE[:14], "x,y,group", "does not close near"),
    ([(x, y, "" if (x, y) == (0.5, 0) else g) for x, y, g in SQUARE], "x,y,group", "have no group"),
    ([(k / 20, 0, "line") for k in range(20)], "x,y,group", "do not enclose"),
])
def test_file_mistakes_are_explained(write, rows, header, words):
    with pytest.raises(EasyPinnError, match=words):
        Geometry(write(rows, header=header))


def test_missing_file():
    with pytest.raises(EasyPinnError, match="File not found"):
        Geometry("no_such.csv")


@pytest.mark.parametrize("boundary, words", [
    ({"left": 0}, 'Group "bottom" has no condition'),
    ({"lefft": 0}, 'There is no group "lefft"'),
    (dict.fromkeys(["left", "right", "top", "bottom"], Flux(0)), "At least one group"),
    ({"left": "1/x", "right": 0, "top": 0, "bottom": 0}, "infinite or undefined"),
])
def test_condition_mistakes_are_explained(write, boundary, words):
    with pytest.raises(EasyPinnError, match=words):
        PoissonShape(write(SQUARE), source=0, boundary=boundary)


def test_values_from_the_file_and_outputs(write, quick, tmp_path):
    rows = [(x, y, g, x + 2 * y) for x, y, g in SQUARE]
    problem = PoissonShape(write(rows, header="x,y,group,value"), source=0)
    x, y, reference = problem._reference()
    np.testing.assert_allclose(reference, x + 2 * y, atol=1e-9)
    result = problem.solve(quality="fast", quiet=True)
    with pytest.raises(EasyPinnError, match="outside the shape"):
        result.at(x=2, y=0)
    result.plot(save=tmp_path / "u.png")
    problem.geometry.plot(save=tmp_path / "g.png")
    result.save_csv(tmp_path / "u.csv")
    assert np.loadtxt(tmp_path / "u.csv", delimiter=",", skiprows=1).shape == (40, 3)


RING_CASES = {
    "two temperatures": ({"inner": 100, "outer": 20}, lambda r: 20 + 80 * np.log(r) / np.log(0.4)),
    "heat flowing in": ({"inner": Flux(1), "outer": 0}, lambda r: -0.4 * np.log(r)),
}


@pytest.mark.parametrize("case", RING_CASES)
def test_ring_against_exact_solution(write, case):
    boundary, exact = RING_CASES[case]
    problem = PoissonShape(write(ring_rows()), source=0, boundary=boundary)
    result = problem.solve(quality="fast", quiet=True)
    x, y, _ = problem._reference()
    assert relative_error(result._evaluate(x, y), exact(np.hypot(x, y))) < 0.015
    assert result.status == "good"


def test_heated_plate_in_millimeters(write):
    # u = x^2 + y^2 solves -(u_xx + u_yy) = -4 on any shape.
    rows = [(x * 200, y * 200, g) for x, y, g in SQUARE]
    problem = PoissonShape(write(rows), source=-4, boundary=dict.fromkeys(["left", "right", "top", "bottom"], "x^2+y^2"))
    result = problem.solve(quality="fast", quiet=True)
    assert result.at(x=100, y=60) == pytest.approx(13600, rel=0.02)


def test_points_almost_on_the_outline_are_left_out(write):
    """Rounded files have points a hair inside or outside the walls: they must not break the shape."""
    extra = [(0.33, 0.002, ""), (0.61, -0.001, ""), (0.998, 0.43, "")]
    shape = Geometry(write(filled(SQUARE, 200, (0.05, 0.05, 0.95, 0.95), lambda x, y: True) + extra))
    assert area(shape) == pytest.approx(1)
    with pytest.raises(EasyPinnError, match="have no group"):
        Geometry(write(filled(SQUARE, 200, (0.05, 0.05, 0.95, 0.95), lambda x, y: True) + [(0.5, -0.3, "")]))

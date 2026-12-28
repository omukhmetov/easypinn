"""Solid shapes and the pair of files: points and conditions."""

import matplotlib

matplotlib.use("Agg")

import csv

import numpy as np
import pytest
from scipy.spatial import cKDTree

from easypinn import EasyPinnError, Flux, Geometry, PoissonShape, make_template, mesh
from easypinn.mesh import measures
from easypinn.result import relative_error
from easypinn.shape import read_conditions
from easypinn.training import QUALITY, Settings


def sphere(count, radius, group):
    i = np.arange(count) + 0.5
    down, around = np.arccos(1 - 2 * i / count), np.pi * (1 + 5**0.5) * i
    places = radius * np.stack([np.cos(around) * np.sin(down), np.sin(around) * np.sin(down), np.cos(down)], 1)
    return [(*p, group) for p in places]


def wall(corner, one, two, step, group, keep=lambda p: True):
    corner, one, two = (np.array(v, float) for v in (corner, one, two))
    n, m = round(np.linalg.norm(one) / step), round(np.linalg.norm(two) / step)
    places = [corner + one * i / n + two * j / m for i in range(n + 1) for j in range(m + 1)]
    return [(*p, group) for p in places if keep(p)]


def filled(rows, count, low, high, keep, gap):
    random = np.random.default_rng(0)
    places = random.uniform(low, high, (20 * count, 3))
    places = places[keep(*places.T)]
    places = places[cKDTree(np.array([row[:3] for row in rows])).query(places)[0] > gap][:count]
    rows = rows + [(*p, "") for p in places]
    return [rows[i] for i in random.permutation(len(rows))]


def cube():
    rows = wall((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.1, "bottom") + wall((0, 0, 1), (1, 0, 0), (0, 1, 0), 0.1, "top")
    for corner, along in (((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (0, 1, 0))):
        rows += wall(corner, along, (0, 0, 1), 0.1, "sides")
    return filled(rows, 700, 0, 1, lambda x, y, z: x > -1, 0.04)


def elbow():
    corners = [(0, 0), (1, 0), (1, 0.5), (0.5, 0.5), (0.5, 1), (0, 1)]
    rows = []
    for a, b in zip(corners, corners[1:] + corners[:1]):
        rows += wall((*a, 0), (b[0] - a[0], b[1] - a[1], 0), (0, 0, 0.5), 1 / 12, "walls")
    for z, group in ((0, "bottom"), (0.5, "top")):
        rows += wall((0, 0, z), (1, 0, 0), (0, 1, 0), 1 / 12, group, lambda p: min(p[0], p[1]) <= 0.5 + 1e-9)
    return filled(rows, 1000, 0, (1, 1, 0.5), lambda x, y, z: (x < 0.5) | (y < 0.5), 0.03)


def shell():
    rows = sphere(700, 1, "outer") + sphere(200, 0.45, "inner")
    return filled(rows, 1500, -1, 1, lambda x, y, z: (x**2 + y**2 + z**2 < 1) & (x**2 + y**2 + z**2 > 0.45**2), 0.05)


def save(file, header, rows):
    with open(file, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)
    return file


@pytest.fixture
def write(tmp_path):
    return lambda rows, header=("x", "y", "z", "group"): save(tmp_path / "points.csv", header, rows)


@pytest.fixture
def conditions(tmp_path):
    return lambda rows: save(tmp_path / "conditions.csv", ("group", "type", "value"), rows)


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setitem(QUALITY, "fast", Settings(layers=1, neurons=8, points=64, adam_steps=5, lbfgs_steps=5))


def volume(shape):
    return measures(shape.nodes, shape.cells).sum()


@pytest.mark.parametrize("make, expected", [
    (cube, 1.0), (elbow, 0.375), (shell, 4 / 3 * np.pi * (1 - 0.45**3)),
])
def test_solids_are_recognized(write, make, expected):
    assert volume(Geometry(write(make()))) == pytest.approx(expected, rel=0.01)


def test_surface_with_directions_needs_no_points_inside(write):
    rows = [(*row[:3], *row[:3], row[3]) for row in sphere(700, 1, "outer")]
    rows += [(*row[:3], *(-np.array(row[:3])), row[3]) for row in sphere(200, 0.45, "inner")]
    shape = Geometry(write(rows, header=("x", "y", "z", "nx", "ny", "nz", "group")))
    assert volume(shape) == pytest.approx(4 / 3 * np.pi * (1 - 0.45**3), rel=0.015)
    assert not shape.contains(0, 0, 0) and shape.contains(0.7, 0, 0)


def test_surface_alone_asks_for_help(write):
    with pytest.raises(EasyPinnError, match="where the inside of the solid is"):
        Geometry(write(sphere(300, 1, "skin")))


def test_heat_through_a_cube(write, conditions):
    # Twice insulated by the sides, the temperature rises evenly from 20 to 100.
    file = conditions([("bottom", "temperature", 20), ("top", "Temperature", "20+80*z"), ("sides", "insulated", "")])
    result = PoissonShape(write(cube()), file).solve(quality="fast", quiet=True)
    assert result.status == "good"
    assert result.at(x=0.5, y=0.3, z=0.25) == pytest.approx(40, abs=0.5)


@pytest.mark.parametrize("count", [5, 7])
def test_check_is_right_for_points_on_an_even_grid(tmp_path, count):
    """Such a grid gives many completely flat cells between the points."""
    line = np.linspace(0, 1, count)
    places = np.stack(np.meshgrid(line, line, line, indexing="ij"), -1).reshape(-1, 3)
    on_side = ((places == 0) | (places == 1)).any(1)
    names = np.where(places[:, 2] == 0, "hot", np.where(places[:, 2] == 1, "cold", np.where(on_side, "side", "")))
    save(tmp_path / "cube.csv", ["x", "y", "z", "group"], [[*place, name] for place, name in zip(places, names)])
    problem = PoissonShape(tmp_path / "cube.csv", {"hot": 100, "cold": 0, "side": Flux(0)})
    _, _, z, u = problem._reference()
    assert relative_error(u, 100 * (1 - z)) < 0.01
    assert problem._reference_doubt < 0.01


def test_flux_and_conductivity_in_a_cube(write):
    # 500 enters through the top of a material with conductivity 50: slope 10.
    problem = PoissonShape(write(cube()), {"bottom": 20, "top": Flux(500), "sides": Flux(0)}, conductivity=50)
    *_, z, reference = problem._reference()
    np.testing.assert_allclose(reference, 20 + 10 * z, atol=0.1)
    assert problem.solve(quality="fast", quiet=True).at(x=0.5, y=0.5, z=1) == pytest.approx(30, abs=0.2)


def test_hollow_ball_against_exact_solution(write):
    result = PoissonShape(write(shell()), {"inner": 100, "outer": 20}).solve(quality="fast", quiet=True)
    x, y, z = result.problem.geometry.points.T
    exact = 20 + 80 * (1 / np.sqrt(x**2 + y**2 + z**2) - 1) / (1 / 0.45 - 1)
    assert relative_error(result._evaluate(x, y, z), exact) < 0.03
    assert result.status in ("good", "approximate")


@pytest.mark.parametrize("rows, words", [
    ([("hole", "warm", 5)], 'line 2: unknown type "warm"'),
    ([("hole", "flux", "")], 'group "hole" has no value'),
    ([("hole", "flux", 1), ("hole", "flux", 2)], 'line 3: group "hole" is listed twice'),
])
def test_mistakes_in_conditions_are_explained(conditions, rows, words):
    with pytest.raises(EasyPinnError, match=words):
        read_conditions(conditions(rows))


def test_conditions_from_russian_excel(tmp_path):
    file = tmp_path / "c.csv"
    file.write_bytes("Группа;Тип;Значение\nверх;температура;36,6\nниз;поток;-2,5\nбок;изоляция;\n".encode("cp1251"))
    found = read_conditions(file)
    assert found["верх"] == 36.6 and found["низ"].value == -2.5 and found["бок"].value == 0


@pytest.mark.parametrize("dimensions", [2, 3])
def test_template_works_as_it_is(tmp_path, quick, capsys, dimensions):
    make_template(tmp_path / "new", dimensions=dimensions)
    problem = PoissonShape(tmp_path / "new/points.csv", tmp_path / "new/conditions.csv")
    problem.check(save=tmp_path / "check.png")
    printed = capsys.readouterr().out
    assert "hole: temperature 100" in printed and "front: insulated" in printed
    result = problem.solve(quality="fast", quiet=True)
    result.plot(save=tmp_path / "u.png")
    result.save_csv(tmp_path / "u.csv")
    assert np.loadtxt(tmp_path / "u.csv", delimiter=",", skiprows=1).shape[1] == dimensions + 1
    with pytest.raises(EasyPinnError, match="already exists"):
        make_template(tmp_path / "new", dimensions=dimensions)
    problem.geometry.save_conditions(tmp_path / "blank.csv")
    with pytest.raises(EasyPinnError, match="has no value"):
        read_conditions(tmp_path / "blank.csv")


def test_cut_and_coordinates_of_a_solid(write, quick, tmp_path):
    result = PoissonShape(write(cube()), {"bottom": 0, "top": 1, "sides": Flux(0)}).solve(quality="fast", quiet=True)
    result.plot(save=tmp_path / "cut.png", x=0.3)
    with pytest.raises(EasyPinnError, match="does not cross the shape"):
        result.plot(save=tmp_path / "cut.png", z=7)
    with pytest.raises(EasyPinnError, match="needs the coordinates x, y, z"):
        result.at(x=0.5, y=0.5)


def test_flux_stays_on_its_own_side_of_an_edge(tmp_path):
    """Points on the rim of the hole belong to the hole only; the slivers of top and bottom there do not."""
    make_template(tmp_path)
    boundary = {"hole": Flux(500), "left": 20, "right": 20, "front": Flux(0), "back": Flux(3),
                "top": Flux(0), "bottom": Flux(0)}
    problem = PoissonShape(tmp_path / "points.csv", boundary, conductivity=16)
    nodes = problem.geometry.nodes
    entering = sum((mesh.face_sizes(nodes, faces) * q).sum() for faces, q in problem._fluxes) * 16
    hole = 2 * np.pi * 0.22 * 0.5
    assert entering == pytest.approx(500 * hole + 3 * 1, rel=0.02)

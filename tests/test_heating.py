"""Heating and cooling of shapes over time."""

import math

import matplotlib
import numpy as np
import pytest
from pretend_card import pretend_card

matplotlib.use("agg")

from easypinn import EasyPinnError, Flux, PoissonShape, mesh
from easypinn.heating import _carries, _distance, _soaks


def _write(file, rows, axes):
    names = ",".join("xyz"[:axes])
    file.write_text(f"{names},group\n" + "\n".join(",".join(map(str, row)) for row in rows))
    return file


@pytest.fixture
def square(tmp_path):
    """A square of size 1 with the groups left, right and rest."""
    line = np.linspace(0, 1, 13)
    rows = [(x, y, "left" if x == 0 else "right" if x == 1 else "rest" if y in (0, 1) else "") for x in line for y in line]
    return _write(tmp_path / "square.csv", rows, 2)


@pytest.fixture
def cube(tmp_path):
    line = np.linspace(0, 1, 6)
    rows = [(x, y, z, "low" if z == 0 else "high" if z == 1 else "side" if {x, y} & {0, 1} else "") for x in line for y in line for z in line]
    return _write(tmp_path / "cube.csv", rows, 3)


def cooling(x, t):
    """A slab of thickness 1 and temperature 1 whose two sides are suddenly at 0."""
    odd = 2 * np.arange(200) + 1
    return (4 / (odd * np.pi) * np.sin(odd * np.pi * np.asarray(x)[..., None]) * np.exp(-((odd * np.pi) ** 2) * np.asarray(t)[..., None])).sum(-1)


def test_the_classical_check_against_exact_solutions(square, cube):
    problem = PoissonShape(square, {"left": 0, "right": 0, "rest": 0}, time=0.1, initial=1)
    x, y, t, u = problem._reference()
    miss = np.sqrt(((u - cooling(x, t) * cooling(y, t)) ** 2).mean(1)) / u.std()
    assert miss[0] < 0.03 and miss[3:].max() < 0.004 and problem._reference_doubt > miss.max() / 3
    # Heat that enters an insulated body stays there.
    problem = PoissonShape(cube, {"low": Flux(3), "high": Flux(0), "side": Flux(0)}, source=1, density=2, time=0.5, initial=5)
    *_, z, t, u = problem._reference()
    nodes, cells, u = problem._finest
    mean = (u[:, cells].mean(2) * mesh.measures(nodes, cells)).sum(1)
    np.testing.assert_allclose(mean, 5 + (3 + 1) / 2 * t[:, 0], rtol=1e-3)


def test_heat_that_enters_a_thick_wall():
    away, step = np.array([0.02, 0.3]), 1e-6
    for kind in (0, 1):
        def value(away, t):
            return _soaks(away, t, 0.7)[kind][0]
        _, by_distance, by_time = _soaks(away, 0.05, 0.7)[kind]
        np.testing.assert_allclose(by_distance, (value(away + step, 0.05) - value(away - step, 0.05)) / (2 * step), rtol=1e-5)
        np.testing.assert_allclose(by_time, (value(away, 0.05 + step) - value(away, 0.05 - step)) / (2 * step), rtol=1e-5)


def test_distance_to_triangles():
    faces = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0], [0, 1, 0]]], float)
    outward = np.array([[0, 0, -1.0]] * 2)
    places = np.array([[0.2, 0.3, 0.5], [2, 0.5, 0], [-3, -4, 0], [0.4, 0.4, 0]], float)
    near, way = _distance(places, faces, outward)
    np.testing.assert_allclose(near, [0.5, 1, 5, 0], atol=1e-12)
    np.testing.assert_allclose(way, [[0, 0, 1], [1, 0, 0], [-0.6, -0.8, 0], [0, 0, 1]], atol=1e-12)
    assert (_distance(places, faces, outward, 0.1)[0][:3] > 0.1).all()


def test_cooling_square(square):
    result = PoissonShape(square, {"left": 0, "right": 0, "rest": 0}, time=0.1, initial=1).solve("fast", quiet=True)
    assert result.error < 0.04
    x, t = np.random.default_rng(0).uniform(0.05, 0.95, (2, 50)), np.geomspace(1e-3, 0.1, 50)
    np.testing.assert_allclose(result._evaluate(*x, t), cooling(x[0], t) * cooling(x[1], t), atol=0.03)
    assert result.at(0.5, 0.5, t=0) == 1  # the start holds exactly
    assert result.at(0.5, 0.5) == pytest.approx(float(cooling(0.5, 0.1) ** 2), abs=0.02)
    half = result.time_until(0.5, 0.5, 0.5)
    assert float(cooling(0.5, half) ** 2) == pytest.approx(0.5, abs=0.02)
    assert result.time_until(-1, 0.5, 0.5) is None
    low, high = result.limits()
    assert low == pytest.approx(0, abs=0.03) and high == pytest.approx(1, abs=0.03)


def test_heating_by_a_flux(square):
    # The left side is heated, everything else is insulated: exact while heat has not reached the right side.
    result = PoissonShape(square, {"left": Flux(20), "right": Flux(0), "rest": Flux(0)}, conductivity=2, density=4, time=0.1, initial="10")\
        .solve("fast", quiet=True)
    assert result.status == "good"
    (exact, _, _), away = _soaks(np.array([0.0]), 0.1, 0.5)[1], 1e-9
    assert result.at(away, 0.5) == pytest.approx(10 + 20 / 2 * exact[0], rel=0.01)
    x = np.linspace(0, 1, 9)
    np.testing.assert_allclose(result.moment(0.05)._field("heat_flux", np.zeros(3), np.array([0.2, 0.5, 0.8])), 20, rtol=0.05)
    assert result.at(1, 0.5, t=0.01) == pytest.approx(10, abs=0.05) and len(x)


def test_cooling_cube(cube):
    result = PoissonShape(cube, {"low": 1, "high": 0, "side": Flux(0)}, time=0.3, initial=0).solve("fast", quiet=True, newton_steps=8, points=1000, moments=5)
    exact = 1 - 0.5 - sum(2 / (k * math.pi) * math.sin(k * math.pi / 2) * math.exp(-((k * math.pi) ** 2) * 0.3) for k in range(1, 9))
    assert result.at(0.5, 0.5, 0.5) == pytest.approx(exact, abs=0.03)


def test_pictures_and_files(square, tmp_path):
    problem = PoissonShape(square, {"left": 100, "right": 20, "rest": Flux(0)}, time=600, initial="20+5*y", conductivity=1e-3)
    result = problem.solve("fast", quiet=True, newton_steps=2, points=100, moments=2, neurons=6)
    figure = result.plot(tmp_path / "map.png", t=60, units=True)
    assert figure.axes[0].get_title().startswith("t = 60 s")
    result.plot(tmp_path / "flux.png", what="heat_flux", view="streams")
    graph = result.plot_over_time([(0.2, 0.5), (0.6, 0.5)], tmp_path / "graph.png")
    assert len(graph.axes[0].lines) == 2
    result.animate(tmp_path / "film.gif", frames=3)
    from PIL import Image
    assert Image.open(tmp_path / "film.gif").n_frames == 3
    result.save_csv(tmp_path / "all.csv")
    table = np.genfromtxt(tmp_path / "all.csv", delimiter=",", names=True)
    assert table.dtype.names == ("x", "y", "t", "u") and len(table) == 11 * 169 and table["t"].max() == 600
    result.save_csv(tmp_path / "one.csv", t=300)
    assert len((tmp_path / "one.csv").read_text().splitlines()) == 170
    with pytest.raises(EasyPinnError):
        result.at(0.5, 0.5, t=601)


def test_the_classical_check_with_a_flow_and_with_changes(square):
    # An even flow carries a warm front along; the formula is for a channel without an end.
    problem = PoissonShape(square, {"left": 1, "right": Flux(0), "rest": Flux(0)}, conductivity=0.02, velocity=(1, 0), time=0.5, initial=0)
    x, y, t, u = problem._reference()
    exact = _carries(x, t, 0.02, 1.0)[0][0]
    inside = x[0] < 0.7
    assert np.sqrt(((u - exact)[2:, inside] ** 2).mean(1)).max() < 0.004 * u.std() + problem._reference_doubt * u.std() / 2
    # The outline follows a formula that fits a known answer.
    known = "exp(-32*t)*cos(4*x)*cos(4*y)"
    problem = PoissonShape(square, {"left": known, "right": known, "rest": known}, time=0.1, initial="cos(4*x)*cos(4*y)")
    x, y, t, u = problem._reference()
    assert abs(u - np.exp(-32 * t) * np.cos(4 * x) * np.cos(4 * y)).max() < 0.02
    # What is switched on later gives the same, later.
    late = PoissonShape(square, {"left": "0; 0.1: 1", "right": 0, "rest": Flux(0)}, time=0.2, initial=0)
    early = PoissonShape(square, {"left": 1, "right": 0, "rest": Flux(0)}, time=0.1, initial=0)
    assert late._stages == [(0, 0.1), (0.1, 0.2)]
    np.testing.assert_allclose(late._reference()[-1], np.vstack([0 * u, early._reference()[-1]]), atol=1e-6)


def test_heat_carried_away_from_a_wall():
    away, step = np.array([0.02, 0.3, 1.0]), 1e-6
    for speed in (-2.0, 0.0, 1.5):
        (_, by_distance, by_time), by_speed = _carries(away, 0.3, 0.05, np.full(3, speed))
        for slope, change in ((by_distance, (step, 0, 0)), (by_time, (0, step, 0)), (by_speed, (0, 0, step))):
            more, less = (_carries(away + sign * change[0], 0.3 + sign * change[1], 0.05, np.full(3, speed) + sign * change[2])[0][0] for sign in (1, -1))
            np.testing.assert_allclose(slope, (more - less) / (2 * step), atol=1e-7)


def test_a_front_carried_by_a_flow(square):
    problem = PoissonShape(square, {"left": 1, "right": Flux(0), "rest": Flux(0)}, conductivity=0.02, velocity=("1.5*(1-(2*y-1)^2)", 0), time=0.5, initial=0)
    result = problem.solve("fast", quiet=True, newton_steps=30)
    assert result.error < 0.05
    assert result.time_until(0.5, 0.5, 0.5) == pytest.approx(0.5 / 1.5, abs=0.05)


def test_conditions_that_change_with_time(square, tmp_path):
    result = PoissonShape(square, {"left": {0: 0, 0.1: 1}, "right": 0, "rest": Flux(0)}, time=0.2, initial=0).solve("fast", quiet=True)
    assert result.error < 0.02 and list(result.history) == ["temperature@1", "temperature@2"]
    assert abs(result.at(0.5, 0.5, t=0.1)) < 0.01 and result.at(0.01, 0.5, t=0.2) == pytest.approx(0.99, abs=0.02)
    result.plot_convergence(tmp_path / "curves.png")
    # Two sides whose temperatures move apart meet in the corners.
    result = PoissonShape(square, {"left": "10*t", "right": 0, "rest": 0}, time=0.1, initial=0).solve("fast", quiet=True)
    assert result.error < 0.02


def test_the_result_tells_from_when_on_it_is_better(square):
    problem = PoissonShape(square, {"left": 0, "right": 0, "rest": 0}, time=100, initial=1)
    problem._errors = np.array([0.08, 0.06, 0.03, *[0.02] * 10])
    assert problem._notes() == ["The error is largest at the start. From t = 5 on it is at most 3%."]
    problem._errors = problem._errors / 4
    assert "From t = 5 on it is at most 0.75%" in problem._notes()[0]
    problem._errors = problem._errors[::-1]
    assert problem._notes() == []


@pytest.mark.parametrize("options, words", [
    ({"time": 5}, "initial=20"), ({"initial": 5}, "time=600"), ({"source": "1; 5: 2"}, "changes with time"),
    ({"time": 9, "initial": 1, "source": "1; 5: 2; 3: 1"}, "could not read"), ({"time": 9, "initial": 1, "source": "sin(99*t)"}, "too often"),
    ({"time": -1, "initial": 1}, "time"), ({"time": 5, "initial": "1/x"}, "initial"),
])
def test_mistakes_are_explained(square, options, words):
    with pytest.raises(EasyPinnError, match=words):
        PoissonShape(square, {"left": 0, "right": 0, "rest": 0}, **options)


def test_mistakes_in_settings_are_explained(square):
    problem = PoissonShape(square, {"left": 0, "right": 0, "rest": 0}, time=1, initial=1)
    with pytest.raises(EasyPinnError, match="at least 160"):
        problem.solve("fast", quiet=True, points=100)
    with pytest.raises(EasyPinnError, match="moments"):
        problem.solve("fast", quiet=True, moments=1.5)
    assert type(PoissonShape(square, {"left": 0, "right": 0, "rest": 0})) is PoissonShape


@pytest.mark.parametrize("placing", [{}, {"layout": "grid"}, {"layout": "walls", "near": "left"}])
def test_the_card_gives_the_answer_of_the_processor(square, monkeypatch, placing):
    problem = PoissonShape(square, {"left": 1, "right": Flux(2), "rest": 0}, time=0.1, initial="x*y")
    settings = {"quiet": True, "newton_steps": 4, "neurons": 8, "points": 200, "moments": 4} | placing
    usual = problem.solve("fast", **settings)
    with pretend_card(monkeypatch):
        result = problem.solve("fast", device="gpu", **settings)
    assert result.error == pytest.approx(usual.error, rel=1e-6)


def test_the_card_with_a_flow_and_changes(square, monkeypatch):
    problem = PoissonShape(square, {"left": "10*t", "right": Flux("1; 0.05: 0"), "rest": 0}, velocity=("y*(1-y)", 0), time=0.1, initial="x*y")
    settings = {"quiet": True, "newton_steps": 3, "neurons": 8, "points": 100, "moments": 4}
    usual = problem.solve("fast", **settings)
    with pretend_card(monkeypatch):
        result = problem.solve("fast", device="gpu", **settings)
    assert result.error == pytest.approx(usual.error, rel=1e-6)

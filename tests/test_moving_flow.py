"""Flows that change with time: alone, with heat, and moved by heat."""

import matplotlib
import numpy as np
import pytest
from pretend_card import pretend_card

matplotlib.use("agg")

from scipy.spatial import Delaunay

from easypinn import EasyPinnError, FlowShape, mesh
from easypinn.moving_flow import MovingFlow, MovingWarmFlow, lagrange, radau
from easypinn.moving_fluid import MovingFluid

QUICK = {"layers": 2, "neurons": 14, "points": 1000, "newton_steps": 20}
WALL, INSULATED = {"wall": True}, {"insulated": True}
CHANNEL = {"left": {"speed": "6*y*(1-y)"}, "right": {"outlet": True}, "top": WALL, "bottom": WALL}


@pytest.fixture
def square(tmp_path):
    def make(parts=12):
        line = np.linspace(0, 1, parts + 1)
        rows = [(x, y, "left" if x == 0 else "right" if x == 1 else "bottom" if y == 0 else "top" if y == 1 else "")
                for x in line for y in line]
        file = tmp_path / f"square{parts}.csv"
        file.write_text("x,y,group\n" + "\n".join(f"{x},{y},{name}" for x, y, name in rows))
        return file
    return make


def test_moments_of_a_stage_follow_a_curve_exactly():
    parts, rates = radau(4)
    assert parts[-1] == pytest.approx(1) and np.all(np.diff(parts) > 0)
    # rates turns values at the moments into how fast they change: exact up to the fourth power.
    parts = np.array(parts)
    assert rates @ parts**4 == pytest.approx(4 * parts**3)
    of_change, of_pressure = lagrange(parts, 0.3)
    assert of_change @ parts**4 == pytest.approx(0.3**4) and of_pressure @ parts**3 == pytest.approx(0.3**3)


def test_classical_solver_on_a_vortex_that_drifts_away():
    """The vortex of Taylor and Green, carried along by an even flow: known exactly at every moment."""
    friction, k, line = 0.01, np.pi, np.linspace(0, 1, 15)
    nodes = np.stack(np.meshgrid(line, line), -1).reshape(-1, 2)
    nodes[:, 0] += 0.01 * np.sin(7 * nodes[:, 1]) * np.sin(np.pi * nodes[:, 0])
    cells = Delaunay(nodes).simplices
    pairs, middle = mesh.middles(cells, len(nodes))
    places = np.vstack([nodes, nodes[pairs].mean(1)])

    def velocity(t, at=places):
        a, b, left = k * (at[:, 0] - t), k * (at[:, 1] - t / 2), np.exp(-2 * friction * k**2 * t)
        return np.stack([1 - np.cos(a) * np.sin(b) * left, 0.5 + np.sin(a) * np.cos(b) * left], 1)

    held = np.flatnonzero((np.abs(places * (1 - places)) < 1e-9).any(1))
    fluid = MovingFluid(nodes, cells, middle, len(places), friction, held, lambda t: velocity(t, places[held]), True)
    found = fluid.march([0.5], lambda t: 0.02, 0.002, velocity(0.0))[0][0]
    assert np.abs(found - velocity(0.5)).max() < 0.005


def test_flow_sets_out_from_rest(square, tmp_path):
    problem = FlowShape(square(), CHANNEL, viscosity=0.1, time=1.5, starts_in=0.2)
    assert type(problem) is MovingFlow and problem.time_dependent
    result = problem.solve("fast", quiet=True, **QUICK)
    assert result.errors["velocity"] < 0.04 and result.errors["pressure"] < 0.08
    assert result.at(0.5, 0.5, t=0)["speed"] == 0
    assert result.at(0.5, 0.5)["velocity_x"] == pytest.approx(1.5, rel=0.04)
    assert result.at(0.2, 0.5, t=0.1)["speed"] < result.at(0.2, 0.5, t=0.2)["speed"]
    assert 0 < result.time_until(0.7, 0.1, 0.5) < 0.25 and result.time_until(9, 0.5, 0.5) is None
    assert any("0.2 s" in note for note in problem._notes())
    result.plot(tmp_path / "now.png", t=0.3, what="vorticity")
    result.plot_over_time([(0.5, 0.5), (0.5, 0.2)], tmp_path / "time.png", what="pressure")
    result.animate(tmp_path / "flow.gif", frames=3)
    result.save_csv(tmp_path / "flow.csv")
    table = np.genfromtxt(tmp_path / "flow.csv", delimiter=",", names=True)
    assert table.dtype.names[:3] == ("x", "y", "t") and len(table) == 11 * 169
    with pytest.raises(EasyPinnError):
        result.at(0.5, 0.5, t=2)


def test_speed_that_changes_later(square):
    pulse = CHANNEL | {"left": {"speed": {0: "6*y*(1-y)", 1: "3*y*(1-y)"}}}
    problem = FlowShape(square(), pulse, viscosity=0.1, time=2, starts_in=0.2)
    assert {0.0, 1.0, 1.2} <= {round(start, 9) for start, _ in problem._stages}
    result = problem.solve("fast", quiet=True, **QUICK)
    assert result.errors["velocity"] < 0.05
    assert result.at(0.5, 0.5, t=1)["velocity_x"] == pytest.approx(1.5, rel=0.05)
    assert result.at(0.5, 0.5, t=2)["velocity_x"] == pytest.approx(0.75, rel=0.05)


def test_heat_goes_along_with_the_flow(square):
    warm = {name: given | INSULATED for name, given in CHANNEL.items()}
    warm["left"] = CHANNEL["left"] | {"temperature": 20}
    warm["top"] = WALL | {"temperature": 80}
    del warm["right"]["insulated"]
    problem = FlowShape(square(), warm, viscosity=0.1, conductivity=0.1, time=1, starts_in=0.2, initial=20)
    assert type(problem) is MovingWarmFlow and len(problem._networks) == 2 * len(problem._stages)
    result = problem.solve("fast", quiet=True, heat={"neurons": 20}, **QUICK)
    assert set(result.errors) == {"velocity", "pressure", "temperature"}
    assert result.errors["temperature"] < 0.08
    assert result.at(0.7, 0.5, t=0)["temperature"] == pytest.approx(20)
    assert result.at(0.7, 0.9, t=1)["temperature"] > result.at(0.7, 0.9, t=0.3)["temperature"] > 21


def test_warm_fluid_begins_to_rise(square):
    sides = {"left": WALL | {"temperature": 1}, "right": WALL | {"temperature": 0}, "bottom": WALL | INSULATED, "top": WALL | INSULATED}
    problem = FlowShape(square(), sides, viscosity=0.71, conductivity=1, expansion=1e3 * 0.71 / 9.81, time=0.1, initial=0)
    assert len(problem._networks) == len(problem._stages)  # one network for both
    result = problem.solve("fast", quiet=True, **QUICK | {"points": 1200, "newton_steps": 35})
    assert result.errors["velocity"] < 0.08 and result.errors["temperature"] < 0.08
    # Up along the hot side, down along the cold one.
    assert result.at(0.2, 0.5)["velocity_y"] > 0 > result.at(0.8, 0.5)["velocity_y"]
    with pytest.raises(EasyPinnError):
        problem.solve("fast", quiet=True, heat={"neurons": 20})


@pytest.mark.parametrize("more, word", [
    ({"initial": 20}, "initial"), ({"starts_in": 1}, "starts_in"), ({"time": 1, "initial": 20}, "rest"), ({"time": -1}, "time"),
    ({"time": 1, "starts_in": 0}, "starts_in"),
])
def test_what_does_not_fit_is_explained(square, more, word):
    with pytest.raises(EasyPinnError, match=word):
        FlowShape(square(), CHANNEL, viscosity=0.1, **more)


def test_heat_needs_a_start(square):
    warm = CHANNEL | {"left": CHANNEL["left"] | {"temperature": 20}, "top": WALL | {"temperature": 80}, "bottom": WALL | INSULATED}
    with pytest.raises(EasyPinnError, match="initial"):
        FlowShape(square(), warm, viscosity=0.1, conductivity=0.1, time=1)


def test_wrong_number_of_moments(square):
    problem = FlowShape(square(), CHANNEL, viscosity=0.1, time=1)
    for moments in (1, 7, 2.5):
        with pytest.raises(EasyPinnError, match="moments"):
            problem.solve("fast", quiet=True, moments=moments)


def test_conditions_file_may_change_with_time(square, tmp_path):
    file = tmp_path / "conditions.csv"
    file.write_text("group,type,value\nleft,speed,0: 6*y*(1-y); 1: 0\nright,outlet,\ntop,wall,\nbottom,wall,\n")
    problem = FlowShape(square(), file, viscosity=0.1, time=2)
    assert any(abs(start - 1) < 1e-9 for start, _ in problem._stages)
    with pytest.raises(EasyPinnError):
        FlowShape(square(), file, viscosity=0.1)


def test_on_a_card(square, monkeypatch):
    warm = {"left": CHANNEL["left"] | {"temperature": 20}, "right": {"outlet": True},
            "top": WALL | {"temperature": 80}, "bottom": WALL | INSULATED}
    problem = FlowShape(square(8), warm, viscosity=0.1, conductivity=0.1, time=0.5, initial=20)
    settings = {"layers": 2, "neurons": 8, "points": 400, "newton_steps": 3}
    usual = problem.solve("fast", quiet=True, **settings).errors
    with pretend_card(monkeypatch):
        errors = problem.solve("fast", quiet=True, device="gpu", **settings).errors
    assert errors == pytest.approx(usual, rel=1e-5)

"""Flows in solid shapes that change with time, alone and with heat."""

import matplotlib

matplotlib.use("agg")

import numpy as np
import pytest
from scipy.spatial import Delaunay

from easypinn import FlowShape, mesh, moving_solid_flow, solid_flow
from easypinn.moving_solid_flow import MovingSolidFlow, MovingWarmSolidFlow
from easypinn.moving_solid_fluid import MovingSolidFluid

QUICK = {"layers": 2, "neurons": 14, "points": 900, "newton_steps": 10}
CHANNEL = {"in": {"speed": "16*y*(1-y)*z*(1-z)"}, "out": {"outlet": True}}


@pytest.fixture(autouse=True)
def one_classical_answer(monkeypatch):
    monkeypatch.setattr(moving_solid_flow, "_REFINED", 0)
    monkeypatch.setattr(solid_flow, "_REFINED", 0)
    monkeypatch.setattr(MovingSolidFlow.reference, "__defaults__", (8, None, 1))


@pytest.fixture
def cube(tmp_path):
    line = np.linspace(0, 1, 6)
    rows = []
    for x in line:
        for y in line:
            for z in line:
                wall = {y, z} & {0.0, 1.0}
                rows.append(f"{x},{y},{z}," + ("walls" if wall else "in" if x == 0 else "out" if x == 1 else ""))
    file = tmp_path / "cube.csv"
    file.write_text("x,y,z,group\n" + "\n".join(rows))
    return file


def test_classical_solver_on_a_vortex_that_drifts_away():
    """The vortex of Taylor and Green, the same at every height, carried along by an even flow."""
    friction, k, line = 0.02, np.pi, np.linspace(0, 1, 8)
    nodes = np.stack(np.meshgrid(line, line, line), -1).reshape(-1, 3)
    nodes += 0.01 * np.random.default_rng(0).uniform(-1, 1, nodes.shape) * ((nodes > 0) & (nodes < 1))
    cells = Delaunay(nodes).simplices
    size = mesh.measures(nodes, cells)
    cells = cells[size > 1e-6 * np.median(size)]
    pairs, middle = mesh.middles(cells, len(nodes))
    places = np.vstack([nodes, nodes[pairs].mean(1)])

    def velocity(t, at=places):
        a, b, left = k * (at[:, 0] - t), k * (at[:, 1] - t / 2), np.exp(-2 * friction * k**2 * t)
        return np.stack([1 - np.cos(a) * np.sin(b) * left, 0.5 + np.sin(a) * np.cos(b) * left, 0 * a], 1)

    held = np.flatnonzero((np.abs(places * (1 - places)) < 1e-9).any(1))
    fluid = MovingSolidFluid(nodes, cells, middle, len(places), friction, held, lambda t: velocity(t, places[held]), True)
    found = fluid.march([0.3], lambda t: 0.03, 0.004, velocity(0.0))[0][0]
    assert all(fluid.rounds) and np.sqrt(((found - velocity(0.3)) ** 2).sum(1).mean()) < 0.005


@pytest.mark.parametrize("walls", [{"temperature": 80}, {"flux": 100}])
def test_classical_answer_ends_as_the_steady_one(cube, walls):
    warm = {"in": CHANNEL["in"] | {"temperature": 20}, "out": CHANNEL["out"], "walls": walls}
    given = dict(viscosity=0.1, conductivity=0.1)
    moving = FlowShape(cube, warm, time=12, initial=20, **given)
    assert type(moving) is MovingWarmSolidFlow
    velocity, pressure, _, corners, used, _, warmth = moving.reference()[0]
    steady = FlowShape(cube, warm, **given)
    right, pushed, *_ = steady._reference()
    assert np.abs(velocity[-1] - right).max() < 0.01
    assert np.abs(pressure[-1] - pushed)[used].max() < 0.02 * np.ptp(pushed[used])
    problem = steady._heat_problem((0, 0, 0))
    problem._reference_velocity = right
    x, y, z, heat = problem._reference()
    nodes, cells = steady._shape.nodes, steady._shape.cells
    places = np.vstack([nodes, nodes[mesh.middles(cells, corners)[0]].mean(1)])
    number = {tuple(place): k for k, place in enumerate(places.round(9).tolist())}
    same = [number[tuple(place)] for place in np.stack([x, y, z], 1).round(9).tolist()]
    assert np.sqrt(((warmth[-1][same] - heat) ** 2).mean()) < 0.05 * heat.std()


def test_flow_sets_out_from_rest(cube, tmp_path):
    problem = FlowShape(cube, CHANNEL, viscosity=0.1, time=1.2, starts_in=0.2)
    assert type(problem) is MovingSolidFlow
    result = problem.solve("fast", quiet=True, **QUICK)
    assert result.errors["velocity"] < 0.15
    middle = (0.5, 0.5, 0.5)
    assert result.at(*middle, t=0)["speed"] == 0 and result.at(*middle)["velocity_x"] == pytest.approx(1, abs=0.15)
    # A stage begins with what the one before has ended with.
    end = problem._stages[0][1]
    before, after = (result.at(*middle, t=end * part)["velocity_x"] for part in (1, 1 + 1e-6))
    assert before == pytest.approx(after, abs=1e-4)
    # Fluid is neither made nor lost anywhere.
    step = 1e-4
    spread = sum((result.at(*(np.array(middle) + step * axis), t=0.7)[name] - result.at(*(np.array(middle) - step * axis), t=0.7)[name]) / (2 * step)
                 for axis, name in zip(np.eye(3), ("velocity_x", "velocity_y", "velocity_z")))
    assert abs(spread) < 1e-5
    assert result.time_until(0.3, *middle) < 0.3
    result.plot(tmp_path / "flow.png", t=0.3)
    result.save_csv(tmp_path / "answer.csv", t=1.2)
    assert (tmp_path / "answer.csv").read_text().startswith("x,y,z,velocity_x")


def test_heat_in_a_flow_that_sets_out(cube):
    warm = {"in": CHANNEL["in"] | {"temperature": "20; 0.6: 50"}, "out": CHANNEL["out"], "walls": {"temperature": 80}}
    problem = FlowShape(cube, warm, viscosity=0.1, conductivity=0.1, time=0.9, initial=20)
    result = problem.solve("fast", quiet=True, **QUICK)
    assert [name.split("@")[0] for name in problem._networks[:2]] == ["flow", "temperature"]
    assert set(result.errors) == {"velocity", "pressure", "temperature"} and result.errors["temperature"] < 0.35
    t, warmth = result.over_time(0.5, 0.5, 0.5, "temperature", 4)
    assert warmth[0] == pytest.approx(20) and 20 < warmth[-1] < 80
    assert result.at(0.02, 0.5, 0.5, t=0.9)["temperature"] == pytest.approx(50, abs=12)


def test_stages_are_short_after_a_sudden_change_and_grow(cube):
    problem = FlowShape(cube, CHANNEL, viscosity=0.1, time=1.2, starts_in=0.05)
    lengths = [end - start for start, end in problem._stages]
    assert lengths[0] == pytest.approx(0.05) and problem._stages[-1][1] == pytest.approx(1.2)
    assert lengths == sorted(lengths) and all(after < 3.6 * before + 1e-9 for before, after in zip(lengths, lengths[1:]))


def test_pressure_is_left_out_only_next_to_the_edge_of_a_lid(tmp_path, monkeypatch):
    monkeypatch.setattr(moving_solid_flow, "_REFINED", 10**5)
    monkeypatch.setattr(MovingSolidFlow.reference, "__defaults__", (8, None, 2))
    places = np.stack(np.meshgrid(*[np.linspace(0, 1, 5)] * 3, indexing="ij"), -1).reshape(-1, 3)
    rows = []
    for x, y, z in places.tolist():
        outside = {x, y, z} & {0.0, 1.0}
        rows.append(f"{x},{y},{z}," + ("lid" if z == 1 and not {x, y} & {0.0, 1.0} else "walls" if outside else ""))
    file = tmp_path / "box.csv"
    file.write_text("x,y,z,group\n" + "\n".join(rows))
    problem = FlowShape(file, {"lid": {"velocity_x": 1}}, viscosity=0.1, time=0.5)
    spots, _, used, *_ = problem._reference()
    left_out = np.setdiff1d(used, problem._pressure_places)
    corners = left_out[left_out < 125]  # the points in the file; the others lie in the middle between two of them
    assert 0 < len(corners) and len(left_out) < len(used) / 2
    gaps = np.linalg.norm(spots[left_out][:, None] - spots[corners], axis=2).min(1)
    assert gaps.max() < 0.25

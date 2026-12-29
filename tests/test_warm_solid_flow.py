"""Warm fluid that rises by itself in a solid shape."""

from itertools import permutations

import numpy as np
import pytest
import torch

from easypinn import FlowShape, make_convection_template, mesh, moving_solid_flow, training, warm_solid_flow
from easypinn.moving_solid_flow import MovingSolidFlow
from easypinn.moving_solid_fluid import MovingSolidFluid
from easypinn.result import relative_error

HOT_LEFT = {"left": {"temperature": 1}, "right": {"temperature": 0}, "sides": {"insulated": True}}
AIR = {"viscosity": 0.71, "density": 1, "heat_capacity": 1, "conductivity": 1, "gravity": 10}  # the Rayleigh number is expansion * 10 / 0.71
QUICK = {"layers": 2, "neurons": 14, "points": 700, "newton_steps": 30}


@pytest.fixture(autouse=True)
def one_classical_answer(monkeypatch):
    monkeypatch.setattr(warm_solid_flow, "_REFINED", 0)
    monkeypatch.setattr(moving_solid_flow, "_REFINED", 0)
    monkeypatch.setattr(MovingSolidFlow.reference, "__defaults__", (8, None, 1))


@pytest.fixture
def cube(tmp_path):
    grid = np.stack(np.meshgrid(*[np.linspace(0, 1, 5)] * 3, indexing="ij"), -1).reshape(-1, 3)
    names = np.where(grid[:, 0] == 0, "left", np.where(grid[:, 0] == 1, "right", np.where(((grid == 0) | (grid == 1)).any(1), "sides", "")))
    file = tmp_path / "points.csv"
    file.write_text("\n".join(["x,y,z,group", *(",".join([*(f"{c:g}" for c in place), name]) for place, name in zip(grid, names))]))
    return file


@pytest.mark.parametrize("rayleigh, published, limit", [(1e3, 1.070, 0.01), (1e4, 2.054, 0.01)])
def test_classical_solver_against_the_published_heated_cube(rayleigh, published, limit):
    """How much more heat passes than at rest, from Tric, Labrosse and Betrouni (2000)."""
    line = 0.6 * (1 - np.cos(np.linspace(0, np.pi, 7))) / 2 + 0.4 * np.linspace(0, 1, 7)
    nodes = np.stack(np.meshgrid(line, line, line, indexing="ij"), -1).reshape(-1, 3)
    number, cells = np.arange(7**3).reshape(7, 7, 7), []
    for order in permutations(range(3)):  # six tetrahedra in each small box
        corner = np.zeros((4, 3), int)
        for k, axis in enumerate(order):
            corner[k + 1 :, axis] += 1
        cells.append(np.stack([number[a : a + 6, b : b + 6, c : c + 6].ravel() for a, b, c in corner.tolist()], 1))
    cells = np.concatenate(cells)
    pairs, middle = mesh.middles(cells, len(nodes))
    every = np.vstack([nodes, nodes[pairs].mean(1)])
    wall = np.flatnonzero(((every < 1e-9) | (every > 1 - 1e-9)).any(1))
    hot, cold = (np.flatnonzero(abs(every[:, 0] - end) < 1e-9) for end in (0, 1))
    given = np.concatenate([np.full(len(hot), 0.5), np.full(len(cold), -0.5)])
    speed = np.sqrt(0.71 * rayleigh)
    heat = {"spread": 1 / speed, "warm": np.concatenate([hot, cold]), "warm_at": lambda moment: given, "enters_at": lambda moment: 0.0,
            "initial": np.zeros(len(every)), "lift": 1.0, "rest": 0.0}
    fluid = MovingSolidFluid(nodes, cells, middle, len(every), 0.71 / speed, wall, lambda moment: np.zeros((len(wall), 3)), True, heat)
    velocity, _, warmth = fluid.march([20.0], lambda moment: 0.25, 0.05)
    through = speed * ((fluid._leads + fluid._carries(velocity[0])) @ warmth[0])[hot].sum()
    assert through == pytest.approx(published, rel=limit)


def test_flow_that_was_waited_for_is_the_end_of_the_flow_over_time(cube):
    steady = FlowShape(cube, HOT_LEFT, **AIR, expansion=400).reference()[0]
    moving = FlowShape(cube, HOT_LEFT, **AIR, expansion=400, time=1, initial=0.5).reference()[0]
    assert relative_error(moving[0][-1], steady[0][0]) < 0.01
    assert relative_error(moving[6][-1], steady[6][0]) < 0.01


@pytest.mark.parametrize("over_time", [False, True])
def test_network_finds_flow_and_temperature(cube, over_time):
    given = {"time": 0.1, "initial": 0.5} if over_time else {}
    problem = FlowShape(cube, HOT_LEFT, **AIR, expansion=100, **given)
    result = problem.solve("fast", quiet=True, **QUICK)
    assert set(result.errors) == {"velocity", "pressure", "temperature"}
    # So small a network is rough, above all in the pressure, but it must not get stuck.
    assert result.errors["velocity"] < 0.25 and result.errors["temperature"] < 0.15 and result.errors["pressure"] < 0.45
    assert all(name.startswith("flow") for name in result.history)


def test_units_do_not_matter(tmp_path, cube):
    """A cube of 2 cm with air, as in the example."""
    make_convection_template(tmp_path / "box", quiet=True, dimensions=3)
    problem = FlowShape(tmp_path / "box/points.csv", tmp_path / "box/conditions.csv", viscosity=1.8e-5, density=1.2, conductivity=0.026,
                        heat_capacity=1005, expansion=0.0032)
    velocity, pressure, *_ = problem._reference()
    assert problem.rayleigh == pytest.approx(23300, rel=0.05)
    above = np.argmin(np.linalg.norm(problem.geometry.nodes - [0.01, 0.01, 0.0175], axis=1))
    assert velocity[above, 2] > 5 * abs(velocity[above, :2]).max() and velocity[:, 2].max() < 0.2


def test_what_is_held_stays_the_same_during_a_step(monkeypatch):
    kept, now = {}, torch.ones(3)
    assert training.hold(kept, 0, now) is now  # outside of Newton's steps nothing is held
    monkeypatch.setattr(training._Held, "used", False)
    monkeypatch.setattr(training._Held, "step", object())
    assert torch.equal(training.hold(kept, 0, now), now)
    assert torch.equal(training.hold(kept, 0, 5 * now), now) and training._Held.used
    monkeypatch.setattr(training._Held, "step", object())
    assert torch.equal(training.hold(kept, 0, 5 * now), 5 * now)


def test_the_given_temperatures_help_the_network(cube):
    """The further input is -1 at the cold side and 1 at the hot one, and between them nearly the temperature at rest."""
    problem = FlowShape(cube, HOT_LEFT, **AIR, expansion=100)
    level = warm_solid_flow.heat_level(problem._warm, always=True)
    x = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    found = level.value(torch.stack([x, torch.full_like(x, 0.5), torch.full_like(x, 0.5)], 1))
    assert found.flatten().tolist() == pytest.approx([1, 0, -1], abs=0.15)

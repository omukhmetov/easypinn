"""Heat carried by a flow with a given velocity."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch
from test_solid import cube, save

from easypinn import EasyPinnError, Flux, PoissonShape, make_channel_template
from easypinn.result import relative_error


@pytest.fixture
def channel(tmp_path):
    make_channel_template(tmp_path)
    return tmp_path / "points.csv"


def layer(place, strength):
    """Exact answer of u'' = strength * u' with u(0)=0 and u(1)=1."""
    return np.expm1(strength * place) / np.expm1(strength)


def test_flow_against_exact_solution(channel):
    # velocity * density * heat_capacity / conductivity = 0.01 * 1000 * 4 / 20 = 2
    problem = PoissonShape(channel, {"inlet": 0, "outlet": 1, "walls": Flux(0)},
                           velocity=(0.01, 0), density=1000, heat_capacity=4, conductivity=20)
    result = problem.solve(quality="fast", quiet=True)
    x, y, reference = problem._reference()
    exact = layer(x / 4, 2 * 4)
    assert relative_error(reference, exact) < 0.01
    assert relative_error(result._evaluate(x, y), exact) < 0.01


def test_channel_heated_through_walls(channel):
    # Far from the inlet the temperature grows evenly along the channel.
    speed, rise = 10, 0.2
    shape = f"{1.5 * speed * rise}*(y^2/2-y^4/3)"
    problem = PoissonShape(channel, {"inlet": shape, "outlet": f"{rise}*x+{shape}", "walls": Flux(1)},
                           velocity=(f"{1.5 * speed}*(1-4*y^2)", 0))
    result = problem.solve(quality="fast", quiet=True)
    x, y, _ = problem._reference()
    exact = rise * x + 1.5 * speed * rise * (y**2 / 2 - y**4 / 3)
    assert relative_error(result._evaluate(x, y), exact) < 0.02


def test_flow_through_a_cube(tmp_path):
    points = save(tmp_path / "points.csv", ("x", "y", "z", "group"), cube())
    problem = PoissonShape(points, {"bottom": 0, "top": 1, "sides": Flux(0)}, velocity=(0, 0, 5))
    result = problem.solve(quality="fast", quiet=True)
    *place, reference = problem._reference()
    assert relative_error(reference, layer(place[2], 5)) < 0.02
    assert relative_error(result._evaluate(*place), layer(place[2], 5)) < 0.01


def test_cold_inlet_hot_walls_and_setting_the_weight(channel, tmp_path):
    problem = PoissonShape(channel, tmp_path / "conditions.csv", velocity=("5*(1-4*y^2)", 0))
    result = problem.solve(quality="fast", quiet=True, outline_weight=40)
    assert result.error < 0.05
    assert 20 < result.at(x=0.3, y=0) < result.at(x=2, y=0) < 100


def test_change_between_two_groups_is_known_exactly(channel, tmp_path):
    problem = PoissonShape(channel, tmp_path / "conditions.csv", velocity=("5*(1-4*y^2)", 0))
    x = torch.tensor([0, 0, 0.05, 0.1, 1.5], dtype=torch.float64)
    y = torch.tensor([-0.5, 0.2, -0.5, -0.5, -0.5], dtype=torch.float64)
    values = problem._sharp(x, y)[0]
    assert torch.allclose((values - values[0])[:2], torch.zeros(2, dtype=torch.float64), atol=1e-3)  # the inlet stays cold
    assert float(values[2] - values[0]) == pytest.approx(float(values[3] - values[0]) / 2, rel=1e-3)
    step = 1e-5
    inside = torch.tensor([0.04], dtype=torch.float64), torch.tensor([-0.46], dtype=torch.float64)
    slope = (problem._sharp(inside[0] + step, inside[1])[0] - problem._sharp(inside[0] - step, inside[1])[0]) / (2 * step)
    assert problem._sharp(*inside)[1][0].item() == pytest.approx(slope.item(), rel=1e-5)


def test_fast_flow_is_reported(channel, tmp_path):
    problem = PoissonShape(channel, tmp_path / "conditions.csv", velocity=("1500*(1-4*y^2)", 0))
    result = problem.solve(quality="fast", quiet=True)
    assert result.status == "bad" and "slower flow" in result.message()


@pytest.mark.parametrize("velocity", [5, "1-y^2", (1,), (1, 0, 0)])
def test_velocity_mistakes_are_explained(channel, velocity):
    with pytest.raises(EasyPinnError, match="velocity needs 2 parts"):
        PoissonShape(channel, {"inlet": 0, "outlet": 1, "walls": 0}, velocity=velocity)

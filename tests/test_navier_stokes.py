"""The flow itself: velocity and pressure, and the heat it carries."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from easypinn import EasyPinnError, FlowShape, Geometry, make_channel_template, make_flow_template, mesh
from easypinn.fluid import solve_flow

CHANNEL = {"inlet": {"speed": "1.5*(1-4*y^2)"}, "walls": {"wall": True}, "outlet": {"outlet": True}}


@pytest.fixture
def channel(tmp_path):
    make_channel_template(tmp_path)
    return tmp_path / "points.csv"


@pytest.fixture
def pipe(tmp_path):
    make_flow_template(tmp_path / "pipe")
    return tmp_path / "pipe"


def test_classical_solver_against_kovasznay_flow(channel):
    shape = Geometry(channel)
    reynolds = 20
    rate = reynolds / 2 - np.sqrt(reynolds**2 / 4 + 4 * np.pi**2)
    pairs, middle = mesh.middles(shape.cells, len(shape.nodes))
    places = np.vstack([shape.nodes, shape.nodes[pairs].mean(1)])
    x, y = places.T
    exact = np.stack([1 - np.exp(rate * x) * np.cos(2 * np.pi * y),
                      rate / 2 / np.pi * np.exp(rate * x) * np.sin(2 * np.pi * y)], axis=1)
    edge = {tuple(face) for face in shape.faces.tolist()}
    held = set(shape.faces.ravel().tolist())
    held |= {len(shape.nodes) + i for i, pair in enumerate(pairs.tolist()) if tuple(pair) in edge}
    velocity, pressure, reached = solve_flow(
        shape.nodes, shape.cells, middle, len(places), 1 / reynolds, 1, {i: exact[i] for i in held}, True
    )
    assert reached and np.abs(velocity - exact).max() < 2e-3
    wanted = (1 - np.exp(2 * rate * shape.nodes[:, 0])) / 2
    assert np.std(pressure - wanted) < 0.02 * np.std(wanted)


def test_channel_flow_against_exact_solution(channel):
    problem = FlowShape(channel, CHANNEL, viscosity=0.5, density=2)
    result = problem.solve(quality="fast", quiet=True)
    assert result.status == "good"
    # Mean speed 1 between walls 1 apart: the pressure falls by 12 * viscosity per length.
    found = result.at(x=1, y=0.2)
    assert found["velocity_x"] == pytest.approx(1.5 * (1 - 4 * 0.04), rel=0.01)
    assert found["velocity_y"] == pytest.approx(0, abs=0.01)
    assert found["pressure"] == pytest.approx(12 * 0.5 * 3, rel=0.02)
    assert "temperature" not in found


def test_answers_scale_with_units(channel):
    """The same flow in small units gives the same relative error."""
    tiny = {**CHANNEL, "inlet": {"speed": "1.5e-5*(1-4*y^2)"}}
    result = FlowShape(channel, tiny, viscosity=1e-3, density=1000).solve(quality="fast", quiet=True)
    assert result.status == "good"
    assert result.at(2, 0)["speed"] == pytest.approx(1.5e-5, rel=0.01)


def test_hot_pipe_from_files(pipe, tmp_path):
    problem = FlowShape(pipe / "points.csv", pipe / "conditions.csv", viscosity=0.1, conductivity=0.1)
    result = problem.solve(quality="fast", quiet=True, heat={"neurons": 28})
    assert set(result.errors) == {"velocity", "pressure", "temperature"}
    assert result.error == max(result.errors.values()) and result.errors["velocity"] < 0.12
    assert result.errors["temperature"] < 0.1
    before, after = result.at(0.4, 0.5), result.at(1.5, 0.5)
    assert before["temperature"] < after["temperature"]
    # Fluid cannot get lost inside: between two cuts the flow changes only by
    # what the network, being inexact, lets through the walls.
    def mean(values):
        return (values[1:] + values[:-1]).mean() / 2

    across, along = np.linspace(0, 1, 801), np.linspace(1.5, 3, 801)
    first, last = (mean(result._fields(np.full_like(across, x), across)["velocity_x"]) for x in (1.5, 3))
    low, high = (mean(result._fields(along, np.full_like(along, y))["velocity_y"]) * 1.5 for y in (0, 1))
    assert last - first == pytest.approx(low - high, abs=1e-4)
    result.plot(save=tmp_path / "both.png")
    result.plot(save=tmp_path / "pressure.png", what="pressure")
    result.save_csv(tmp_path / "answer.csv")
    header = (tmp_path / "answer.csv").read_text().splitlines()[0]
    assert header == "x,y,velocity_x,velocity_y,speed,pressure,temperature"
    with pytest.raises(EasyPinnError, match="outside the shape"):
        result.at(1, 0.5)
    with pytest.raises(EasyPinnError, match="You can draw"):
        result.plot(what="density")


def test_closed_box_with_sliding_lid(channel):
    boundary = {"walls": {"wall": True}, "inlet": {"velocity_y": "(1-4*y^2)^2"}, "outlet": {"wall": True}}
    problem = FlowShape(channel, boundary, viscosity=0.2)
    velocity, pressure, _, _ = problem._reference()
    assert np.isfinite(pressure).all() and np.abs(velocity[:, 0]).max() > 0.05
    result = problem.solve(quality="fast", quiet=True, lbfgs_steps=30, adam_steps=5)
    assert np.isfinite(result.error)


def test_corners_and_speed_direction(channel):
    problem = FlowShape(channel, {**CHANNEL, "inlet": {"speed": 1}}, viscosity=0.1)
    start = dict(zip(problem.geometry.faces[problem._held, 0].tolist(), problem._edge_values[0]))
    for node, value in start.items():
        x, y = problem.geometry.nodes[node]
        # The inlet pushes the fluid inward; in the corners it sticks to the walls.
        moving = x == 0 and abs(y) < 0.5
        assert value == pytest.approx([1.0 if moving else 0.0, 0.0])


def test_too_fast_flow_is_reported_before_or_after_training(channel):
    problem = FlowShape(channel, {**CHANNEL, "inlet": {"speed": 1}}, viscosity=1e-7)
    with pytest.raises(EasyPinnError, match="no steady flow"):
        problem.solve(quality="fast", quiet=True)


@pytest.mark.parametrize(
    "boundary, options, message",
    [
        (CHANNEL, {}, "viscosity"),
        ({"walls": {"wall": True}}, {"viscosity": 1}, "Nothing moves"),
        ({"inlet": {"speed": 1}}, {"viscosity": 1}, "type outlet"),
        ({"nowhere": {"speed": 1}}, {"viscosity": 1}, "no group"),
        ({"inlet": 5}, {"viscosity": 1}, "must look like"),
        ({"inlet": {"sped": 5}}, {"viscosity": 1}, "must look like"),
        ({**CHANNEL, "inlet": {"speed": 1, "wall": True}}, {"viscosity": 1}, "choose one"),
        ({**CHANNEL, "inlet": {"speed": 1, "temperature": 5}}, {"viscosity": 1, "conductivity": 1}, "condition for heat"),
        ({"inlet": {"speed": 1, "temperature": 5}, "walls": {"insulated": True}, "outlet": {"outlet": True}},
         {"viscosity": 1}, "conductivity is needed"),
    ],
)
def test_mistakes_are_explained(channel, boundary, options, message):
    with pytest.raises(EasyPinnError, match=message):
        FlowShape(channel, boundary, **options)


def test_mistakes_in_files_and_settings(channel, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("group,type,value\ninlet,sped,1\n")
    with pytest.raises(EasyPinnError, match="line 2: unknown type"):
        FlowShape(channel, bad, viscosity=1)
    problem = FlowShape(channel, CHANNEL, viscosity=1)
    with pytest.raises(EasyPinnError, match="Unknown setting"):
        problem.solve(neuron=5)
    with pytest.raises(EasyPinnError, match="heat must look like"):
        problem.solve(heat=5)


def test_solid_shapes_are_refused(tmp_path):
    from test_solid import cube, save

    points = save(tmp_path / "points.csv", ("x", "y", "z", "group"), cube())
    with pytest.raises(EasyPinnError, match="flat shapes"):
        FlowShape(points, {}, viscosity=1)

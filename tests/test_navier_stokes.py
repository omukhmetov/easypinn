"""The flow itself: velocity and pressure, and the heat it carries."""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from easypinn import EasyPinnError, FlowShape, Geometry, make_channel_template, make_flow_template, mesh
from easypinn.balance import Balance, Cells, Part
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
    velocity, pressure, reached, _ = solve_flow(
        shape.nodes, shape.cells, middle, len(places), 1 / reynolds, 1, {i: exact[i] for i in held}, True
    )
    used = np.unique(shape.cells)  # a point that almost touches the outline is in no cell
    assert reached == 1 and np.abs(velocity - exact)[used].max() < 2e-3
    wanted = (1 - np.exp(2 * rate * shape.nodes[used, 0])) / 2
    assert np.std(pressure[used] - wanted) < 0.02 * np.std(wanted)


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
    assert result.error == max(result.errors.values()) and result.errors["velocity"] < 0.03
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
    velocity, pressure, *_ = problem._reference()
    assert np.isfinite(pressure).all() and np.abs(velocity[:, 0]).max() > 0.05
    result = problem.solve(quality="fast", quiet=True)
    assert result.errors["velocity"] < 0.02


def test_each_optimizer_can_train_the_flow_alone(channel):
    problem = FlowShape(channel, CHANNEL, viscosity=0.5)
    small = {"layers": 1, "neurons": 8, "points": 60}
    for steps in ({"adam_steps": 5}, {"lbfgs_steps": 5}, {"newton_steps": 3}):
        only = {"adam_steps": 0, "lbfgs_steps": 0, "newton_steps": 0, **steps}
        assert np.isfinite(problem.solve("fast", quiet=True, **small, **only).error)
    with pytest.raises(EasyPinnError, match="cannot all be 0"):
        problem.solve(newton_steps=0)


def test_weights_of_the_parts_can_be_set(channel):
    problem = FlowShape(channel, {"inlet": {"speed": "1.5*(1-4*y^2)"}, "outlet": {"outlet": True}, "walls": {"wall": True}}, viscosity=1)
    few = {"quality": "fast", "quiet": True, "newton_steps": 2, "neurons": 8, "points": 100}
    plain = problem.solve(**few)
    same = problem.solve(**few, equation_weight=1, passes_weight=1, outlet_weight=1)
    assert same.errors == plain.errors
    for name in ("equation_weight", "passes_weight", "outlet_weight"):
        assert problem.solve(**few, **{name: 5}).errors != plain.errors


def test_copies_of_the_weights_give_the_same_answer():
    """Newton's steps see the same network, and the right slopes of every miss."""
    from easypinn.training import FLOW_QUALITY, Network, _Separate, _slopes

    torch.manual_seed(0)
    network = Network(replace(FLOW_QUALITY["fast"], layers=2, neurons=5), (1.0, 1.5), 2)
    torch.nn.init.normal_(network.layers[-1].weight)
    x, y = torch.rand(2, 8, dtype=torch.float64)
    for one, other in zip(network.with_second_derivatives(x, y), _Separate(network, 2).with_second_derivatives(x, y)):
        assert torch.allclose(one, other.to(one.dtype), atol=1e-5)

    def rows(net, share, piece):
        h, d = net.with_second_derivatives(x, y)
        return torch.stack([d[4, :, 0] * h[:, 1], d[3, :, 0]])

    part = Part(rows)
    (miss,), push, square = _slopes(network, [part], 1.0)
    parameters = list(network.parameters())
    now = part.misses(network, 1.0)
    assert miss == pytest.approx(float((now @ now).detach()))
    slopes = torch.cat([part.flatten(1) for part in torch.autograd.functional.jacobian(
        lambda *new: _with(network, new, rows), tuple(p.detach().clone() for p in parameters)
    )], 1)
    assert torch.allclose(push, slopes.T @ now, rtol=1e-4, atol=1e-4)
    assert torch.allclose(square, slopes.T @ slopes, rtol=1e-4, atol=1e-3)


def _with(network, weights, rows):
    from torch.func import functional_call

    class Asked(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = network

        def forward(self):
            return rows(self.network, 1.0, 0).reshape(-1)

    names = [f"network.{name}" for name, _ in network.named_parameters()]
    return functional_call(Asked(), dict(zip(names, weights)), ())


def test_balance_of_forces_is_zero_for_an_exact_flow(channel):
    """Between two walls the push of the pressure and the drag of the walls cancel in every cell."""
    shape = Geometry(channel)
    places = np.random.default_rng(0).uniform(shape.nodes.min(0), shape.nodes.max(0), (300, 2))
    cells = Cells(shape, places)
    assert cells.size.sum() == pytest.approx(mesh.measures(shape.nodes, shape.cells).sum(), rel=1e-6)
    x, y = torch.from_numpy(cells.places.T)

    def forces(right):
        def compute(network, share, piece):
            cut = slice(3 * balance.cuts[piece][0], 3 * (balance.cuts[piece][-1] + 1))
            press, drag = -right * 12 * x[cut], -12 * y[cut]
            return torch.stack([-press, drag, -press]).unflatten(1, (-1, 3)).mean(2)
        return compute

    sizes = []
    for right in (1.0, 1.1):
        balance = Balance(forces(right), "forces", cells, np.arange(cells.border), 1.0, 1.0, ((0, 1), (1, 2)))
        sizes.append(float(balance.misses(None, 1.0).norm()))
    assert sizes[0] < 1e-9 and sizes[1] > 0.01


def test_flow_around_a_cylinder_swings_as_known(tmp_path):
    """The benchmark of Schaefer and Turek: steady at Reynolds number 20, a period of 0.33 s at 100."""
    angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    rows = [(0.2 + 0.05 * np.cos(a), 0.2 + 0.05 * np.sin(a), "cylinder") for a in angles]
    along, up = np.linspace(0, 1.2, 61), np.linspace(0, 0.41, 21)
    rows += [(x, y, "walls") for x in along for y in (0, 0.41)]
    rows += [(x, y, name) for y in up[1:-1] for x, name in ((0, "in"), (1.2, "out"))]
    grid = np.random.default_rng(1).uniform((0, 0), (1.2, 0.41), (9000, 2))
    away = np.hypot(grid[:, 0] - 0.2, grid[:, 1] - 0.2)
    kept = []
    for place, distance in zip(grid, away):  # denser near the cylinder and behind it
        gap = 0.008 + 0.012 * min(1, max(0, distance - 0.05) / 0.3)
        if distance > 0.056 and 0.008 < place[1] < 0.402 and 0.01 < place[0] < 1.19:
            if not kept or np.min(np.hypot(*(np.array(kept) - place).T)) > gap:
                kept.append(place)
    file = tmp_path / "cylinder.csv"
    file.write_text("x,y,group\n" + "\n".join(f"{x},{y},{g}" for x, y, g in rows + [(*p, "") for p in kept]))

    def flow(speed):
        problem = FlowShape(file, {"in": {"speed": f"{speed}*4*y*(0.41-y)/0.41^2"}, "out": {"outlet": True}}, viscosity=1e-3)
        problem._reference()
        return problem._growth

    assert flow(0.3)[0] < 0
    problem = FlowShape(file, {"in": {"speed": "1.5*4*y*(0.41-y)/0.41^2"}, "out": {"outlet": True}}, viscosity=1e-3)
    problem._reference()
    growth, swing = problem._growth
    assert growth > 0
    assert 2 * np.pi / swing * problem._width / problem._speed == pytest.approx(0.33, rel=0.25)
    assert "swing from side to side" in " ".join(problem._notes())


@pytest.fixture(scope="module")
def warm_channel(tmp_path_factory):
    folder = tmp_path_factory.mktemp("warm")
    make_channel_template(folder)
    boundary = {"inlet": {"speed": "1.5*(1-4*y^2)", "temperature": 20}, "walls": {"temperature": 60},
                "outlet": {"outlet": True}}
    problem = FlowShape(folder / "points.csv", boundary, viscosity=0.5, conductivity=1)
    return problem.solve(quality="fast", quiet=True)


def test_vorticity_and_heat_flux_against_exact_values(warm_channel):
    y = np.linspace(-0.4, 0.4, 9)
    assert warm_channel._field("vorticity", np.full(9, 2.0), y) == pytest.approx(12 * y, abs=0.15)
    step = 1e-4
    found = [warm_channel.at(1 + a, 0.3 + b)["temperature"] for a, b in ((-step, 0), (step, 0), (0, -step), (0, step))]
    slope = np.hypot(found[1] - found[0], found[3] - found[2]) / 2 / step
    assert warm_channel._field("heat_flux", 1.0, 0.3) == pytest.approx(slope, rel=1e-3)


@pytest.mark.parametrize("options", [
    {}, {"view": "bands", "levels": 6, "colors": "turbo", "points": True}, {"view": "lines", "what": "vorticity", "units": True},
    {"view": "arrows"}, {"view": "streams"}, {"view": "line", "start": (0, 0), "end": (3, 0.2), "what": "velocity_y"},
    {"view": "line"}, {"view": "wall", "group": "walls", "what": "heat_flux", "low": -5, "high": 100},
])
def test_every_view_can_be_drawn(warm_channel, options):
    figure = warm_channel.plot(**options)
    assert figure.axes
    plt.close(figure)


def test_graph_shows_the_right_numbers(warm_channel):
    figure = warm_channel.plot(view="line", start=(1, -0.5), end=(1, 0.5), units=True)
    along, speed = figure.axes[0].lines[0].get_data()
    middle = np.isfinite(speed)
    assert speed[middle] == pytest.approx(1.5 * (1 - 4 * (along[middle] - 0.5) ** 2), abs=0.03)
    assert figure.axes[0].get_ylabel() == "speed, m/s"
    figure = warm_channel.plot(view="wall", what="pressure", group="walls")
    assert len(figure.axes[0].lines) == 2  # two walls that do not touch
    along, pressure = figure.axes[0].lines[0].get_data()
    assert abs(np.polyfit(along, pressure, 1)[0]) == pytest.approx(6, rel=0.05)
    plt.close("all")


@pytest.mark.parametrize("options, message", [
    ({"view": "movie"}, "unknown value"), ({"colors": "jet"}, "unknown value"), ({"levels": 1}, "whole number from 2"),
    ({"low": 5, "high": 1}, "low must be less"), ({"view": "line", "start": (0, 0), "end": (0, 0)}, "two different points"),
    ({"view": "line", "start": (0, 5), "end": (1, 5)}, "does not touch"), ({"view": "wall", "group": "roof"}, "no group"),
])
def test_mistakes_in_views_are_explained(warm_channel, options, message):
    with pytest.raises(EasyPinnError, match=message):
        warm_channel.plot(**options)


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

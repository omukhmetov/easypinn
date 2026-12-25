"""Flow through a solid shape, and the heat it carries."""

import matplotlib

matplotlib.use("Agg")

import csv

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from test_solid import cube, filled, save, wall

from easypinn import EasyPinnError, FlowShape, Geometry, make_flow_template, mesh, solid_flow
from easypinn.solid_fluid import solve_solid_flow, solve_solid_heat

PARABOLA = "16*y*(1-y)*z*(1-z)"
SMALL = {"layers": 2, "neurons": 16, "points": 400, "newton_steps": 12}


@pytest.fixture(autouse=True)
def one_classical_answer(monkeypatch):
    monkeypatch.setattr(solid_flow, "_REFINED", 0)  # the finer one takes a minute


def duct(step=1 / 6):
    """A square channel 1.5 x 1 x 1 along x, with an own group at each end."""
    inside = lambda p: 0 < p[1] < 1 and 0 < p[2] < 1
    rows = wall((0, 0, 0), (0, 1, 0), (0, 0, 1), step, "in", inside) + wall((1.5, 0, 0), (0, 1, 0), (0, 0, 1), step, "out", inside)
    for corner, along in (((0, 0, 0), (0, 1, 0)), ((0, 0, 1), (0, 1, 0)), ((0, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1))):
        rows += wall(corner, along, (1.5, 0, 0), step, "walls")
    return filled(rows, 250, 0, (1.5, 1, 1), lambda x, y, z: x > -1, 0.08)


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("shapes")
    make_flow_template(folder / "ball", dimensions=3, quiet=True)
    save(folder / "duct.csv", ("x", "y", "z", "group"), duct())
    save(folder / "cube.csv", ("x", "y", "z", "group"), cube())
    return folder


@pytest.fixture(scope="module")
def warm(shapes):
    """A small answer, for everything that does not ask for an exact one."""
    before, solid_flow._REFINED = solid_flow._REFINED, 0
    boundary = {"in": {"speed": PARABOLA, "temperature": 20}, "walls": {"temperature": 80}, "out": {"outlet": True}}
    result = FlowShape(shapes / "duct.csv", boundary, viscosity=0.1, conductivity=0.1).solve("fast", quiet=True, **SMALL)
    solid_flow._REFINED = before
    return result


def quadratic(shape):
    pairs, middle = mesh.middles(shape.cells, len(shape.nodes))
    places = np.vstack([shape.nodes, shape.nodes[pairs].mean(1)])
    outline = np.unique(shape.faces)
    on = np.isin(pairs, outline).all(1)
    middles = np.flatnonzero(on) + len(shape.nodes)
    # The ends of a side can lie on two faces of the cube and the side inside it.
    middles = middles[(np.abs(places[middles] - 0.5).max(1) > 0.5 - 1e-9)]
    return places, middle, np.concatenate([outline, middles])


def test_classical_flow_against_kovasznay(shapes):
    shape = Geometry(shapes / "cube.csv").without_slits()
    places, middle, held = quadratic(shape)
    reynolds = 20
    rate = reynolds / 2 - np.sqrt(reynolds**2 / 4 + 4 * np.pi**2)
    x, y, _ = places.T
    exact = np.stack([1 - np.exp(rate * x) * np.cos(2 * np.pi * y),
                      rate / (2 * np.pi) * np.exp(rate * x) * np.sin(2 * np.pi * y), 0 * x], 1)
    velocity, pressure, reached = solve_solid_flow(shape.nodes, shape.cells, middle, len(places), 1 / reynolds, 1, (held, exact[held]))
    assert reached == 1
    used = np.unique(np.concatenate([shape.cells, middle], 1))
    assert np.sqrt(((velocity - exact)[used] ** 2).sum(1).mean() / (exact[used] ** 2).sum(1).mean()) < 0.003
    known = -np.exp(2 * rate * shape.nodes[:, 0]) / 2
    inner = np.setdiff1d(np.unique(shape.cells), np.unique(shape.faces))
    miss = (pressure - known)[inner]
    assert miss.std() < 0.05 * known.std()


def test_classical_heat_is_exact_for_a_quadratic_answer(shapes):
    shape = Geometry(shapes / "cube.csv").without_slits()
    places, middle, held = quadratic(shape)
    x, y, z = places.T
    top = np.abs(shape.nodes[shape.faces][:, :, 2] - 1).max(1) < 1e-9
    faces = shape.faces[top]
    where = {tuple(np.round(place, 9)): i for i, place in enumerate(places)}
    sided = np.array([[*f, *(where[tuple(np.round((shape.nodes[f[i]] + shape.nodes[f[j]]) / 2, 9))] for i, j in ((0, 1), (0, 2), (1, 2)))]
                      for f in faces.tolist()])
    exact = x * y + 3 * z  # carried along (x, -y, 0): nothing appears anywhere
    given = [i for i in held.tolist() if z[i] < 1 - 1e-9 or min(x[i], y[i]) < 1e-9 or max(x[i], y[i]) > 1 - 1e-9]
    answer = solve_solid_heat(shape.nodes, shape.cells, middle, 5 * np.stack([x, -y, 0 * x], 1),
                              {i: exact[i] for i in given}, [(sided, np.full(len(sided), 3.0))])
    used = np.unique(np.concatenate([shape.cells, middle], 1))
    np.testing.assert_allclose(answer[used], exact[used], atol=1e-5)


def test_flow_and_heat_in_a_square_channel(warm):
    assert warm.errors["velocity"] < 0.12 and warm.errors["pressure"] < 0.15 and warm.errors["temperature"] < 0.12
    middle = warm.at(1.2, 0.5, 0.5)
    assert middle["velocity_x"] == pytest.approx(1, abs=0.15)
    assert abs(middle["velocity_y"]) + abs(middle["velocity_z"]) < 0.1
    # A long square channel loses 28.45 * viscosity * mean speed / width^2 of pressure per length.
    fall = warm.at(0.5, 0.5, 0.5)["pressure"] - warm.at(1, 0.5, 0.5)["pressure"]
    assert fall / 0.5 == pytest.approx(28.45 * 0.1 * 4 / 9, rel=0.2)


def test_answer_has_three_parts_of_the_velocity(warm, tmp_path):
    warm.save_csv(tmp_path / "answer.csv")
    with open(tmp_path / "answer.csv", encoding="utf-8-sig") as file:
        first = next(csv.reader(file))
    assert first == ["x", "y", "z", "velocity_x", "velocity_y", "velocity_z", "speed", "pressure", "temperature"]
    with pytest.raises(EasyPinnError, match="x, y, z"):
        warm.at(0.5, 0.5)


@pytest.mark.parametrize("options", [
    {}, {"what": "velocity_z", "x": 1}, {"what": "vorticity", "view": "bands", "z": 0.5}, {"what": "heat_flux", "view": "lines", "y": 0.5},
    {"view": "line", "start": (0, 0.5, 0.5), "end": (1.5, 0.5, 0.5), "what": "pressure"},
])
def test_views(warm, options, tmp_path):
    warm.plot(save=tmp_path / "picture.png", **options)
    plt.close("all")
    assert (tmp_path / "picture.png").stat().st_size > 5000


def test_extra_input_and_its_derivatives(shapes):
    """The potential of the ball: 1 on it, and derivatives that agree with those of torch."""
    problem = FlowShape(shapes / "ball" / "points.csv", shapes / "ball" / "conditions.csv", viscosity=1, conductivity=1)
    bodies = problem._inputs
    on = (problem.geometry.nodes[problem._close] - problem._origin) / problem._extent
    assert bodies.value(torch.tensor(on)).numpy() == pytest.approx(1, abs=0.05)
    place = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    value, slopes = bodies(place)
    np.testing.assert_allclose(value.detach().numpy(), bodies.value(place).detach().numpy())
    slope = torch.autograd.grad(bodies.value(place).sum(), place, create_graph=True)[0]
    np.testing.assert_allclose(slopes[:3, :, 0].T.detach().numpy(), slope.detach().numpy(), rtol=1e-6)
    bend = torch.autograd.grad(slope[:, 0].sum(), place)[0]
    np.testing.assert_allclose(slopes[3:6, :, 0].T.detach().numpy(), bend.numpy(), rtol=1e-6)


def test_network_moves_no_fluid_out_of_nothing(shapes):
    """The velocity is a curl, so its divergence is zero whatever the weights are."""
    problem = FlowShape(shapes / "duct.csv", {"in": {"speed": 1}, "out": {"outlet": True}}, viscosity=1)
    assert problem._inputs  # the derivatives must go through the further input as well
    network = solid_flow_network(problem)
    place = [torch.rand(6, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    velocity = problem._answer(network, *place)[:3]
    spread = sum(torch.autograd.grad(part.sum(), at, retain_graph=True)[0] for part, at in zip(velocity, place))
    assert spread.abs().max() < 1e-9 * max(part.abs().max() for part in velocity)


def solid_flow_network(problem):
    from easypinn.training import SOLID_FLOW_QUALITY, Network

    torch.manual_seed(0)
    network = Network(SOLID_FLOW_QUALITY["fast"], problem._waviness, 4)
    torch.nn.init.normal_(network.layers[-1].weight)
    network.more = problem._inputs
    return network


def test_all_fluid_that_enters_is_counted(shapes):
    problem = FlowShape(shapes / "duct.csv", {"in": {"speed": 2}, "out": {"outlet": True}}, viscosity=1)
    shape = problem._shape
    through = np.einsum("kei,ei->ke", problem._edge_values, shape.normals[problem._held])
    through = (problem._face_shares @ through) * mesh.face_sizes(shape.nodes, shape.faces[problem._held])
    # The fluid sticks to the rim, so a little less than 2 enters.
    assert 1.4 < -through.sum() < 2


@pytest.mark.parametrize("boundary, message", [
    ({"in": {"speed": 1}}, "outlet"),
    ({}, "Nothing moves"),
    ({"in": {"velocity_w": 1}}, "velocity_z"),
])
def test_mistakes_are_explained(shapes, boundary, message):
    with pytest.raises(EasyPinnError, match=message):
        FlowShape(shapes / "duct.csv", boundary, viscosity=1)


def test_flat_shape_has_no_velocity_z(tmp_path):
    make_flow_template(tmp_path, quiet=True)
    with pytest.raises(EasyPinnError, match="velocity_y"):
        FlowShape(tmp_path / "points.csv", {"inlet": {"velocity_z": 1}}, viscosity=1)


def test_classical_flow_is_found_around_a_ball_in_a_faster_flow(shapes):
    """Here the lighter way to solve the equations is not enough and the exact one takes over."""
    boundary = {"inlet": {"speed": PARABOLA}, "outlet": {"outlet": True}}
    problem = FlowShape(shapes / "ball" / "points.csv", boundary, viscosity=0.005)
    assert problem.reynolds > 100
    velocity, *_ = problem._reference()  # fails if there is no steady flow
    assert 0.9 < np.linalg.norm(velocity, axis=1).max() < 1.5
    assert any("swing" in note for note in problem._notes())

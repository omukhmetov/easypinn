"""Fluid that rises by itself where it is warm."""

import re

import numpy as np
import pytest
from pretend_card import pretend_card

from easypinn import EasyPinnError, FlowShape, Geometry, make_convection_template, make_flow_template, mesh
from easypinn.warm_flow import WarmFlow
from easypinn.warm_fluid import WarmFluid

INSULATED = {"insulated": True}
SIDES = {"left": {"temperature": 1}, "right": {"temperature": 0}, "bottom": INSULATED, "top": INSULATED}
FROM_BELOW = {"bottom": {"temperature": 1}, "top": {"temperature": 0}, "left": INSULATED, "right": INSULATED}
SHAFT = {"left": {"temperature": 1}, "right": {"temperature": 1}, "bottom": {"outlet": True, "temperature": 0}, "top": {"outlet": True}}


@pytest.fixture
def box(tmp_path):
    def make(parts=16, height=1):
        across, up = np.linspace(0, 1, parts + 1), np.linspace(0, height, height * parts + 1)
        rows = [(x, y, name) for x, name in ((0, "left"), (1, "right")) for y in up]
        rows += [(x, y, name) for y, name in ((0, "bottom"), (height, "top")) for x in across[1:-1]]
        rows += [(x, y, "") for x in across[1:-1] for y in up[1:-1]]
        file = tmp_path / f"box{parts}{height}.csv"
        file.write_text("x,y,group\n" + "\n".join(f"{x},{y},{name}" for x, y, name in rows))
        return file
    return make


def _problem(file, conditions, rayleigh, **more):
    """A fluid like air, in units in which its conductivity, density and heat capacity are 1."""
    return FlowShape(file, conditions, **{"viscosity": 0.71, "conductivity": 1, "expansion": rayleigh * 0.71 / 9.81} | more)


@pytest.mark.parametrize("rayleigh, published", [(1e3, 1.118), (1e4, 2.243), (1e5, 4.519)])
def test_classical_solver_against_the_published_heated_square(box, rayleigh, published):
    """Heat that crosses a square with one hot and one cold side: de Vahl Davis, 1983."""
    shape = Geometry(box(24))
    nodes, cells = shape.nodes, shape.cells
    pairs, middle = mesh.middles(cells, len(nodes))
    places = np.vstack([nodes, nodes[pairs].mean(1)])
    x, y = places.T
    edge = (np.minimum(x, 1 - x) < 1e-9) | (np.minimum(y, 1 - y) < 1e-9)
    hot, cold = np.flatnonzero(x < 1e-9), np.flatnonzero(x > 1 - 1e-9)
    solver = WarmFluid(nodes, cells, middle, len(places), 0.71, 1, 1, 1, (0, rayleigh * 0.71), 0.5,
                       dict.fromkeys(np.flatnonzero(edge).tolist(), (0, 0)),
                       dict.fromkeys(hot.tolist(), 1) | dict.fromkeys(cold.tolist(), 0), np.zeros(len(places)), True)
    answer, reached = solver.find(min(1, 1000 / rayleigh))
    assert reached == 1
    assert solver.heat_through(answer, hot) == pytest.approx(published, rel=0.005)
    assert solver.heat_through(answer, cold) == pytest.approx(-solver.heat_through(answer, hot), rel=1e-3)


@pytest.mark.parametrize("conditions, height, rayleigh, limit", [
    (SIDES, 1, 1e4, 0.02), (FROM_BELOW, 1, 1e4, 0.03), (SHAFT, 2, 1e3, 0.1),
], ids=["from the side", "from below", "open shaft"])
def test_network_finds_flow_and_temperature(box, conditions, height, rayleigh, limit):
    result = _problem(box(12, height), conditions, rayleigh).solve("fast", quiet=True, neurons=16, points=600)
    assert set(result.errors) == {"velocity", "pressure", "temperature"}
    assert result.error < limit
    found = result.at(0.1 if conditions is SIDES else 0.5, 0.5)
    if conditions is not FROM_BELOW:
        assert found["velocity_y"] > 1  # up along the hot side, and through the shaft
    assert result.at(0.2, 0.5)["speed"] > 1


def test_fluid_heated_from_below_starts_to_move(box):
    problem = _problem(box(12), FROM_BELOW, 1e4)
    velocity = problem._reference()[0]
    assert np.abs(velocity).max() > 10
    assert problem._growth[0] < 0  # and this flow stays
    problem = _problem(box(12), FROM_BELOW, 1e3)  # too weak: heat only spreads
    result = problem.solve("fast", quiet=True, neurons=12, points=300)
    assert np.abs(problem._reference()[0]).max() < 0.05
    assert result.error < 0.1  # compared with the speed that such heating could give, not with nothing
    assert "hardly moves" in problem._notes()[0]


def test_the_check_accepts_the_other_way_round(box):
    """The mirror image of a flow heated from below is right too, a wrong flow is not."""
    problem = _problem(box(12), FROM_BELOW, 1e4)
    problem._warm._torn = np.empty(0, int)
    reference = problem._reference()
    x, y = reference[2].T
    velocity, temperature = reference[0], problem._reference_temperature
    turn = [np.argmin(np.hypot(x - 1 + a, y - b)) for a, b in zip(x, y)]  # the place on the other side
    import torch

    def pretend(numbers):
        def look(places_x, places_y):
            near = [np.argmin(np.hypot(x - a, y - b)) for a, b in zip(places_x.tolist(), places_y.tolist())]
            return torch.tensor(np.asarray(numbers)[near])
        return look

    mirrored = [pretend(-velocity[turn, 0]), pretend(velocity[turn, 1]), pretend(np.zeros(len(x)))]
    problem._answer = lambda network, *place: [part(*place) for part in mirrored]
    problem._temperature = lambda network, *place: pretend(temperature[turn])(*place)
    other = problem._same_flow(object(), reference)
    assert problem._other_flow and "More than one" in problem._notes()[0]
    assert np.abs(other[0][:, 0] + velocity[turn, 0]).max() < 0.1 * np.abs(velocity).max()

    slow = [pretend(0.5 * velocity[:, 0]), pretend(0.5 * velocity[:, 1]), pretend(np.zeros(len(x)))]
    problem._answer = lambda network, *place: [part(*place) for part in slow]
    problem._temperature = lambda network, *place: pretend(temperature)(*place)
    problem._reference()
    assert problem._same_flow(object(), reference) is reference
    assert not problem._other_flow


def test_units_do_not_matter(tmp_path, box):
    """The same flow in meters and seconds, with the numbers of air, and in units where everything is about 1."""
    make_convection_template(tmp_path / "air", quiet=True)
    air = FlowShape(tmp_path / "air/points.csv", tmp_path / "air/conditions.csv", viscosity=1.8e-5, density=1.2,
                    conductivity=0.026, heat_capacity=1005, expansion=0.0032)
    assert isinstance(air, WarmFlow)
    spread = 0.026 / 1.2 / 1005
    assert air.rayleigh == pytest.approx(9.81 * 0.0032 * 30 * 0.02**3 / (1.5e-5 * spread), rel=1e-6)
    velocity = air._reference()[0]
    table = np.genfromtxt(tmp_path / "air/points.csv", delimiter=",", skip_header=1, dtype=str, encoding="utf-8-sig")
    file = tmp_path / "large.csv"
    file.write_text("x,y,group\n" + "\n".join(f"{50 * float(x)},{50 * float(y)},{name}" for x, y, name in table))
    prandtl = 1.5e-5 / spread
    plain = FlowShape(file, {"pipe": {"temperature": 1}, "box": {"temperature": 0}}, viscosity=prandtl, conductivity=1,
                      expansion=air.rayleigh * prandtl / 9.81)
    assert plain._reference()[0] * spread / 0.02 == pytest.approx(velocity, abs=1e-3 * np.abs(velocity).max())


@pytest.mark.parametrize("conditions, height", [(SIDES, 1), (SHAFT, 2)], ids=["closed", "open"])
def test_the_card_gives_the_answer_of_the_processor(box, conditions, height, monkeypatch):
    settings = {"quiet": True, "newton_steps": 6, "neurons": 8, "points": 150}
    file = box(8, height)
    usual = _problem(file, conditions, 1e3).solve("fast", **settings)
    with pretend_card(monkeypatch):
        result = _problem(file, conditions, 1e3).solve("fast", device="gpu", **settings)
    assert result.error == pytest.approx(usual.error, rel=1e-6)


def test_mistakes_are_explained(tmp_path, box):
    file = box(8)
    with pytest.raises(EasyPinnError, match="temperatures are needed"):
        _problem(file, {"left": {"velocity_y": 1}}, 1e3)
    open_shape = {"left": {"temperature": 1}, "right": {"flux": 1}, "bottom": {"outlet": True}, "top": {"outlet": True}}
    with pytest.raises(EasyPinnError, match="outside_temperature"):
        _problem(file, open_shape, 1e3)
    assert _problem(file, open_shape, 1e3, outside_temperature=0.25)._rest == 0.25
    with pytest.raises(EasyPinnError, match="one network"):
        _problem(file, SIDES, 1e3).solve("fast", heat={"neurons": 8})
    make_flow_template(tmp_path / "ball", dimensions=3, quiet=True)
    with pytest.raises(EasyPinnError, match="flat shapes"):
        FlowShape(tmp_path / "ball/points.csv", tmp_path / "ball/conditions.csv", viscosity=0.1, conductivity=0.1, expansion=0.01)


def test_the_user_learns_how_strongly_the_fluid_rises(box, capsys, tmp_path):
    problem = _problem(box(8), SIDES, 1e4)
    problem.check(tmp_path / "check.png")
    assert re.search(r"Rayleigh number: 1e\+04", capsys.readouterr().out)
    result = problem.solve("fast", newton_steps=3, neurons=8, points=100)
    assert "second network" not in capsys.readouterr().out
    result.plot(save=tmp_path / "a.png")
    result.plot_convergence(save=tmp_path / "b.png")
    result.save_csv(tmp_path / "answer.csv")
    assert "temperature" in (tmp_path / "answer.csv").read_text(encoding="utf-8-sig").splitlines()[0]

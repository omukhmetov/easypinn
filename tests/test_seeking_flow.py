"""A number found from temperatures that were measured in a flow."""

import numpy as np
import pytest

from easypinn import EasyPinnError, FlowShape, make_sensor_template
from easypinn.messages import fail
from easypinn.moving_flow import MovingFlow
from easypinn.seeking import Search

FLUID = {"viscosity": 0.05, "density": 1, "heat_capacity": 1}
HEATED = {"left": {"speed": "6*y*(1-y)", "temperature": 20}, "right": {"outlet": True},
          "bottom": {"temperature": 80}, "top": {"insulated": True}}
BOX = {"left": {"temperature": 60}, "right": {"temperature": 20}, "bottom": {"insulated": True}, "top": {"insulated": True}}
PLACES = [(0.6, 0.15), (0.9, 0.5), (0.7, 0.8), (0.3, 0.3)]
FEW = {"points": 400, "newton_steps": 6}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("flow")
    for name, sizes in (("channel", (1.5, 1)), ("box", (1, 1)), ("solid", (1.5, 1, 1))):
        steps = 4 if len(sizes) == 3 else 10
        axes = [np.linspace(0, size, round(size * steps) + 1) for size in sizes]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(sizes))
        lines = []
        for place in grid:
            x, y = place[:2]
            on_side = len(sizes) == 3 and place[2] in (0, 1)
            group = "bottom" if y == 0 else "top" if y == 1 else "side" if on_side else "left" if x == 0 else "right" if x == sizes[0] else ""
            lines.append(",".join([*(f"{c:g}" for c in place), group]))
        (folder / f"{name}.csv").write_text("\n".join(["x,y,z,group" if len(sizes) == 3 else "x,y,group", *lines]))
    return folder


def with_sensors(folder, name, conditions, truth, places=PLACES, moments=None, **given):
    """The problem with an unknown number, and sensors that feel exactly what the classical method says for the true one."""
    def look(values):
        times = moments or [None]
        rows = [(*place, *([] if moment is None else [moment])) for place in places for moment in times]
        lines = [",".join(f"{part:.10g}" for part in (*row, value)) for row, value in zip(rows, values)]
        head = [*"xyz"[:len(places[0])], *(["t"] if moments else []), "temperature"]
        (folder / "sensors.csv").write_text("\n".join([",".join(head), *lines]))
        return FlowShape(folder / f"{name}.csv", conditions, sensors=folder / "sensors.csv", **FLUID, **given)

    felt = look(np.linspace(20, 80, len(places) * len(moments or [None])))._classical(truth)
    return look(felt)


@pytest.mark.parametrize("name, given", [("channel", {}), ("box", {"expansion": 0.01, "gravity": 10.0})])
def test_classical_method_finds_the_conductivity(files, name, given):
    problem = with_sensors(files, name, HEATED if name == "channel" else BOX, np.log(0.04), conductivity="?", **given)
    value, margin, _ = problem._classical_search()
    assert np.exp(value) == pytest.approx(0.04, rel=2e-3)
    assert margin < 0.01


def test_classical_method_finds_a_flux_in_a_solid_channel(files):
    conditions = HEATED | {"bottom": {"flux": "?"}, "side": {"insulated": True}}
    problem = with_sensors(files, "solid", conditions, 5.0, [(*place, 0.4) for place in PLACES], conductivity=0.05)
    assert problem._classical_search()[0] == pytest.approx(5.0, rel=1e-3)
    assert "to be found" in problem._words["bottom"]


def test_classical_method_finds_the_conductivity_over_time(files, monkeypatch):
    monkeypatch.setattr(MovingFlow.reference, "__defaults__", (6, None, 1))  # large steps, for the sensors and the search alike
    problem = with_sensors(files, "channel", HEATED, np.log(0.04), moments=[0.3, 0.8], conductivity="?", time=0.8, initial=20)
    assert np.exp(problem._classical_search()[0]) == pytest.approx(0.04, rel=5e-3)


def test_network_finds_the_conductivity(files):
    problem = with_sensors(files, "channel", HEATED, np.log(0.04), conductivity="?")
    result = problem.solve("fast", quiet=True)
    assert result.found == pytest.approx(0.04, rel=0.02)
    assert result.classical == pytest.approx(0.04, rel=2e-3)
    assert result.error < 0.05
    assert "0.04" in result.message()
    assert list(result.history) == ["flow", "temperature@1", "temperature@2"]


def test_flow_is_found_only_once_over_time(files):
    problem = with_sensors(files, "channel", HEATED, np.log(0.04), moments=[0.8], conductivity="?", time=0.8, initial=20)
    problem._classical_search = lambda: (np.log(0.04), None, np.array([1.0, 1.0, 1.0, 1.0]))
    result = problem.solve("fast", quiet=True, **FEW, heat=FEW)
    stages = len(problem._stages)
    assert list(result.history) == list(problem._networks)
    assert sum(name.startswith("flow") for name in result.history) == stages
    assert sum(name.startswith("temperature") for name in result.history) == 2 * stages


def test_example_and_what_is_refused(files, tmp_path):
    make_sensor_template(tmp_path, quiet=True, flow=True)
    given = {"geometry": tmp_path / "points.csv", "boundary": tmp_path / "conditions.csv", **FLUID}
    assert np.exp(FlowShape(**given, conductivity="?", sensors=tmp_path / "sensors.csv")._classical_search()[0]) == pytest.approx(0.05, rel=0.05)
    for wrong in ({"conductivity": "?"}, {"conductivity": 0.05, "sensors": tmp_path / "sensors.csv"}):
        with pytest.raises(EasyPinnError):
            FlowShape(**given, **wrong)


def test_values_without_an_answer_are_passed_over():
    def ways(value):
        if value < 0:
            fail("never_settles", value="1e+07")
        return np.array([value, 2 * value])

    assert Search._miss(ways, -1, np.array([1, 2])) == np.inf and Search._miss(ways, 1, np.array([1, 2])) == 0

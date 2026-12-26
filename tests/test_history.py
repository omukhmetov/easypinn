"""The course of the training: what is recorded, when it stops, and the graph."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import easypinn
from easypinn import EasyPinnError, FlowShape, Heat1D, PoissonShape, make_flow_template, make_sensor_template
from easypinn.history import History


@pytest.fixture(autouse=True)
def clean():
    yield
    plt.close("all")
    easypinn.set_language("en")


def rod(**settings):
    return Heat1D(length=1, diffusivity=0.4, left=0, right=0, initial="sin(pi*x)", time=0.5).solve("fast", quiet=True, **settings)


@pytest.fixture(scope="module")
def channel(tmp_path_factory):
    folder = tmp_path_factory.mktemp("channel")
    make_flow_template(folder, quiet=True)
    return FlowShape(folder / "points.csv", folder / "conditions.csv", viscosity=0.1, density=1, conductivity=0.1, heat_capacity=1)


def small(channel, **settings):
    return channel.solve("fast", quiet=True, **{"neurons": 8, "layers": 1, "points": 200, "newton_steps": 12, "heat": {"newton_steps": 6}} | settings)


def test_every_step_is_recorded():
    history = rod(adam_steps=20, lbfgs_steps=30).history["temperature"]
    assert history.steps[:20] == list(range(20)) and history.stages[:20] == ["adam"] * 20
    assert set(history.stages[20:]) == {"lbfgs"}  # nothing is eased here, so there is no second stage
    assert np.allclose(history.loss, np.square(history.residuals["equation"]))
    late = history.loss[20:]
    assert late == sorted(late, reverse=True) and history.fell > 1


def test_conditions_and_sensors_have_their_own_residuals(tmp_path):
    make_sensor_template(tmp_path, quiet=True)
    problem = PoissonShape(tmp_path / "points.csv", tmp_path / "conditions.csv", conductivity="?", sensors=tmp_path / "sensors.csv")
    history = problem.solve("fast", quiet=True, adam_steps=10, lbfgs_steps=30, outline_weight=7, sensor_weight=5).history["temperature"]
    parts = history.residuals
    assert set(parts) == {"equation", "outline", "flux", "sensors"}
    assert list(dict.fromkeys(history.stages)) == ["adam", "lbfgs", "polish"]
    # The loss means the same at every stage, though the outline is eased at first.
    whole = sum((weight * np.array(parts[name])) ** 2 for name, weight in dict(equation=1, outline=7, flux=7, sensors=5).items())
    assert np.allclose(history.loss, whole)


def test_a_flow_has_two_histories(channel):
    result = small(channel)
    assert list(result.history) == ["flow", "temperature"]
    flow, heat = result.history.values()
    assert flow.steps == list(range(13)) and heat.steps == list(range(7))
    assert set(flow.residuals) == {"forces", "outline", "passes", "leaves"} and set(heat.residuals) == {"equation", "outline"}
    assert flow.stages[0] == "start" and flow.stages[-1] == "newton"


def test_training_stops_at_the_target():
    plain = rod(adam_steps=100, lbfgs_steps=100)
    assert plain.stops() == []
    target = plain.history["temperature"].loss[60] * 1.0001
    result = rod(adam_steps=100, lbfgs_steps=100, stop_loss=target)
    history = result.history["temperature"]
    assert history.reached and history.loss[-1] <= target < history.loss[-2] and history.steps[-1] <= 60
    assert "stopped at step" in result.stops()[0]
    missed = rod(adam_steps=5, lbfgs_steps=0, stop_residual=1e-9)
    assert not missed.history["temperature"].reached and len(missed.history["temperature"].steps) == 5
    assert "did not reach residual 1e-09" in missed.stops()[0]


def test_a_flow_does_not_stop_before_the_fluid_moves_fully(channel):
    result = small(channel, stop_loss=1e6, heat={"newton_steps": 6, "stop_loss": None})
    flow, heat = result.history.values()
    assert flow.reached and flow.stages.count("newton") == 1 and flow.stages[-1] == "newton"
    assert not heat.targets and heat.steps[-1] == 6
    assert len(result.stops()) == 1


@pytest.mark.parametrize("value", [0, -1, "small"])
def test_a_wrong_target_is_explained(value):
    with pytest.raises(EasyPinnError, match="stop_loss"):
        rod(stop_loss=value)


def test_still_falling():
    def after(losses):
        history = History()
        for step, loss in enumerate(losses):
            history.add(step, "newton", loss, {"equation": loss**0.5})
        return history.still_falling

    assert after(np.geomspace(1, 1e-6, 100)) is True
    assert after(np.geomspace(1, 1e-6, 50).tolist() + [1e-6] * 100) is False
    assert after([1, 0.5]) is None


def test_graph_and_table(channel, tmp_path):
    easypinn.set_language("ru")
    result = small(channel, stop_residual=1e-9)
    figure = result.plot_convergence(save=tmp_path / "graph.png")
    assert (tmp_path / "graph.png").stat().st_size > 10000 and len(figure.axes) == 4
    assert all(axes.get_yscale() == "log" for axes in figure.axes)
    assert [label.get_text() for label in figure.axes[1].get_legend().get_texts()] == ["баланс сил", "скорость на границе", "расход через границу", "выход"]
    result.save_convergence(tmp_path / "numbers.csv")
    lines = (tmp_path / "numbers.csv").read_text().splitlines()
    assert len(lines) == 1 + 13 + 7 and all(line.count(",") == lines[0].count(",") for line in lines)

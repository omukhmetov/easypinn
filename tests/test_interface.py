"""Messages, input checks and plots. Training is kept to a minimum here."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch

import easypinn
from easypinn import EasyPinnError, Heat1D, Poisson2D
from easypinn.training import ACTIVATIONS, QUALITY, Settings


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setitem(QUALITY, "fast", Settings(layers=1, neurons=8, points=64, adam_steps=5, lbfgs_steps=5))
    yield
    easypinn.set_language("en")


def heat(**changes):
    values = dict(length=1, diffusivity=0.4, left=0, right=0, initial="sin(pi*x)", time=0.5)
    return Heat1D(**{**values, **changes})


@pytest.mark.parametrize("make, words", [
    (lambda: heat(diffusivity=-0.4), "diffusivity must be greater than zero, you passed -0.4"),
    (lambda: heat(length="long"), "length must be a number"),
    (lambda: heat(initial="sin(pi*x"), "cannot understand"),
    (lambda: heat(initial="sin(pi*z)"), 'unknown name "z"'),
    (lambda: heat(initial="__import__('os')"), "unknown name"),
    (lambda: heat(initial="1/x"), "infinite or undefined"),
    (lambda: heat(initial=lambda x: np.sin(x.tolist(), foo=1)), "did not work"),
    (lambda: Poisson2D(width=1, height=1, source=1), "Give either edges"),
    (lambda: Poisson2D(width=1, height=1, source=1, edges=0, left=1), "Give either edges"),
    (lambda: heat().solve(quality="best"), "quality must be"),
    (lambda: heat().solve(neuron=5), "Unknown setting neuron. You can set: layers, neurons"),
    (lambda: heat().solve(layers=0), "layers must be a whole number, at least 1"),
    (lambda: heat().solve(points=10.5), "points must be a whole number"),
    (lambda: heat().solve(activation="relu"), "You can use: tanh, sin, swish"),
    (lambda: heat().solve(outline_weight=5), "Unknown setting outline_weight"),
    (lambda: heat().solve(learning_rate=0), "learning_rate must be greater than zero"),
    (lambda: heat().solve(adam_steps=0, lbfgs_steps=0), "cannot both be 0"),
    (lambda: Poisson2D(width=1, height=1, source=1, edges=0, conductivity=0), "conductivity must be greater"),
])
def test_mistakes_are_explained(make, words):
    with pytest.raises(EasyPinnError, match=words.replace("(", r"\(")):
        make()


def test_russian_messages():
    easypinn.set_language("ru")
    with pytest.raises(EasyPinnError, match="нужно число больше нуля, вы передали -0.4"):
        heat(diffusivity=-0.4)


def test_poor_result_is_reported(capsys):
    result = heat(initial="1-abs(2*x-1)").solve(quality="fast")
    assert result.status == "bad"
    assert "Do not draw conclusions" in capsys.readouterr().out
    assert "NOT ACCURATE" in result.plot().axes[0].get_title()


def test_ends_and_start_are_exact_before_training_matters():
    result = heat(left="1+t", right=3, initial="1+2*x+sin(pi*x)").solve(quality="fast", quiet=True)
    assert result.at(x=0, t=0.3) == pytest.approx(1.3)
    assert result.at(x=1, t=0.3) == pytest.approx(3)
    assert result.at(x=0.5, t=0) == pytest.approx(3)
    plate = Poisson2D(width=2, height=1, source="x*y", left="y", right=5, bottom=0, top="1+x").solve(quality="fast", quiet=True)
    assert plate.at(x=0, y=0.4) == pytest.approx(0.4)
    assert plate.at(x=2, y=0.4) == pytest.approx(5)
    assert plate.at(x=0.7, y=0) == pytest.approx(0)
    assert plate.at(x=0.7, y=1) == pytest.approx(1.7)


def test_same_seed_same_answer_and_user_random_state_untouched():
    torch.manual_seed(1)
    expected = torch.rand(1)
    torch.manual_seed(1)
    first = heat().solve(quality="fast", quiet=True).at(0.3, 0.2)
    assert torch.equal(torch.rand(1), expected)
    assert heat().solve(quality="fast", quiet=True).at(0.3, 0.2) == first


def test_outside_point_is_refused():
    with pytest.raises(EasyPinnError, match="outside the problem"):
        heat().solve(quality="fast", quiet=True).at(x=2, t=0.1)


def test_plots_are_saved(tmp_path):
    result = heat().solve(quality="fast", quiet=True)
    result.plot(save=tmp_path / "rod.png")
    result.animate(save=tmp_path / "rod.gif")
    Poisson2D(width=1, height=1, source=1, edges=0).solve(quality="fast", quiet=True).plot(save=tmp_path / "plate.png")
    assert all((tmp_path / name).stat().st_size > 1000 for name in ("rod.png", "rod.gif", "plate.png"))


def test_constant_problem():
    assert heat(left=20, right=20, initial=20).solve(quality="fast", quiet=True).at(0.5, 0.2) == pytest.approx(20)


def test_network_can_be_set_by_hand(capsys):
    heat().solve(quality="fast", layers=2, neurons=11, points=50, adam_steps=3, lbfgs_steps=0, learning_rate=0.01, activation="sin")
    assert "2 layers of 11 neurons (sin), 50 points, Adam 3 steps, L-BFGS 0 steps" in capsys.readouterr().out


@pytest.mark.parametrize("name", ACTIVATIONS)
def test_activation_derivatives(name):
    h = torch.linspace(-3, 3, 41, dtype=torch.float64, requires_grad=True)
    value, slope, bend, turn = ACTIVATIONS[name](h)
    first = torch.autograd.grad(value.sum(), h, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), h, create_graph=True)[0]
    third = torch.autograd.grad(second.sum(), h)[0]
    assert torch.allclose(first, slope) and torch.allclose(second, bend) and torch.allclose(third, turn)

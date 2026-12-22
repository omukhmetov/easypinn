"""Messages, input checks and plots. Training is kept to a minimum here."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch

import easypinn
from easypinn import EasyPinnError, Heat1D, Poisson2D, Wave1D
from easypinn.training import QUALITY, Settings


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setitem(QUALITY, "fast", Settings(width=8, depth=1, points=64, adam=5, lbfgs=5))
    yield
    easypinn.set_language("en")


def heat(**changes):
    values = dict(length=1, diffusivity=0.4, left=0, right=0, initial="sin(pi*x)", time=0.5)
    return Heat1D(**{**values, **changes})


def wave(**changes):
    values = dict(length=1, speed=1, left=0, right=0, initial="sin(pi*x)", time=2)
    return Wave1D(**{**values, **changes})


@pytest.mark.parametrize("make, words", [
    (lambda: heat(diffusivity=-0.4), "diffusivity must be greater than zero, you passed -0.4"),
    (lambda: heat(length="long"), "length must be a number"),
    (lambda: heat(initial="sin(pi*x"), "cannot understand"),
    (lambda: heat(initial="sin(pi*z)"), 'unknown name "z"'),
    (lambda: heat(initial="__import__('os')"), "unknown name"),
    (lambda: heat(initial="1/x"), "infinite or undefined"),
    (lambda: heat(initial=lambda x: np.sin(x.tolist(), foo=1)), "did not work"),
    (lambda: wave(initial="cos(pi*x)"), "does not match the left end"),
    (lambda: wave(initial_velocity=1), "does not match the left end"),
    (lambda: Poisson2D(width=1, height=1, source=1), "Give either edges"),
    (lambda: Poisson2D(width=1, height=1, source=1, edges=0, left=1), "Give either edges"),
    (lambda: heat().solve(quality="best"), "quality must be"),
])
def test_mistakes_are_explained(make, words):
    with pytest.raises(EasyPinnError, match=words.replace("(", r"\(")):
        make()


def test_russian_messages():
    easypinn.set_language("ru")
    with pytest.raises(EasyPinnError, match="нужно число больше нуля, вы передали -0.4"):
        heat(diffusivity=-0.4)


def test_poor_result_is_reported(capsys):
    result = wave(initial="sin(5*pi*x)").solve(quality="fast")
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
    result = wave().solve(quality="fast", quiet=True)
    result.plot(save=tmp_path / "wave.png")
    result.animate(save=tmp_path / "wave.gif")
    Poisson2D(width=1, height=1, source=1, edges=0).solve(quality="fast", quiet=True).plot(save=tmp_path / "plate.png")
    assert all((tmp_path / name).stat().st_size > 1000 for name in ("wave.png", "wave.gif", "plate.png"))


def test_constant_problem():
    assert heat(left=20, right=20, initial=20).solve(quality="fast", quiet=True).at(0.5, 0.2) == pytest.approx(20)

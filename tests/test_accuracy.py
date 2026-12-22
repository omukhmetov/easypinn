"""The library's answers against exact solutions known from textbooks.

The fast setting is used to keep the suite short.
"""

import math

import numpy as np
import pytest

from easypinn import Heat1D, Poisson2D, Wave1D
from easypinn.result import relative_error


def check(result, first, second, exact, limit=0.01):
    values = result._evaluate(first, second)
    assert relative_error(values, exact) < limit
    # The verdict shown to the user must agree with the truth.
    assert result.status == "good"


def heat_grid(length, time):
    return np.linspace(0, length, 51)[None, :], np.linspace(time / 20, time, 20)[:, None]


def test_cooling_rod():
    result = Heat1D(length=1, diffusivity=0.4, left=0, right=0, initial="sin(pi*x)", time=0.5).solve(quality="fast", quiet=True)
    x, t = heat_grid(1, 0.5)
    check(result, x, t, np.sin(np.pi * x) * np.exp(-0.4 * np.pi**2 * t))
    assert result.at(x=0.5, t=0.5) == pytest.approx(0.1389, abs=0.002)


def test_suddenly_heated_end_in_real_units():
    # A 10 cm steel rod at 20 degrees, one end put to 100: a jump at t = 0.
    L, D, T = 0.1, 1.2e-5, 200
    result = Heat1D(length=L, diffusivity=D, left=100, right=20, initial=20, time=T).solve(quality="fast", quiet=True)
    x, t = heat_grid(L, T)
    exact = 100 - 80 * x / L - sum(
        160 / (n * math.pi) * np.sin(n * np.pi * x / L) * np.exp(-D * (n * np.pi / L) ** 2 * t)
        for n in range(1, 200)
    )
    check(result, x, t, exact)


def test_string_full_period():
    result = Wave1D(length=1, speed=1, left=0, right=0, initial="sin(pi*x)", initial_velocity=0, time=2).solve(quality="fast", quiet=True)
    x, t = heat_grid(1, 2)
    check(result, x, t, np.sin(np.pi * x) * np.cos(np.pi * t))


def test_struck_string_two_tones():
    result = Wave1D(length=2, speed=3, left=0, right=0, initial="0.5*sin(pi*x)",
                    initial_velocity="sin(pi*x/2)", time=1).solve(quality="fast", quiet=True)
    x, t = heat_grid(2, 1)
    exact = 0.5 * np.sin(np.pi * x) * np.cos(3 * np.pi * t) + np.sin(np.pi * x / 2) * np.sin(1.5 * np.pi * t) / (1.5 * np.pi)
    check(result, x, t, exact)


def plate_grid(width, height):
    return np.linspace(0, width, 41)[None, 1:-1], np.linspace(0, height, 41)[1:-1, None]


def test_uniformly_heated_plate():
    result = Poisson2D(width=1, height=1, source=1, edges=0).solve(quality="fast", quiet=True)
    x, y = plate_grid(1, 1)
    exact = sum(
        16 / (math.pi**4 * m * n * (m**2 + n**2)) * np.sin(m * np.pi * x) * np.sin(n * np.pi * y)
        for m in range(1, 80, 2) for n in range(1, 80, 2)
    )
    check(result, x, y, exact)
    assert result.at(x=0.5, y=0.5) == pytest.approx(0.07367, abs=0.0005)


def test_plate_with_one_hot_edge():
    # Values jump at two corners.
    result = Poisson2D(width=2, height=1, source=0, left=0, right=0, bottom=0, top=100).solve(quality="fast", quiet=True)
    x, y = plate_grid(2, 1)
    exact = sum(
        400 / (n * math.pi) * np.sin(n * np.pi * x / 2)
        * (np.exp(n * np.pi * (y - 1) / 2) - np.exp(-n * np.pi * (y + 1) / 2)) / (1 - np.exp(-n * np.pi))
        for n in range(1, 800, 2)
    )
    check(result, x, y, exact)


def heat(**changes):
    values = dict(length=1, diffusivity=0.4, left=0, right=0, initial="sin(pi*x)", time=0.5)
    return Heat1D(**{**values, **changes})


def wave(**changes):
    values = dict(length=1, speed=1, left=0, right=0, initial="sin(pi*x)", time=2)
    return Wave1D(**{**values, **changes})


@pytest.mark.parametrize("problem", [
    heat(left=1, time=20),
    heat(left="sin(2*pi*t)", time=2),
    Poisson2D(width=5, height=1, source="sin(pi*x)", edges=0),
    Poisson2D(width=1, height=1, source="x*y", left="y", right=5, bottom=0, top="1+x"),
], ids=["long time", "moving end", "long plate", "mixed edges"])
def test_harder_problems_agree_with_classical_solver(problem):
    assert problem.solve(quality="fast", quiet=True).error < 0.01


@pytest.mark.parametrize("problem", [
    heat(initial="1-abs(2*x-1)"),
    wave(initial="1-abs(2*x-1)"),
    wave(initial="sin(5*pi*x)"),
    wave(time=10),
], ids=["pointed profile", "plucked string", "fifth tone", "many periods"])
def test_known_limits_are_reported_not_hidden(problem):
    # If training improves and one of these passes, move it to the list above.
    assert problem.solve(quality="fast", quiet=True).status == "bad"

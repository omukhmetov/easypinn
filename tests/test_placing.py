"""Where the training points inside a shape go."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from easypinn import EasyPinnError, FlowShape, PoissonShape, make_flow_template, make_template
from easypinn.placing import Placing
from easypinn.training import sample

ZONE = ((0.2, 0.8), (0.1, 0.4))


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pipe")
    make_flow_template(folder, quiet=True)
    return FlowShape(folder / "points.csv", folder / "conditions.csv", viscosity=0.1, density=1,
                     conductivity=0.1, heat_capacity=1)


def spread(problem, count=4000, seed=0, **how):
    return Placing(problem.geometry, **how).spread(*sample(count, 2, seed))


def near_pipe(places):
    return (np.hypot(places[:, 0] - 1, places[:, 1] - 0.5) < 0.28).mean()


def in_zone(places):
    return np.all([(places[:, i] >= low) & (places[:, i] <= high) for i, (low, high) in enumerate(ZONE)], axis=0).mean()


@pytest.mark.parametrize("how", [{}, {"follow": 0.5}, {"layout": "even"}, {"layout": "grid"}, {"layout": "walls"},
                                 {"zone": ZONE}, {"layout": "grid", "zone": ZONE}])
def test_all_points_lie_inside(pipe, how):
    places = spread(pipe, **how)
    assert abs(len(places) - 4000) <= 0.05 * 4000
    assert np.hypot(places[:, 0] - 1, places[:, 1] - 0.5).min() > 0.17
    assert places.min() >= -1e-9 and places[:, 0].max() <= 4 + 1e-9 and places[:, 1].max() <= 1 + 1e-9


def test_even_is_even(pipe):
    places = spread(pipe, layout="even")
    assert (places[:, 0] > 2).mean() == pytest.approx(2 / (4 - np.pi * 0.18**2), abs=0.03)


def test_walls_and_one_wall(pipe):
    even, walls, pipe_only = (near_pipe(spread(pipe, **how)) for how in
                              ({"layout": "even"}, {"layout": "walls"}, {"layout": "walls", "near": "pipe"}))
    assert even < walls < pipe_only


@pytest.mark.parametrize("layout", ["auto", "grid"])
def test_zone_gets_its_share(pipe, layout):
    assert in_zone(spread(pipe, layout=layout, zone=ZONE)) == pytest.approx(0.3, abs=0.04)
    assert in_zone(spread(pipe, layout=layout, zone=ZONE, zone_share=0.6)) == pytest.approx(0.6, abs=0.04)


def test_grid_has_rows_and_moves(pipe):
    first, second = (spread(pipe, layout="grid", seed=seed) for seed in (0, 1))
    assert len(np.unique(first[:, 1].round(9))) < 100
    assert not np.isclose(first[0], second[0]).all()


@pytest.mark.parametrize("how, message", [
    ({"layout": "stars"}, "stars"),
    ({"near": "pipe"}, "near"),
    ({"layout": "walls", "near": "moon"}, "moon"),
    ({"zone_share": 0.5}, "zone"),
    ({"zone": ZONE, "zone_share": 1.5}, "1.5"),
    ({"zone": (0, 1)}, "zone"),
    ({"zone": ((1, 0), (0, 1))}, "zone"),
    ({"zone": ((9, 10), (0, 1))}, "zone"),
    ({"layout": "grid", "zone": ((9, 10), (0, 1))}, "zone"),
])
def test_mistakes(pipe, how, message):
    with pytest.raises(EasyPinnError, match=message):
        spread(pipe, **how)


def test_settings_reach_both_networks(pipe, tmp_path):
    small = {"layers": 2, "neurons": 8, "points": 150, "newton_steps": 3, "quiet": True}
    heat = {"adam_steps": 5, "lbfgs_steps": 5}
    usual = pipe.solve("fast", heat=heat, **small)
    grid = pipe.solve("fast", heat=heat, layout="grid", zone=ZONE, **small)
    assert usual.error != grid.error
    pipe.show_points(save=tmp_path / "points.png", layout="walls", near="pipe", points=500)
    assert (tmp_path / "points.png").stat().st_size > 5000


def test_solid_still_accurate_with_a_grid(tmp_path):
    make_template(tmp_path, dimensions=2, quiet=True)
    problem = PoissonShape(tmp_path / "points.csv", tmp_path / "conditions.csv", source=0, conductivity=50)
    assert problem.solve("fast", layout="grid", quiet=True).error < 0.03

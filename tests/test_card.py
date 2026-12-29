"""Training on a graphics card, tried on a pretended one, and the choice between it and the processor."""

import re

import pytest
import torch
from pretend_card import CARD, pretend_card

from easypinn import EasyPinnError, FlowShape, PoissonShape, make_channel_template, make_flow_template, make_sensor_template, make_template
from easypinn import compare


def _solid(folder):
    make_template(folder, dimensions=2, quiet=True)
    return lambda: PoissonShape(folder / "points.csv", folder / "conditions.csv", conductivity=50)


def _carried(folder):
    make_channel_template(folder, quiet=True)
    return lambda: PoissonShape(folder / "points.csv", folder / "conditions.csv", velocity=("5*(1-4*y^2)", 0))


def _flow(folder):
    make_flow_template(folder, quiet=True)
    return lambda: FlowShape(folder / "points.csv", folder / "conditions.csv", viscosity=0.1, conductivity=0.1)


def _solid_flow(folder):
    make_flow_template(folder, dimensions=3, quiet=True)
    return lambda: FlowShape(folder / "points.csv", folder / "conditions.csv", viscosity=0.05, conductivity=0.05)


def _sensors_in_a_flow(folder):
    make_sensor_template(folder, quiet=True, flow=True)
    return lambda: FlowShape(folder / "points.csv", folder / "conditions.csv", viscosity=0.05, conductivity="?", sensors=folder / "sensors.csv")


def _moving_solid_flow(folder):
    make_flow_template(folder, dimensions=3, quiet=True)
    return lambda: FlowShape(folder / "points.csv", folder / "conditions.csv", viscosity=0.05, conductivity=0.05, time=0.3, initial=20)


@pytest.mark.parametrize("prepare, more", [
    (_solid, {}), (_carried, {}), (_flow, {}), (_flow, {"adam_steps": 5, "lbfgs_steps": 5}), (_solid_flow, {"newton_steps": 3}),
    (_sensors_in_a_flow, {"newton_steps": 4}), (_moving_solid_flow, {"newton_steps": 2, "points": 300}),
], ids=["solid", "carried", "flow", "all optimizers", "solid flow", "sensors in a flow", "moving solid flow"])
def test_the_card_gives_the_answer_of_the_processor(prepare, more, tmp_path, monkeypatch):
    monkeypatch.setattr("easypinn.moving_solid_flow.MovingSolidFlow.reference.__defaults__", (4, None, 1))
    make = prepare(tmp_path)
    settings = {"quiet": True, "newton_steps": 7, "neurons": 8, "points": 150} | more
    usual = make().solve("fast", **settings)
    with pretend_card(monkeypatch):
        result = make().solve("fast", device="gpu", **settings)
    assert result.error == pytest.approx(usual.error, rel=1e-6)


def test_the_pretended_card_notices_a_mix_up(monkeypatch):
    with pretend_card(monkeypatch), CARD:
        there = torch.ones(2, 2)
        with pytest.raises(RuntimeError, match="same device"):
            there + torch.ones(2, 2, device="cpu")
        with pytest.raises(TypeError):
            there.numpy()


def test_without_a_card_the_user_learns_what_to_do(tmp_path, monkeypatch):
    make = _solid(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", None)
    with pytest.raises(EasyPinnError, match="start.py --gpu"):
        make().solve("fast", device="gpu")
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    with pytest.raises(EasyPinnError, match="driver"):
        make().solve("fast", device="gpu")
    with pytest.raises(EasyPinnError, match='"gpu"'):
        make().solve("fast", device="cuda:1")


def test_the_comparison(monkeypatch, capsys):
    # A flat flow here, which is quicker.
    monkeypatch.setattr(compare, "make_flow_template", lambda folder, dimensions, quiet: make_flow_template(folder, quiet=quiet))
    with pretend_card(monkeypatch):
        compare.main(["--quality", "fast", "--steps", "3"])
    told = capsys.readouterr().out
    assert "times as fast" in told
    # The card takes more cells together, so the sums are rounded a little differently.
    apart = re.findall(r"differ in \w+ by ([\d.]+)%", told)
    assert len(apart) == 3 and max(map(float, apart)) < 0.1

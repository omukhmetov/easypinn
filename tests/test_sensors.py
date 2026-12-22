"""Unknown conductivity or flux, found from measured temperatures."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from easypinn import EasyPinnError, Flux, PoissonShape, make_channel_template, make_sensor_template, make_template, mesh

SIDES = {"left": 20, "right": 20, "front": Flux(0), "back": Flux(0)}


@pytest.fixture
def plate(tmp_path):
    make_template(tmp_path, dimensions=2)
    return tmp_path


def measure(problem, file, count=10, noise=0.0, seed=1):
    """Temperatures a classical solver gives for the true value, with some noise."""
    problem._reference()
    shape, random = problem.geometry, np.random.default_rng(seed)
    inside = np.setdiff1d(np.arange(len(shape.points)), shape._outline)
    places = shape.points[random.choice(inside, count, replace=False)]
    values = mesh.interpolate(*problem._finest, places)
    values = values + noise * np.ptp(values) * random.standard_normal(count)
    np.savetxt(file, np.column_stack([places, values]), delimiter=",", comments="",
               header=",".join([*shape.axes, "temperature"]))
    return file


@pytest.mark.parametrize("true", [0.02, 400])
def test_conductivity_of_any_size(plate, true):
    boundary = {**SIDES, "hole": Flux(500)}
    sensors = measure(PoissonShape(plate / "points.csv", boundary, conductivity=true), plate / "s.csv")
    problem = PoissonShape(plate / "points.csv", boundary, conductivity="?", sensors=sensors)
    result = problem.solve(quality="fast", quiet=True)
    assert result.classical == pytest.approx(true, rel=0.01)
    assert result.found == pytest.approx(true, rel=0.03)


def test_flux_with_noisy_sensors(plate):
    boundary = {**SIDES, "hole": Flux(-300)}  # heat leaves here
    true = PoissonShape(plate / "points.csv", boundary, conductivity=2, source=100)
    sensors = measure(true, plate / "s.csv", noise=0.03)
    boundary["hole"] = Flux("?")
    result = PoissonShape(plate / "points.csv", boundary, conductivity=2, source=100, sensors=sensors).solve("fast", quiet=True)
    assert result.found == pytest.approx(-300, rel=0.06)
    assert 0 < result.margin < 40 and abs(result.classical + 300) < 1.5 * result.margin
    assert "heat flux through hole" in result.message()


def test_conductivity_of_a_flowing_fluid(tmp_path):
    make_channel_template(tmp_path)
    given = {"velocity": ("4*(1-4*y^2)", 0)}
    boundary = {"inlet": 20, "walls": 100, "outlet": Flux(0)}
    sensors = measure(PoissonShape(tmp_path / "points.csv", boundary, conductivity=0.6, **given), tmp_path / "s.csv")
    result = PoissonShape(tmp_path / "points.csv", boundary, conductivity="?", sensors=sensors, **given).solve("fast", quiet=True)
    assert result.found == pytest.approx(0.6, rel=0.03)


def test_solid_from_files(tmp_path):
    make_template(tmp_path)
    (tmp_path / "true.csv").write_text("group,type,value\nhole,flux,500\nleft,temperature,20\nright,temperature,20\n"
                                       "front,insulated,\nback,insulated,\ntop,insulated,\nbottom,insulated,\n")
    sensors = measure(PoissonShape(tmp_path / "points.csv", tmp_path / "true.csv", conductivity=16), tmp_path / "s.csv")
    (tmp_path / "ask.csv").write_text((tmp_path / "true.csv").read_text().replace("500", "?"))
    problem = PoissonShape(tmp_path / "points.csv", tmp_path / "ask.csv", conductivity=16, sensors=sensors)
    assert problem.solve("fast", quiet=True).found == pytest.approx(500, rel=0.05)


def test_template_and_few_sensors(tmp_path):
    make_sensor_template(tmp_path)
    files = tmp_path / "points.csv", tmp_path / "conditions.csv"
    lines = (tmp_path / "sensors.csv").read_text(encoding="utf-8-sig").splitlines()
    (tmp_path / "two.csv").write_text("\n".join(lines[:3]))
    problem = PoissonShape(*files, conductivity="?", sensors=tmp_path / "two.csv")
    result = problem.solve("fast", quiet=True, adam_steps=5, lbfgs_steps=5, sensor_weight=10)
    assert result.margin is None and "too few sensors" in result.message()


def test_mistakes_are_explained(plate):
    points, sensors = plate / "points.csv", plate / "s.csv"
    sensors.write_text("x,y,temperature\n0.3,0.5,40\n1.5,0.5,30\n")
    flux = {**SIDES, "hole": Flux(500)}

    def wrong(message, boundary=flux, **options):
        with pytest.raises(EasyPinnError, match=message):
            PoissonShape(points, boundary, **options)

    wrong("measured temperatures are needed", conductivity="?")
    wrong("nothing is unknown", conductivity=5, sensors=sensors)
    wrong("Only one value", {**SIDES, "hole": Flux("?")}, conductivity="?", sensors=sensors)
    wrong("cannot be found here", {**SIDES, "hole": 100}, conductivity="?", sensors=sensors)
    (plate / "bad.csv").write_text("group,type,value\nhole,temperature,?\n")
    wrong("works only for a flux", plate / "bad.csv", conductivity=1, sensors=sensors)
    sensors.write_text("x,y,temperature\n0.3,0.5,40\n0.8,0.5,30\n")
    wrong("line 3: the sensor .* is outside", conductivity="?", sensors=sensors)
    sensors.write_text("x,y,temperature\n")
    wrong("no measurements", conductivity="?", sensors=sensors)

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


OVER_TIME = {"density": 7800, "heat_capacity": 480, "time": 3600, "initial": 20}


def _record(problem, file, noise=0.0, places=((1.2, 0.5), (0.3, 0.2), (1.7, 0.8))):
    """What sensors would show at three moments of each stage, by the classical method."""
    shares = np.arange(1, 4) / 3
    moments = np.concatenate([start + (end - start) * shares for start, end in problem._stages])
    nodes, cells, found = problem._march(shares)
    lines, random = ["x,y,t,temperature"], np.random.default_rng(2)
    for place in places:
        for moment, value in zip(moments, mesh.interpolate(nodes, cells, found.T, np.array([place]))[0]):
            lines.append(f"{place[0]},{place[1]},{moment},{value + noise * random.standard_normal()}")
    file.write_text("\n".join(lines))
    return file


def test_conductivity_over_time(tmp_path):
    make_sensor_template(tmp_path, over_time=True, quiet=True)
    # Temperatures alone on the outline are enough here: how fast the plate heats up tells the conductivity.
    problem = PoissonShape(tmp_path / "points.csv", tmp_path / "conditions.csv", conductivity="?", sensors=tmp_path / "sensors.csv", **OVER_TIME)
    result = problem.solve("fast", quiet=True)
    assert result.found == pytest.approx(50, rel=0.03) and result.classical == pytest.approx(50, rel=0.02)
    assert 0 < result.margin < 2 and result.error < 0.05
    assert "thermal conductivity" in result.message() and list(result.history) == ["temperature@1", "temperature@2"]
    assert result.at(1.2, 0.5, t=1800) == pytest.approx(result.moment(1800).at(1.2, 0.5))


def test_flux_over_time_while_the_outline_changes(plate, tmp_path):
    boundary = {**SIDES, "hole": {0: 100, 1800: 20}, "front": Flux(8000)}
    true = PoissonShape(plate / "points.csv", boundary, conductivity=50, **OVER_TIME)
    sensors = _record(true, tmp_path / "s.csv", noise=0.2)
    boundary["front"] = Flux("?")
    result = PoissonShape(plate / "points.csv", boundary, conductivity=50, sensors=sensors, **OVER_TIME)
    result = result.solve("fast", quiet=True, points=800, newton_steps=20, moments=8)
    assert result.found == pytest.approx(8000, rel=0.05) and abs(result.classical - 8000) < 2 * result.margin
    assert len(result.history) == 4  # two stages, each of them twice


def test_sensors_over_time_and_what_does_not_fit(plate, tmp_path):
    points, file = plate / "points.csv", tmp_path / "s.csv"
    boundary = {**SIDES, "hole": 100}
    file.write_text("x,y,t,temperature\n1.2,0.5,4000,30")
    with pytest.raises(EasyPinnError, match="4000"):
        PoissonShape(points, boundary, conductivity="?", sensors=file, **OVER_TIME)
    file.write_text("x,y,t,temperature\n1.2,0.5,400,30")
    with pytest.raises(EasyPinnError, match="column t"):
        PoissonShape(points, boundary | {"hole": Flux(5)}, conductivity="?", sensors=file)
    with pytest.raises(EasyPinnError, match="nothing is unknown"):
        PoissonShape(points, boundary, conductivity=50, sensors=file, **OVER_TIME)
    with pytest.raises(EasyPinnError, match="sensors"):
        PoissonShape(points, boundary, conductivity="?", **OVER_TIME)

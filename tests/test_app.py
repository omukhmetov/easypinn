"""The page without code: its server, called the way the page calls it."""

import http.client
import json
import math
import threading
import time
from urllib.parse import urlencode

import numpy as np
import pytest

from easypinn import set_language
from easypinn.app import EXAMPLES, make_server


class Page:
    def __init__(self, server):
        self.server, self.key = server, server.key

    def ask(self, method, path, given=None, body=None, key=None, host=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=60)
        key = self.key if key is None else key
        headers = {"X-Easypinn-Key": key} | ({"Host": host} if host else {})
        if isinstance(body, dict):
            body = json.dumps(body)
        connection.request(method, f"{path}?{urlencode({'key': key, 'language': 'en', **(given or {})})}", body, headers)
        reply = connection.getresponse()
        content = reply.read()
        connection.close()
        return reply.status, content

    def get(self, path, **given):
        status, content = self.ask("GET", path, given)
        assert status == 200, content
        return content

    def post(self, path, body=None, status=200, **given):
        found, content = self.ask("POST", path, given, body)
        assert found == status, content
        return json.loads(content)

    def order(self, example_of, task=None, **changes):
        example, task = self.post("/example", task=example_of), task or example_of
        rows = [{"group": group, "type": kind, "value": value}
                for group, kinds in example["conditions"].items() for kind, value in kinds.items()]
        small = {"layers": "2", "neurons": "8", "points": "100", "adam_steps": "5", "lbfgs_steps": "10"}
        if task == "flow":
            small["newton_steps"] = "3"
        return example, {"shape": example["shape"], "task": task, "fields": example["fields"], "conditions": rows,
                         "heat": True, "quality": "fast", "settings": small, **changes}

    def finish(self, job):
        for _ in range(600):
            report = json.loads(self.get("/report", job=job))
            if report["state"] != "running":
                return report
            time.sleep(0.1)
        raise AssertionError("the calculation did not end")


@pytest.fixture
def page(tmp_path):
    server = make_server(tmp_path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Page(server)
    server.shutdown()
    server.server_close()
    set_language("en")


@pytest.mark.parametrize("task", EXAMPLES)
def test_example_from_start_to_answer(page, task):
    example, order = page.order(task)
    assert page.get("/shape.png", shape=example["shape"]).startswith(b"\x89PNG")
    job = page.post("/solve", order)["job"]
    report = page.finish(job)
    assert report["state"] == "done" and report["status"] in ("good", "approximate", "bad")
    assert report["networks"] == report["network"] == (2 if task == "flow" else 1)
    assert page.get("/result.png", job=job).startswith(b"\x89PNG")
    for view in ("bands", "line") if len(example["axes"]) == 3 else ("streams", "wall"):
        ends = {f"{end}_{axis}": example[side][n] for end, side in (("start", "low"), ("end", "middle"))
                for n, axis in enumerate(example["axes"])}
        assert page.get("/result.png", job=job, view=view, colors="turbo", low="", levels="", **ends).startswith(b"\x89PNG")
    if len(example["axes"]) == 3:
        model = json.loads(page.get("/solid", job=job, what="temperature", axis="z", value=example["middle"][2]))
        assert len(model["nodes"]) == len(model["values"]) and "°C" in model["label"] and len(model["cut"]) == 70
        assert np.max(model["faces"]) == len(model["nodes"]) - 1
    header = page.get("/answer.csv", job=job).decode().splitlines()[0]
    assert header.startswith("x,y")
    place = dict(zip(example["axes"], map(str, example["middle"])))
    assert "temperature" in page.post("/value", place, job=job)["values"]


@pytest.mark.parametrize("task", ["solid", "flow"])
def test_the_page_can_draw_the_training_while_it_runs(page, task):
    _, order = page.order(task)
    job, rows = page.post("/solve", order)["job"], []
    while True:
        report = json.loads(page.get("/report", job=job, since=len(rows)))
        rows += report["curves"]
        if report["state"] != "running":
            break
        time.sleep(0.05)
    assert report["state"] == "done"
    assert rows == json.loads(page.get("/report", job=job))["curves"]  # nothing twice, nothing lost
    names = ["flow", "temperature"] if task == "flow" else ["temperature"]
    assert [part["name"] for part in report["training"]] == names
    assert {row[0] for row in rows} == set(range(len(names)))
    for number in range(len(names)):
        steps = [row[1] for row in rows if row[0] == number]
        assert steps == sorted(set(steps))
    assert page.get("/convergence.png", job=job).startswith(b"\x89PNG")
    table = page.get("/convergence.csv", job=job).decode().splitlines()
    assert table[0].startswith("network,step,stage,loss,residual_") and len(table) == len(rows) + 1


def test_training_stops_at_the_loss_chosen_on_the_page(page):
    _, order = page.order("flow")
    order["settings"] |= {"stop": "loss", "stop_value": "1000000"}
    order["heat_settings"] = {"stop": "steps"}
    report = page.finish(page.post("/solve", order)["job"])
    assert [part["reached"] for part in report["training"]] == [True, False]
    assert report["training"][1]["targets"] == {}
    assert sum("training stopped at step" in note for note in report["notes"]) == 1
    order["settings"]["stop_value"] = ""
    assert page.ask("POST", "/solve", {}, json.dumps(order).encode())[0] == 400


def test_settings_reach_the_networks(page):
    _, order = page.order("flow", heat_settings={"neurons": "9", "activation": "sin"}, seed="3")
    page.finish(page.post("/solve", order)["job"])
    options = page.server.workshop._job._options
    assert options["neurons"] == 8 and options["newton_steps"] == 3 and options["seed"] == 3
    assert options["heat"] == {"neurons": 9, "activation": "sin"}


def test_uploads_with_decimal_commas(page):
    points = page.get("/example", task="carried", file="points.csv").decode("utf-8-sig")
    excel = points.replace(",", ";").replace(".", ",").encode("cp1251")
    shape = page.post("/points", excel, name="C:\\мои\\точки.csv")
    assert shape["name"] == "точки.csv" and {g["name"] for g in shape["groups"]} == {"inlet", "outlet", "walls"}
    found = page.post("/conditions", "group;type;value\ninlet;inlet;20,5\nwalls;flux;2*x\noutlet;outlet;\n".encode(),
                      shape=shape["shape"], task="carried")
    assert found["conditions"] == {"inlet": {"temperature": "20.5"}, "walls": {"flux": "2*x"}, "outlet": {"insulated": ""}}


def test_stop_and_only_one_at_a_time(page):
    _, order = page.order("solid", settings={"lbfgs_steps": "50000"}, quality="high")
    job = page.post("/solve", order)["job"]
    assert "still running" in page.post("/solve", order, status=400)["problem"]
    page.post("/stop", job=job)
    assert page.finish(job)["state"] == "stopped"


@pytest.mark.parametrize("task, change, message", [
    ("solid", {"fields": {"conductivity": "steel"}}, 'conductivity: "steel" is not a number'),
    ("solid", {"settings": {"layers": "2.5"}}, "whole number"),
    ("solid", {"conditions": []}, "has no condition"),
    ("flow", {"fields": {"viscosity": "0", "density": "1", "conductivity": "1", "heat_capacity": "1"}}, "greater than zero"),
    ("flow", {"shape": "gone"}, "Load the points file again"),
])
def test_mistakes_are_explained(page, task, change, message):
    """Those in the settings too: they are found when the training begins."""
    _, order = page.order(task, **change)
    status, content = page.ask("POST", "/solve", body=order)
    problem = json.loads(content)["problem"] if status == 400 else page.finish(json.loads(content)["job"])["message"]
    assert message in problem


def test_other_sites_cannot_use_the_server(page):
    assert page.server.server_address[0] == "127.0.0.1"
    assert page.ask("GET", "/", host="evil.example")[0] == 403
    assert page.ask("GET", "/report", key="wrong")[0] == 403
    assert page.ask("POST", "/example", {"task": "solid"}, key="wrong")[0] == 403
    assert page.ask("POST", "/example", {"task": "solid"}, host="evil.example")[0] == 403
    assert page.ask("GET", "/../app.py")[0] == 404


def test_unknown_conductivity_on_the_page(page):
    example, order = page.order("sensors", task="solid")
    assert example["fields"]["conductivity"] == "?" and example["measured"]["count"] == 12
    order |= {"sensors": example["measured"]["sensors"], "settings": {"lbfgs_steps": "500", "sensor_weight": "25"}}
    report = page.finish(page.post("/solve", order)["job"])
    assert report["state"] == "done", report
    assert report["found"]["name"] == "thermal conductivity" and report["found"]["kind"] == "conductivity"
    assert report["found"]["classical"] == pytest.approx(50, rel=0.05)
    assert "needed" in page.post("/solve", order | {"sensors": None}, status=400)["problem"]
    assert b"temperature" in page.get("/example", task="sensors", file="sensors.csv")


def test_training_points_are_shown_and_used(page):
    example, order = page.order("solid")
    placing = {"layout": "walls", "near": "hole", "zone": [["0,5", "1"], ["0", "0.5"], ["0", "0.5"]], "share": "40"}
    asked = {"shape": example["shape"], "task": "solid", "quality": "fast", "count": "300"}
    for given in ({}, placing):
        assert page.get("/places.png", **asked, placing=json.dumps(given)).startswith(b"\x89PNG")
    wrong = json.dumps({"layout": "even", "zone": [["1", "0"]] * 3})
    status, content = page.ask("GET", "/places.png", asked | {"placing": wrong})
    assert status == 400 and "zone" in content.decode()
    assert page.finish(page.post("/solve", order | {"placing": placing})["job"])["state"] == "done"


@pytest.mark.parametrize("kind", ["convection", "solid_convection"])
def test_rising_fluid_on_the_page(page, kind, monkeypatch):
    monkeypatch.setattr("easypinn.warm_solid_flow._REFINED", 0)
    example, order = page.order(kind, "flow", rises=True)
    assert example["rises"] and float(example["fields"]["expansion"]) > 0
    begun = page.post("/solve", order)
    assert begun["rayleigh"] == pytest.approx(23297, rel=0.05) and "reynolds" not in begun
    report = page.finish(begun["job"])
    assert report["state"] == "done", report["message"]
    assert report["networks"] == 1 and set(report["errors"]) == {"velocity", "pressure", "temperature"}
    assert page.get("/convergence.png", job=begun["job"]).startswith(b"\x89PNG")
    next(line for line in order["conditions"] if line["group"] in ("pipe", "ball")).update(type="outlet", value="")
    order["fields"] |= {"outside_temperature": "21,5"}
    assert page.server.workshop._problem(order)._rest == 21.5


def test_heating_over_time_on_the_page(page):
    example, order = page.order("heating", "solid", timed=True)
    assert example["timed"] and not page.post("/example", task="solid")["timed"]
    order["settings"] |= {"moments": "4", "newton_steps": "3"}
    assert page.server.workshop._problem(order).time == 3600
    job = page.post("/solve", order)["job"]
    report = page.finish(job)
    assert report["state"] == "done", report["message"]
    assert report["time"] == 3600
    for given in ({"view": "map", "t": "60"}, {"view": "over_time", "x": "0,3", "y": "0.5"}, {"view": "arrows", "t": "3600"}):
        assert page.get("/result.png", job=job, **given).startswith(b"\x89PNG")
    assert page.get("/film.gif", job=job, view="map").startswith(b"GIF")
    place = {"x": "0.3", "y": "0.5"}
    assert page.post("/value", {**place, "t": "0"}, job=job)["values"] == {"temperature": pytest.approx(20)}
    assert page.post("/value", {**place, "until": "1000"}, job=job) == {"until": None}
    assert page.get("/answer.csv", job=job).startswith(b"x,y,t,u")
    # In a steady state the same fields are not looked at.
    assert not page.server.workshop._problem(order | {"timed": False}).time_dependent


def test_heat_in_a_flow_over_time_on_the_page(page):
    example, order = page.order("carried_heating", "carried", timed=True)
    assert example["timed"]
    order["settings"] |= {"moments": "4", "newton_steps": "3"}
    walls = next(row for row in order["conditions"] if row["group"] == "walls")
    walls["value"] = "100; 300: 20"
    begun = page.post("/solve", order)
    assert begun["networks"] == ["temperature@1", "temperature@2"]
    report = page.finish(begun["job"])
    assert report["state"] == "done", report["message"]
    assert report["time"] == 600 and [part["name"] for part in report["training"]] == begun["networks"]
    assert page.get("/convergence.png", job=begun["job"]).startswith(b"\x89PNG")


def test_solid_flow_on_the_page(page, monkeypatch):
    monkeypatch.setattr("easypinn.solid_flow._REFINED", 0)  # one classical answer is enough here
    example, order = page.order("solid_flow", task="flow")
    assert example["axes"] == ["x", "y", "z"]
    places = page.get("/places.png", shape=example["shape"], task="flow", quality="fast", count="200")
    assert places.startswith(b"\x89PNG")
    begun = page.post("/solve", order)
    assert 5 < begun["reynolds"] < 20
    report = page.finish(begun["job"])
    assert report["state"] == "done" and set(report["errors"]) == {"velocity", "pressure", "temperature"}
    model = json.loads(page.get("/solid", job=begun["job"], what="velocity_z", axis="y", value="0.5"))
    assert len(model["nodes"]) == len(model["values"]) and "m/s" in model["label"]
    values = page.post("/value", {"x": "1.5", "y": "0.5", "z": "0.5"}, job=begun["job"])["values"]
    assert set(values) >= {"velocity_x", "velocity_y", "velocity_z", "speed", "pressure", "temperature"}


@pytest.mark.parametrize("kind", ["moving_flow", "moving_solid_flow", "moving_convection", "moving_solid_convection"])
def test_flow_over_time_on_the_page(page, kind, monkeypatch):
    # A rough classical answer is enough here.
    monkeypatch.setattr("easypinn.moving_flow.MovingFlow.reference.__defaults__", (4, None, 2))
    monkeypatch.setattr("easypinn.moving_solid_flow.MovingSolidFlow.reference.__defaults__", (4, None, 1))
    monkeypatch.setattr("easypinn.warm_solid_flow._REFINED", 0)
    example, order = page.order(kind, "flow", timed=True, rises=kind.endswith("convection"))
    assert example["timed"] and example["rises"] == order["rises"]
    places = page.get("/places.png", shape=example["shape"], task="flow", quality="fast", timed="1")
    assert places.startswith(b"\x89PNG")
    order["fields"] |= {"time": "0.2" if kind.endswith("convection") else "0.5", "starts_in": "0,1"}
    order["settings"] |= {"newton_steps": "2", "moments": "2", "points": "200"}
    begun = page.post("/solve", order)
    job, report = begun["job"], page.finish(begun["job"])
    assert report["state"] == "done", report["message"]
    assert set(report["errors"]) == {"velocity", "pressure", "temperature"}
    assert begun["networks"] == [part["name"] for part in report["training"]]
    assert ("temperature@1" in begun["networks"]) == (not kind.endswith("convection"))
    assert any("0.1 s" in note for note in report["notes"])
    corner = {"moving_flow": {"x": "3.5", "y": "0,5"}, "moving_solid_flow": {"x": "1.5", "y": "0,5", "z": "0.4"},
              "moving_convection": {"x": "0.002", "y": "0.002"}, "moving_solid_convection": {"x": "0.002", "y": "0.01", "z": "0.01"}}[kind]
    for given in ({"view": "map", "t": "0.1"}, {"view": "over_time", "what": "pressure", **corner}, {"view": "bands" if "z" in corner else "arrows", "t": "0.2"}):
        assert page.get("/result.png", job=job, **given).startswith(b"\x89PNG")
    assert page.get("/film.gif", job=job, view="map", what="speed").startswith(b"GIF")
    values = page.post("/value", {**corner, "t": "0"}, job=job)["values"]
    assert values["speed"] == pytest.approx(0, abs=1e-9) and values["temperature"] == pytest.approx(20)
    assert page.post("/value", {**corner, "until": "1000", "what": "speed"}, job=job) == {"until": None}
    assert page.get("/answer.csv", job=job).startswith(b"x,y,z,t,velocity_x" if "z" in corner else b"x,y,t,velocity_x")
    assert not page.server.workshop._problem(order | {"timed": False}).time_dependent


def test_unknown_from_sensors_over_time_on_the_page(page):
    example, order = page.order("timed_sensors", "solid", timed=True)
    assert example["timed"] and example["measured"]["last"] == 3600 and example["measured"]["count"] == 32
    order |= {"sensors": example["measured"]["sensors"]}
    order["settings"] |= {"moments": "4", "newton_steps": "4"}
    begun = page.post("/solve", order)
    report = page.finish(begun["job"])
    assert report["state"] == "done", report["message"]
    assert begun["networks"] == ["temperature@1", "temperature@2"] == [part["name"] for part in report["training"]]
    assert report["found"]["kind"] == "conductivity" and report["found"]["classical"] == pytest.approx(50, rel=0.03)
    assert page.get("/result.png", job=begun["job"], view="map", t="600").startswith(b"\x89PNG")
    assert b",t,temperature" in page.get("/example", task="timed_sensors", file="sensors.csv")
    assert "time" in page.post("/solve", order | {"timed": False}, status=400)["problem"]


@pytest.mark.parametrize("name, timed", [("flow_sensors", False), ("moving_flow_sensors", True)])
def test_unknown_from_sensors_in_a_flow_on_the_page(page, monkeypatch, name, timed):
    from easypinn.seeking import Search

    monkeypatch.setattr(Search, "_classical_search", lambda self: (math.log(0.05), None, np.ones(len(self._measured[2]))))
    example, order = page.order(name, "flow", timed=timed)
    assert example["timed"] == timed and example["measured"]["count"] == (24 if timed else 6)
    order |= {"sensors": example["measured"]["sensors"], "heat": True, "heat_settings": {"newton_steps": "3", "points": "300"}}
    order["settings"] |= {"newton_steps": "3", "points": "300"}
    assert page.server.workshop._problem(order)._networks[0] == ("flow@1" if timed else "flow")
    if timed:
        return  # trained in test_seeking_flow.py
    begun = page.post("/solve", order)
    report = page.finish(begun["job"])
    assert report["state"] == "done", report["message"]
    assert begun["networks"] == ["flow", "temperature@1", "temperature@2"] == [part["name"] for part in report["training"]]
    assert report["found"]["kind"] == "conductivity" and report["found"]["classical"] == pytest.approx(0.05)
    assert page.get("/result.png", job=begun["job"], view="map", what="temperature").startswith(b"\x89PNG")

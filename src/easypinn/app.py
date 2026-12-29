"""The page without code: python -m easypinn opens it in the browser.

A small web server that only this computer can reach. The page (page.html) sends
the files and numbers here; everything is computed by the same classes that
people who write code use.
"""

import argparse
import csv
import io
import json
import math
import secrets
import tempfile
import threading
import time
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch

from .flow import FlowShape, read_flow_conditions
from .geometry import Geometry
from .heating import MOMENTS, busier
from .history import write_histories
from .messages import EasyPinnError, fail, set_language, text
from .moving_flow import MovingFlow
from .moving_solid_flow import MovingSolidFlow
from .placing import Placing
from .result import COLORS, MovingFlowResult
from .shape import CARRIED_OUTLINE, SENSOR_OUTLINE, SENSOR_WEIGHT, Flux, PoissonShape, last_moment, read_conditions, read_sensors
from .template import make_channel_template, make_convection_template, make_flow_template, make_sensor_template, make_template
from .training import FLOW_QUALITY, HEAT_QUALITY, MOVING_FLOW_QUALITY, MOVING_SOLID_FLOW_QUALITY, QUALITY, SOLID_FLOW_QUALITY, SOLID_HEAT_QUALITY, SOLID_HEATING_QUALITY, sample, settings_for, watching

_LIMIT = 50  # megabytes in one request
_WHOLE = ("layers", "neurons", "points", "adam_steps", "lbfgs_steps", "newton_steps", "moments")

# Ready examples: how to write the files, and what goes into the fields.
EXAMPLES = {
    "solid": (lambda folder, quiet: make_template(folder, dimensions=3, quiet=quiet), {"conductivity": "50", "source": "0"}),
    "carried": (make_channel_template, {
        "conductivity": "1", "density": "1000", "heat_capacity": "1", "source": "0",
        "velocity_x": "0.015*(1-4*y^2)", "velocity_y": "0",
    }),
    "flow": (make_flow_template, {
        "viscosity": "0.1", "density": "1", "conductivity": "0.1", "heat_capacity": "1",
    }),
}
SOLID_FLOW_EXAMPLE = (lambda folder, quiet: make_flow_template(folder, dimensions=3, quiet=quiet), {
    "viscosity": "0.05", "density": "1", "conductivity": "0.05", "heat_capacity": "1",
})
# Air, with its real numbers.
CONVECTION_EXAMPLE = (make_convection_template, {
    "viscosity": "0.000018", "density": "1.2", "conductivity": "0.026", "heat_capacity": "1005", "expansion": "0.0032", "gravity": "9.81",
})
SOLID_CONVECTION_EXAMPLE = (lambda folder, quiet: make_convection_template(folder, quiet, dimensions=3), CONVECTION_EXAMPLE[1])
SENSOR_EXAMPLE = (make_sensor_template, {"conductivity": "?", "source": "0"})
# A steel plate around a pipe that suddenly becomes hot.
HEATING_EXAMPLE = (lambda folder, quiet: make_template(folder, dimensions=2, quiet=quiet), {
    "conductivity": "50", "density": "7800", "heat_capacity": "480", "source": "0", "initial": "20", "time": "1", "time_unit": "h",
})
# The walls of a channel suddenly become hot.
CARRIED_HEATING_EXAMPLE = (make_channel_template, EXAMPLES["carried"][1] | {"initial": "20", "time": "10", "time_unit": "min"})
# The same flows from rest: a pump is switched on, a pipe suddenly becomes hot.
MOVING_FLOW_EXAMPLE = (make_flow_template, EXAMPLES["flow"][1] | {"initial": "20", "time": "4", "time_unit": "s"})
MOVING_SOLID_FLOW_EXAMPLE = (SOLID_FLOW_EXAMPLE[0], SOLID_FLOW_EXAMPLE[1] | {"initial": "20", "time": "2", "time_unit": "s"})
MOVING_CONVECTION_EXAMPLE = (make_convection_template, CONVECTION_EXAMPLE[1] | {"initial": "20", "time": "2", "time_unit": "s"})
MOVING_SOLID_CONVECTION_EXAMPLE = (SOLID_CONVECTION_EXAMPLE[0], MOVING_CONVECTION_EXAMPLE[1])
FLOW_SENSOR_EXAMPLE = (lambda folder, quiet: make_sensor_template(folder, quiet, flow=True), EXAMPLES["flow"][1] | {"viscosity": "0.05", "conductivity": "?"})
MOVING_FLOW_SENSOR_EXAMPLE = (lambda folder, quiet: make_sensor_template(folder, quiet, over_time=True, flow=True), MOVING_FLOW_EXAMPLE[1] | {"viscosity": "0.05", "conductivity": "?"})
SENSOR_HEATING_EXAMPLE = (lambda folder, quiet: make_sensor_template(folder, quiet, over_time=True), HEATING_EXAMPLE[1] | {"conductivity": "?"})
_UNITS = {"s": 1, "min": 60, "h": 3600}
_TASKS = {**EXAMPLES, "heating": HEATING_EXAMPLE, "carried_heating": CARRIED_HEATING_EXAMPLE, "solid_flow": SOLID_FLOW_EXAMPLE, "convection": CONVECTION_EXAMPLE, "solid_convection": SOLID_CONVECTION_EXAMPLE, "moving_solid_convection": MOVING_SOLID_CONVECTION_EXAMPLE,
          "moving_flow": MOVING_FLOW_EXAMPLE, "moving_convection": MOVING_CONVECTION_EXAMPLE, "moving_solid_flow": MOVING_SOLID_FLOW_EXAMPLE, "sensors": SENSOR_EXAMPLE, "timed_sensors": SENSOR_HEATING_EXAMPLE,
          "flow_sensors": FLOW_SENSOR_EXAMPLE, "moving_flow_sensors": MOVING_FLOW_SENSOR_EXAMPLE}  # "sensors" is the task "solid" with measurements


class _Stopped(Exception):
    """The user pressed Stop."""


class _Job:
    """One calculation, running in its own thread."""

    def __init__(self, problem, options, networks):
        self.id = secrets.token_hex(8)
        self.state, self.message = "running", ""
        self.network, self.networks, self.share = 1, networks, 0.0
        self.result, self.seconds = None, 0.0
        self.histories, self.totals = [], []  # of each network, see history.py, and how many steps it may take
        self.stop = threading.Event()
        self._problem, self._options, self._begun = problem, options, time.monotonic()
        threading.Thread(target=self._run, daemon=True).start()

    def _watch(self, done, total, history):
        if self.stop.is_set():
            raise _Stopped
        if not self.histories or history is not self.histories[-1]:
            self.totals.append(total)
            self.histories.append(history)
            self.network = len(self.histories)
        self.share = done / total

    def _run(self):
        try:
            with watching(self._watch):
                self.result = self._problem.solve(quiet=True, **self._options)
            self.seconds = time.monotonic() - self._begun
            self.state = "stopped" if self.stop.is_set() else "done"
        except _Stopped:
            self.state = "stopped"
        except EasyPinnError as error:
            self.state, self.message = "failed", str(error)
        except Exception as error:  # the page must learn about it, whatever it is
            self.state, self.message = "failed", text("page_failed", reason=f"{type(error).__name__}: {error}")

    def named_histories(self):
        return {name: history for name, history in zip(self._problem._networks, self.histories) if history.rows}

    def report(self, since=0):
        """How things stand. since: how many steps the page knows already; it gets only the later ones."""
        state = self.state  # first, so that no step is missing when it is no longer running
        rows = [(number, *row) for number, history in enumerate(list(self.histories)) for row in history.rows[:]]
        out = {"state": state, "message": self.message, "network": self.network,
               "networks": self.networks, "share": self.share,
               "training": [{"name": name, "steps": total, "targets": history.targets, "reached": history.reached}
                            for name, total, history in zip(self._problem._networks, self.totals, self.histories)],
               "curves": [[number, step, stage, _brief(loss), {name: _brief(value) for name, value in residuals.items()}]
                          for number, step, stage, loss, residuals in rows[since:]]}
        if state != "running":
            for part, history in zip(out["training"], self.histories):
                part |= {"fell": history.fell and _plain(history.fell), "falling": history.still_falling}
        if state == "done":
            result = self.result
            out |= {"status": result.status, "error": _plain(result.error), "seconds": self.seconds,
                    "notes": result.problem._notes() + result.stops(),
                    "errors": {name: _plain(error) for name, error in getattr(result, "errors", {}).items()}}
            if result.problem.time_dependent:
                out["time"] = result.problem.time
            if getattr(result, "found", None) is not None:
                out["found"] = {"name": result.problem.unknown_words(),
                                "kind": "conductivity" if result.problem.unknown == "conductivity" else "flux", "value": result.found,
                                "classical": result.classical, "margin": result.margin}
        return out


def _plain(value):
    return value if math.isfinite(value) else None


def _brief(value):
    return float(f"{value:.4g}") if math.isfinite(value) else None


class Workshop:
    """What the server remembers: the shapes that were loaded and the last calculation."""

    def __init__(self, folder):
        self._folder = Path(folder)
        self._shapes = {}
        self._sensors = {}
        self._job = None
        self._lock = threading.Lock()
        self._drawing = threading.Lock()  # matplotlib draws one picture at a time

    def _keep(self, name, content):
        folder = self._folder / secrets.token_hex(8)
        folder.mkdir()
        file = folder / (Path(name.replace("\\", "/")).name or "points.csv")
        file.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)
        return file

    def load_points(self, name, content):
        return self._describe(Geometry(self._keep(name, content)))

    def _describe(self, shape):
        key = secrets.token_hex(8)
        self._shapes[key] = shape
        while len(self._shapes) > 5:
            del self._shapes[next(iter(self._shapes))]
        low, high = shape.nodes.min(0), shape.nodes.max(0)
        centers = shape.nodes[shape.cells].mean(1)
        middle = centers[((centers - (low + high) / 2) ** 2).sum(1).argmin()]  # certainly not in a hole
        return {
            "shape": key, "name": shape.name, "axes": shape.axes, "points": len(shape.points),
            "low": low.tolist(), "high": high.tolist(), "middle": middle.tolist(),
            "groups": [
                {"name": group, "count": len(members),
                 "in_file": all(shape.file_values[group][member] is not None for member in members)}
                for group, members in shape.groups.items()
            ],
        }

    def _shape(self, key):
        if key not in self._shapes:
            fail("page_lost")
        return self._shapes[key]

    def load_conditions(self, key, task, name, content):
        """The conditions file as {group: {type: value}}, to fill in the table on the page."""
        shape, file = self._shape(key), self._keep(name, content)
        found = {}
        if "flow" in task or "convection" in task:
            found = read_flow_conditions(file)
        else:
            for group, condition in read_conditions(file).items():
                if not isinstance(condition, Flux):
                    found[group] = {"temperature": condition}
                else:
                    found[group] = {"insulated": True} if condition.value == 0 else {"flux": condition.value}
        for group in found:
            if group not in shape.groups:
                fail("unknown_group", group=group, groups=", ".join(shape.groups))
        return {"conditions": {
            group: {kind: "" if value is True else _short(value) for kind, value in given.items()}
            for group, given in found.items()
        }}

    def load_sensors(self, key, name, content):
        file = self._keep(name, content)
        last = last_moment(file)
        values = read_sensors(file, self._shape(key), last)[1]
        found = secrets.token_hex(8)
        self._sensors[found] = file
        return {"sensors": found, "name": file.name, "count": len(values), "last": last,
                "low": float(values.min()), "high": float(values.max())}

    def load_example(self, task):
        write, fields = _TASKS[task]
        folder = self._folder / secrets.token_hex(8)
        write(folder, quiet=True)
        out = self._describe(Geometry(folder / "points.csv"))
        out |= self.load_conditions(out["shape"], task, "conditions.csv", (folder / "conditions.csv").read_bytes())
        if task.endswith("sensors"):
            out["measured"] = self.load_sensors(out["shape"], "sensors.csv", (folder / "sensors.csv").read_bytes())
        return out | {"fields": fields, "rises": task.endswith("convection"), "timed": "time" in fields}

    def example_file(self, task, name):
        folder = self._folder / secrets.token_hex(8)
        _TASKS[task][0](folder, quiet=True)
        return (folder / name).read_bytes()

    def _problem(self, order):
        shape, task, given = self._shape(order["shape"]), order["task"], order["fields"]
        rows = [(row["group"], row["type"], str(row["value"]).replace(",", ".")) for row in order["conditions"]]
        content = io.StringIO()
        writer = csv.writer(content)
        writer.writerow(("group", "type", "value"))
        writer.writerows(rows)
        conditions = self._keep("conditions.csv", content.getvalue())

        def amount(name):
            return _number(name, given.get(name, ""))

        if order.get("timed"):
            if given.get("time_unit") not in _UNITS:
                fail("page_lost")
            over_time = {"time": amount("time") * _UNITS[given["time_unit"]]}
            if task != "flow" or order.get("heat"):
                over_time["initial"] = _formula(given.get("initial", ""))
        looked_for = "?" if str(given.get("conductivity", "")).strip() == "?" else None
        sensors = {}
        if order.get("sensors"):
            if order["sensors"] not in self._sensors:
                fail("page_lost")
            sensors["sensors"] = self._sensors[order["sensors"]]
        if task == "flow":
            options = {"viscosity": amount("viscosity"), "density": amount("density")}
            if order.get("heat"):
                options |= {"conductivity": looked_for or amount("conductivity"), "heat_capacity": amount("heat_capacity")} | sensors
                if order.get("rises"):
                    options |= {"expansion": amount("expansion"), "gravity": amount("gravity")}
                    if str(given.get("outside_temperature", "")).strip():
                        options["outside_temperature"] = amount("outside_temperature")
            if order.get("timed"):
                options |= over_time
                if str(given.get("starts_in", "")).strip():
                    options["starts_in"] = amount("starts_in")
            return FlowShape(shape, conditions, **options)
        options = {"conductivity": looked_for or amount("conductivity"), "source": _formula(given.get("source", ""))}
        if task == "carried":
            options |= {"density": amount("density"), "heat_capacity": amount("heat_capacity"),
                        "velocity": tuple(_formula(given.get(f"velocity_{axis}", "")) for axis in shape.axes)}
        if order.get("timed"):
            options |= {"density": amount("density"), "heat_capacity": amount("heat_capacity")} | over_time
        return PoissonShape(shape, conditions, **options, **sensors)

    def start(self, order):
        problem = self._problem(order)
        options = {"quality": order["quality"], "seed": int(_number("seed", order.get("seed") or "0"))}
        options |= _settings(order.get("settings", {})) | _placing(order.get("placing", {}))
        several = problem.time_dependent or (order["task"] == "flow" and order.get("heat") and order.get("sensors"))
        networks = len(problem._networks) if several else 1
        if order["task"] == "flow" and order.get("heat") and not order.get("rises"):
            options["heat"], networks = _settings(order.get("heat_settings", {})), max(networks, 2)
        with self._lock:
            if self._job and self._job.state == "running":
                if not self._job.stop.is_set():
                    fail("page_busy")
                deadline = time.monotonic() + 20
                while self._job.state == "running" and time.monotonic() < deadline:
                    time.sleep(0.05)
                if self._job.state == "running":
                    fail("page_busy")
            self._job = _Job(problem, options, networks)
        out = {"job": self._job.id}
        if several:
            out["networks"] = problem._networks
        if order["task"] == "flow":
            rises = getattr(problem, "rayleigh", None)
            out |= {"reynolds": problem.reynolds} if rises is None else {"rayleigh": rises}
        return out

    def _find(self, key):
        if not self._job or self._job.id != key:
            fail("page_lost")
        return self._job

    def report(self, key, since=0):
        return self._find(key).report(since)

    def stop(self, key):
        self._find(key).stop.set()
        return {}

    def value(self, key, place):
        result = self._find(key).result
        spot = [_number(axis, place.get(axis, "")) for axis in result.problem.geometry.axes]
        if "until" in place:
            what = place.get("what", "temperature")
            return {"until": result.time_until(_number(what, place["until"]), *spot, **({"what": what} if what != "temperature" else {}))}
        found = result.at(*spot, **({"t": _number("t", place["t"])} if "t" in place else {}))
        return {"values": found if isinstance(found, dict) else {"temperature": found}}

    def answer_file(self, key):
        file = self._folder / f"answer-{secrets.token_hex(4)}.csv"
        self._find(key).result.save_csv(file)
        return file.read_bytes()

    def draw_shape(self, key):
        from .drawing import draw_groups

        shape = self._shape(key)
        return self._picture(lambda save: draw_groups(shape, {name: name for name in shape.groups}, save, units=True))

    def draw_places(self, key, given):
        """The training points on the shape, before any conditions are known."""
        from .drawing import draw_training_points

        shape, flow = self._shape(key), given.get("task") == "flow"
        solid = shape.dimensions == 3
        usual = (SOLID_FLOW_QUALITY if solid else FLOW_QUALITY) if flow else SOLID_HEAT_QUALITY if solid else HEAT_QUALITY
        if given.get("timed") and flow:
            usual = MOVING_SOLID_FLOW_QUALITY if solid else MOVING_FLOW_QUALITY
        elif given.get("timed"):
            usual = SOLID_HEATING_QUALITY if solid else usual
            usual = busier(usual) if given.get("task") == "carried" else usual
        if given.get("sensors"):
            usual = None  # a number is looked for with the common settings
        count = _settings({"points": given.get("count", "")})
        settings = settings_for(given.get("quality"), count, usual)
        placing = Placing(shape, 0.0 if usual is None else PoissonShape._follow, **_placing(json.loads(given.get("placing") or "{}")))
        seed = int(_number("seed", given.get("seed") or "0"))
        places = placing.spread(*sample(min(settings.points, 20000), shape.dimensions, seed))
        return self._picture(lambda save: draw_training_points(shape, places, save, units=True))

    def draw_result(self, key, given):
        """The picture the page asks for: see plot() for what can be chosen."""
        result = self._find(key).result
        if given.get("view") == "over_time":
            place = [_number(axis, given.get(axis, "")) for axis in result.problem.geometry.axes]
            what = given.get("what", "temperature")
            return self._picture(lambda save: result.plot_over_time(place, save, units=True, **({"what": what} if what != "temperature" else {})))
        options = self._look(result, given)
        return self._picture(lambda save: self._now(result, given).plot(save=save, units=True, points=bool(given.get("points")), **options))

    def _now(self, result, given):
        """The answer at the moment that the page asks for, if it changes with time."""
        return result.moment(_number("t", given["t"])) if "t" in given and result.problem.time_dependent else result

    def film(self, key, given):
        result = self._find(key).result
        file = self._folder / f"film-{secrets.token_hex(4)}.gif"
        with self._drawing:
            look = self._look(result, given)
            if isinstance(result, MovingFlowResult) and "what" not in look:
                look = {"what": "speed"} | look
            result.animate(file, frames=26, units=True, **look)
        try:
            return file.read_bytes()
        finally:
            file.unlink()

    def _look(self, result, given):
        axes = result.problem.geometry.axes
        options = {name: given[name] for name in ("what", "view", "group", "colors") if given.get(name)}
        options |= {name: _number(name, given[name]) for name in ("low", "high") if given.get(name, "").strip()}
        if given.get("levels", "").strip():
            levels = _number("levels", given["levels"])
            options["levels"] = int(levels) if levels == int(levels) else levels
        if given.get("axis") in axes and len(axes) == 3:
            options[given["axis"]] = _number(given["axis"], given.get("value"))
        if given.get("view") == "line":
            for end in ("start", "end"):
                options[end] = [_number(f"{end} {axis}", given.get(f"{end}_{axis}", "")) for axis in axes]
        if result.problem.time_dependent and options.get("view") != "arrows":
            # One scale for all moments, so that they can be compared.
            low, high = self._limits(result, options.get("what"))
            options = {"low": low, "high": high} | options if low is not None else options
        return options

    def _limits(self, result, what):
        if isinstance(result, MovingFlowResult):
            return result.limits(what) if what else (None, None)  # without it the speed and the temperature are drawn
        return result.limits() if what in (None, "temperature") else (None, None)

    def draw_training(self, key):
        """How the loss and the residuals went down, also for a calculation that was stopped."""
        from .drawing import draw_convergence

        histories = self._trained(key)
        return self._picture(lambda save: draw_convergence(histories, save))

    def training_file(self, key):
        file = self._folder / f"{secrets.token_hex(8)}.csv"
        write_histories(self._trained(key), file)
        try:
            return file.read_bytes()
        finally:
            file.unlink()

    def _trained(self, key):
        histories = self._find(key).named_histories()
        if not histories:
            fail("page_lost")
        return histories

    def solid(self, key, given):
        """A solid shape with its answer, for the page to draw and turn."""
        from .drawing import solid_model

        result = self._find(key).result
        shape = result.problem.geometry
        if shape.dimensions != 3 or given.get("what") not in result._known() or given.get("axis") not in shape.axes:
            fail("page_lost")
        limits = [_number(name, given[name]) if given.get(name, "").strip() else None for name in ("low", "high")]
        if result.problem.time_dependent:
            limits = [usual if limit is None else limit for limit, usual in zip(limits, self._limits(result, given["what"]))]
        colors = given.get("colors") if given.get("colors") in COLORS else COLORS[0]
        return solid_model(self._now(result, given), given["what"], given["axis"], _number(given["axis"], given.get("value")), colors, *limits)

    def _picture(self, draw):
        import matplotlib.pyplot as plt

        out = io.BytesIO()
        with self._drawing:
            try:
                draw(out)
            finally:
                plt.close("all")
        return out.getvalue()


def _short(value):
    return f"{value:.12g}" if isinstance(value, float) else str(value)


def _number(name, value):
    try:
        found = float(str(value).strip().replace(",", ".").replace(" ", ""))
    except ValueError:
        found = math.nan
    if not math.isfinite(found):
        fail("page_number", name=name, value=value)
    return found


def _formula(value):
    value = str(value).strip().replace(",", ".") or "0"
    try:
        return float(value)
    except ValueError:
        return value


def _settings(given):
    """Network settings typed on the page; empty fields keep the usual values."""
    out = {}
    for name, value in given.items():
        if not str(value).strip() or name == "stop_value":
            continue
        if name == "stop":  # steps, loss or residual
            if value not in ("steps", "loss", "residual"):
                fail("page_lost")
            out |= {"stop_loss": None, "stop_residual": None}
            if value != "steps":
                out[f"stop_{value}"] = _number(f"stop_{value}", given.get("stop_value", ""))
            continue
        if name in ("activation", "device"):
            out[name] = value
            continue
        found = _number(name, value)
        out[name] = int(found) if name in _WHOLE and found == int(found) else found
    return out


def _placing(given):
    """How the training points are placed, as chosen on the page."""
    out = {name: given[name] for name in ("layout", "near") if given.get(name)}
    if given.get("zone"):
        out["zone"] = [[_number("zone", end) for end in ends] for ends in given["zone"]]
        if str(given.get("share", "")).strip():
            out["zone_share"] = _number("zone_share", given["share"]) / 100
    return out


def usual_settings():
    """What the fields show while they are empty."""
    weights = {
        "solid": PoissonShape._extra_settings["outline_weight"],
        "carried": CARRIED_OUTLINE,
        "heat": CARRIED_OUTLINE,
        "flow": FlowShape._extra_settings["outline_weight"],
        "sensors": SENSOR_OUTLINE,
    }
    return {"quality": {name: asdict(settings) for name, settings in QUALITY.items()},
            "flow_quality": {name: asdict(settings) for name, settings in FLOW_QUALITY.items()},
            "moving_flow_quality": {name: asdict(settings) for name, settings in MOVING_FLOW_QUALITY.items()}, "flow_moments": {2: MovingFlow._moments, 3: MovingSolidFlow._moments},
            "solid_moving_flow_quality": {name: asdict(settings) for name, settings in MOVING_SOLID_FLOW_QUALITY.items()},
            "solid_flow_quality": {name: asdict(settings) for name, settings in SOLID_FLOW_QUALITY.items()},
            "heat_quality": {name: asdict(settings) for name, settings in HEAT_QUALITY.items()},
            "solid_heat_quality": {name: asdict(settings) for name, settings in SOLID_HEAT_QUALITY.items()}, "outline_weight": weights,
            "heating_quality": {name: asdict(settings) for name, settings in HEAT_QUALITY.items()},
            "solid_heating_quality": {name: asdict(settings) for name, settings in SOLID_HEATING_QUALITY.items()}, "moments": MOMENTS,
            "carried_heating_quality": {name: asdict(settings) for name, settings in busier(HEAT_QUALITY).items()},
            "solid_carried_heating_quality": {name: asdict(settings) for name, settings in busier(SOLID_HEATING_QUALITY).items()},
            "sensor_weight": SENSOR_WEIGHT, "card": torch.cuda.get_device_name() if torch.cuda.is_available() else ""}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass  # the terminal stays readable

    def _send(self, body, kind="application/json", status=200, name=None):
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + ("; charset=utf-8" if kind.startswith(("text", "application/json")) else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; frame-ancestors 'none'")
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(body)

    def _guard(self, key=None):
        """Other sites open in the same browser must not be able to use this server."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost") and (key is None or secrets.compare_digest(key.encode(), self.server.key.encode()))

    def _answer(self, act):
        try:
            act()
        except EasyPinnError as error:
            self._send({"problem": str(error)}, status=400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            self._send({"problem": text("page_failed", reason=f"{type(error).__name__}: {error}")}, status=500)

    def do_GET(self):
        address = urlsplit(self.path)
        given = {name: values[0] for name, values in parse_qs(address.query).items()}
        workshop = self.server.workshop
        if address.path == "/":
            if not self._guard():
                return self._send(b"", "text/plain", 403)
            page = Path(__file__).with_name("page.html").read_text(encoding="utf-8")
            start = json.dumps({"key": self.server.key, "usual": usual_settings()}).replace("<", "\\u003c")
            return self._send(page.replace("/*START*/null", start).encode(), "text/html")
        if not self._guard(given.get("key", "")):
            return self._send(b"", "text/plain", 403)

        def act():
            if given.get("language") in ("en", "ru"):
                set_language(given["language"])
            if address.path == "/shape.png":
                self._send(workshop.draw_shape(given.get("shape")), "image/png")
            elif address.path == "/places.png":
                self._send(workshop.draw_places(given.get("shape"), given), "image/png")
            elif address.path == "/result.png":
                self._send(workshop.draw_result(given.get("job"), given), "image/png")
            elif address.path == "/solid":
                self._send(workshop.solid(given.get("job"), given))
            elif address.path == "/report":
                self._send(workshop.report(given.get("job"), int(given["since"]) if given.get("since", "").isdecimal() else 0))
            elif address.path == "/film.gif":
                self._send(workshop.film(given.get("job"), given), "image/gif", name="animation.gif")
            elif address.path == "/convergence.png":
                self._send(workshop.draw_training(given.get("job")), "image/png")
            elif address.path == "/convergence.csv":
                self._send(workshop.training_file(given.get("job")), "text/csv", name="convergence.csv")
            elif address.path == "/answer.csv":
                self._send(workshop.answer_file(given.get("job")), "text/csv", name="answer.csv")
            elif address.path == "/example" and given.get("task") in _TASKS:
                files = ("points.csv", "conditions.csv") + (("sensors.csv",) if given["task"].endswith("sensors") else ())
                name = given.get("file") if given.get("file") in files else files[0]
                self._send(workshop.example_file(given["task"], name), "text/csv", name=name)
            else:
                self._send(b"", "text/plain", 404)

        self._answer(act)

    def do_POST(self):
        if not self._guard(self.headers.get("X-Easypinn-Key", "")):
            return self._send(b"", "text/plain", 403)
        length = int(self.headers.get("Content-Length") or 0)

        def act():
            if length > _LIMIT * 2**20:
                self.close_connection = True
                fail("page_large", limit=_LIMIT)
            address = urlsplit(self.path)
            given = {name: values[0] for name, values in parse_qs(address.query).items()}
            body = self.rfile.read(length)
            if given.get("language") in ("en", "ru"):
                set_language(given["language"])
            workshop = self.server.workshop
            if address.path == "/points":
                self._send(workshop.load_points(given.get("name", "points.csv"), body))
            elif address.path == "/conditions":
                self._send(workshop.load_conditions(given.get("shape"), given.get("task"), given.get("name", "conditions.csv"), body))
            elif address.path == "/sensors":
                self._send(workshop.load_sensors(given.get("shape"), given.get("name", "sensors.csv"), body))
            elif address.path == "/example" and given.get("task") in _TASKS:
                self._send(workshop.load_example(given["task"]))
            elif address.path == "/solve":
                self._send(workshop.start(json.loads(body)))
            elif address.path == "/stop":
                self._send(workshop.stop(given.get("job")))
            elif address.path == "/value":
                self._send(workshop.value(given.get("job"), json.loads(body)))
            else:
                self._send(b"", "text/plain", 404)

        self._answer(act)


def make_server(folder, port=0):
    """The server, ready for serve_forever(). Port 0 means any free one."""
    import matplotlib

    matplotlib.use("Agg")  # pictures go to the page, not to windows
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    server.daemon_threads = True
    server.key = secrets.token_urlsafe(24)
    server.workshop = Workshop(folder)
    return server


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="easypinn", description="Open the easypinn page in the browser.")
    parser.add_argument("--port", type=int, default=0, help="port of the page; any free one by default")
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    parser.add_argument("--language", choices=("en", "ru"), default="ru", help="language of the messages here")
    options = parser.parse_args(arguments)
    set_language(options.language)
    with tempfile.TemporaryDirectory(prefix="easypinn-") as folder:
        server = make_server(folder, options.port)
        address = f"http://127.0.0.1:{server.server_port}/"
        print(text("page_ready", address=address), flush=True)
        if not options.no_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()

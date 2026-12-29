"""What solve() returns: numbers, plots and an honest accuracy verdict."""

import numpy as np
import torch

from .history import target_words, write_histories
from .inputs import DTYPE, number
from .messages import fail, text

GOOD, APPROXIMATE = 0.01, 0.05


def relative_error(values, reference):
    """RMS difference divided by how much the reference varies.

    Dividing by the variation, not the size, keeps a wrong answer around
    300 K from looking accurate only because 300 is a large number.
    """
    spread = np.sqrt(np.mean((reference - reference.mean()) ** 2))
    size = np.sqrt(np.mean(reference**2))
    scale = spread if spread > 1e-9 * size else size
    difference = np.sqrt(np.mean((values - reference) ** 2))
    if not np.isfinite(difference):
        return float("inf")
    return float(difference / scale) if scale > 0 else float(difference)


def percent(error):
    return f"{100 * error:.2g}%" if error < 1 else f"{100 * error:.0f}%"


class Result:
    """Base class. `error` is a fraction (0.01 = 1%), `status` a word.

    `history` tells how the training of each network went, see plot_convergence().
    """

    history = {}

    def __init__(self, problem, function, error):
        self.problem = problem
        self._function = function
        self.error = error
        self.status = (
            "good" if error < GOOD else "approximate" if error <= APPROXIMATE else "bad"
        )

    def message(self):
        hints = [text("hint_quality")] + [text(key) for key in self.problem._hints]
        return text(self.status, error=percent(self.error), hint=text("or").join(hints))

    def __repr__(self):
        return self.message()

    def _evaluate(self, *place):
        place = np.broadcast_arrays(*(np.asarray(part, float) for part in place))
        with torch.no_grad():
            out = self._function(*(torch.tensor(part.ravel(), dtype=DTYPE) for part in place))
        return out.numpy().reshape(place[0].shape)

    def plot_convergence(self, save=None):
        """Draw how the loss and the residuals went down during the training.

        save="file.png" writes the picture to a file. The numbers themselves are in
        history, see history.py: result.history["temperature"].loss.
        """
        from .drawing import draw_convergence

        return draw_convergence(self.history, save)

    def save_convergence(self, file):
        """Write the loss and the residuals of every step to a CSV file."""
        write_histories(self.history, file)

    def stops(self):
        """What ended the training of each network, in words, if the user asked for more than a number of steps."""
        from .drawing import network_name

        words = []
        for network, history in self.history.items():
            if history.targets:
                step, _, loss, _ = history.rows[-1]
                words.append(text(
                    "stop_reached" if history.reached else "stop_missed", network=network_name(network), step=step,
                    targets=target_words(history.targets), loss=f"{loss:.2g}", residual=f"{history.worst_residual:.2g}",
                ))
        return words

    def _finish(self, figure, axes, save):
        import matplotlib.pyplot as plt

        if self.status == "bad":
            axes.set_title(f"{text('not_accurate_title')} ({percent(self.error)})", color="#b3261e")
        if save is not None:
            figure.savefig(save, dpi=150, bbox_inches="tight")
        elif plt.isinteractive() or plt.get_backend().lower() != "agg":
            plt.show()
        return figure


def _inside(name, value, limit):
    value = number(name, value)
    if not 0 <= value <= limit:
        fail("outside", name=name, value=value, limit=limit)
    return value


class TimeResult(Result):
    """Solution u(x, t) of a problem that changes with time."""

    def at(self, x, t):
        """Value at one position and moment."""
        x = _inside("x", x, self.problem.length)
        t = _inside("t", t, self.problem.time)
        return float(self._evaluate(x, t))

    def _grid(self, moments):
        x = np.linspace(0, self.problem.length, 201)
        t = np.linspace(0, self.problem.time, moments)
        return x, t, self._evaluate(x[None, :], t[:, None])

    def plot(self, save=None):
        """Draw the solution at several moments. save="file.png" writes it to a file."""
        import matplotlib.pyplot as plt

        x, t, u = self._grid(6)
        figure, axes = plt.subplots(figsize=(7, 4.2), layout="constrained")
        colors = plt.get_cmap("viridis")(np.linspace(0, 0.88, len(t)))
        for moment, row, color in zip(t, u, colors):
            axes.plot(x, row, color=color, label=f"t = {moment:.3g}")
        self._label(axes)
        axes.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        return self._finish(figure, axes, save)

    def animate(self, save=None):
        """Show the motion. save="file.gif" writes it to a file."""
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, PillowWriter

        x, t, u = self._grid(80)
        figure, axes = plt.subplots(figsize=(7, 4.2), layout="constrained")
        margin = 0.08 * (u.max() - u.min() or 1)
        axes.set_ylim(u.min() - margin, u.max() + margin)
        self._label(axes)
        (line,) = axes.plot(x, u[0], color="#31688e", linewidth=2)
        clock = axes.text(0.02, 0.95, "", transform=axes.transAxes, va="top")

        def draw(frame):
            line.set_ydata(u[frame])
            clock.set_text(f"t = {t[frame]:.2f}" if t[-1] >= 1 else f"t = {t[frame]:.3g}")
            return line, clock

        animation = FuncAnimation(figure, draw, frames=len(t), interval=50)
        if save is not None:
            animation.save(save, writer=PillowWriter(fps=20))
            animation._draw_was_started = True
            plt.close(figure)
            return animation
        try:
            from IPython import get_ipython
            from IPython.display import HTML

            if get_ipython() is not None:
                html = HTML(animation.to_jshtml())
                plt.close(figure)
                return html
        except ImportError:
            pass
        self._finish(figure, axes, None)
        return animation

    def _label(self, axes):
        axes.set_xlabel(text("position"))
        axes.set_ylabel(text(self.problem._quantity))
        axes.set_xlim(0, self.problem.length)
        axes.spines[["top", "right"]].set_visible(False)


class PlaneResult(Result):
    """Solution u(x, y) on a rectangle."""

    def at(self, x, y):
        """Value at one point."""
        x = _inside("x", x, self.problem.width)
        y = _inside("y", y, self.problem.height)
        return float(self._evaluate(x, y))

    def plot(self, save=None):
        """Draw a color map. save="file.png" writes it to a file."""
        import matplotlib.pyplot as plt

        x = np.linspace(0, self.problem.width, 151)
        y = np.linspace(0, self.problem.height, 151)
        u = self._evaluate(x[None, :], y[:, None])
        figure, axes = plt.subplots(figsize=(5.8, 4.6), layout="constrained")
        image = axes.pcolormesh(x, y, u, cmap="viridis", shading="gouraud", rasterized=True)
        figure.colorbar(image, ax=axes, label=text(self.problem._quantity))
        axes.set_aspect("equal")
        axes.set_xlabel(text("position"))
        axes.set_ylabel(text("position_y"))
        return self._finish(figure, axes, save)


VIEWS = ("map", "bands", "lines", "arrows", "streams", "line", "wall")
COLORS = ("viridis", "turbo", "coolwarm", "gray")


class FieldResult(Result):
    """An answer on a shape from a CSV file, which can be looked at in many ways."""

    _heading = ""  # what to write above every picture

    def _known(self):
        """Names of everything that can be drawn."""

    def _field(self, name, *place):
        """One quantity at many places."""

    def _vector(self, x, y):
        """What the arrows and streamlines follow."""

    def _errors_of(self):
        """The checked error of each quantity; what is missing there was not checked."""

    def _label(self, name, units=False):
        return text(name) + (f", {text('unit_' + name)}" if units else "")

    def plot(self, save=None, what=None, view="map", x=None, y=None, z=None, start=None, end=None, group=None,
             levels=None, low=None, high=None, colors="viridis", points=False, units=False, turn=-60, tilt=30):
        """Draw the answer. save="file.png" writes the picture to a file.

        what: the quantity, such as "temperature", "heat_flux", "speed", "pressure" or "vorticity".
        view: "map" colors the shape smoothly, "bands" in steps, "lines" draws lines of equal value,
            "arrows" shows directions and "streams" the paths of the fluid (or of the heat);
            "line" is a graph from start=(x, y) to end=(x, y), "wall" a graph along group="name".
        levels: how many bands or lines. low, high: limits of the color scale.
        colors: "viridis", "turbo", "coolwarm" or "gray". points=True shows the points of the file.
        units=True writes SI units on the picture, if that is what you use.

        A solid shape is drawn from outside and cut open. Choose the cut with
        x=..., y=... or z=... and the side to look from with turn and tilt, in degrees.
        """
        from . import drawing

        for name, value, known in (("view", view, VIEWS), ("colors", colors, COLORS)):
            if value not in known:
                fail("choose_from", name=name, value=repr(value), known=", ".join(known))
        if what is not None and what not in self._known():
            fail("what_to_draw", value=repr(what), known=", ".join(self._known()))
        if levels is not None and (isinstance(levels, bool) or not isinstance(levels, int) or not 2 <= levels <= 60):
            fail("bad_levels", value=repr(levels))
        look = {"view": view, "levels": levels, "colors": colors, "points": points, "units": units,
                "low": None if low is None else number("low", low), "high": None if high is None else number("high", high),
                "turn": number("turn", turn), "tilt": number("tilt", tilt)}
        shape = self.problem.geometry
        cut = {axis: number(axis, value) for axis, value in (("x", x), ("y", y), ("z", z)) if value is not None}
        if view in ("arrows", "streams") and shape.dimensions == 3:
            fail("flat_view_only", view=view)
        if view == "arrows":
            what = self._vector_name
        names = [what] if what else self._usual(view)
        if view == "line":
            figure, axes = drawing.draw_line(self, names[0], start, end, look)
        elif view == "wall":
            figure, axes = drawing.draw_wall(self, names[0], group, look)
        elif shape.dimensions == 2:
            figure, axes = drawing.draw_maps(self, names, look)
        else:
            if len(cut) > 1:
                fail("one_cut")
            figure, axes = drawing.draw_solid(self, names[0], *next(iter(cut.items()), (None, None)), look)
        for place, name in zip(axes, names):
            if self._heading:
                place.set_title("\n".join(filter(None, (self._heading and self._heading + (f" {text('unit_time')}" if units else ""), place.get_title()))))
            words, color = self._warning(name)
            if words:
                before = place.get_title()
                place.set_title(f"{before}\n{words}" if before else words, color=color, fontsize=10)
        return drawing._show(figure, save)

    def _warning(self, name):
        """How far a picture of this quantity can be trusted: words and their color."""
        error = self._errors_of().get(name)
        if self.status == "bad" and (error is None or error > APPROXIMATE):
            words, color = f"{text('not_accurate_title')} ({percent(self.error if error is None else error)})", "#b3261e"
        elif error is None:
            words, color = text("not_checked_title"), "#855200"
        elif error >= GOOD:
            words, color = text("approximate_title", error=percent(error)), "#855200"
        else:
            return "", "#222222"
        return words, color


def _slopes(function, *place):
    """Derivatives of a function along each axis, at many places."""
    place = np.broadcast_arrays(*(np.asarray(part, float) for part in place))
    given = [torch.tensor(part.ravel(), dtype=DTYPE, requires_grad=True) for part in place]
    found = torch.autograd.grad(function(*given).sum(), given)
    return [part.numpy().reshape(place[0].shape) for part in found]


class _Seeks:
    """For answers that may come with a number found from sensors."""

    def _take_found(self):
        self.found = self.problem.found
        self.classical, self.margin = (None, None) if self.found is None else (self.problem.classical, self.problem.margin)

    def _with_found(self, words):
        if self.found is None:
            return words
        found = text("found", name=self.problem.unknown_words(), value=f"{self.found:.4g}", classical=f"{self.classical:.4g}")
        found += text("few_sensors") if self.margin is None else text("margin", margin=f"{self.margin:.2g}")
        return f"{found}\n{words}"


class ShapeResult(_Seeks, FieldResult):
    """Solution on a flat or solid shape from a CSV file.

    With sensors: found is the number that was looked for, classical the same by a
    classical method, margin its possible error (None with fewer than 3 sensors).
    """

    def __init__(self, problem, function, error):
        super().__init__(problem, function, error)
        self._take_found()

    def message(self):
        return self._with_found(super().message())

    def at(self, x, y, z=None):
        """Value at one point of the shape; z is needed for solid shapes."""
        shape = self.problem.geometry
        given = {"x": x, "y": y} if z is None else {"x": x, "y": y, "z": z}
        if len(given) != shape.dimensions:
            fail("wrong_place", axes=", ".join(shape.axes))
        place = [number(name, value) for name, value in given.items()]
        if not shape.contains(*place):
            fail("outside_shape", place=shape.place(place))
        return float(self._evaluate(*place))

    _vector_name = "heat_flux"

    def _known(self):
        return ["temperature", "heat_flux"]

    def _usual(self, view):
        return ["temperature"]

    def _errors_of(self):
        return {"temperature": self.error}

    def _heat_flow(self, *place):
        return [-self.problem.conductivity * slope for slope in _slopes(self._function, *place)]

    def _vector(self, x, y):
        return self._heat_flow(x, y)

    def _field(self, name, *place):
        if name == "temperature":
            return self._evaluate(*place)
        return np.sqrt(sum(part**2 for part in self._heat_flow(*place)))

    def save_csv(self, file):
        """Write the coordinates and u for every point of the original cloud."""
        shape = self.problem.geometry
        table = np.column_stack([shape.points, self._evaluate(*shape.points.T)])
        np.savetxt(file, table, delimiter=",", header=",".join([*shape.axes, "u"]), comments="", fmt="%.8g")


class HeatingResult(ShapeResult):
    """How the temperature of a flat or solid shape changes with time.

    moment(t) gives the answer at one moment, which can do all that the answer of a
    steady state can. The largest error among all checked moments is `error`.
    """

    _limits = None

    def _moment(self, t):
        end = self.problem.time
        return end if t is None else _inside("t", t, end)

    def moment(self, t):
        """The answer at one moment."""
        t = self._moment(t)
        found = ShapeResult(self.problem, lambda *place: self._function(*place, torch.full_like(place[0], t)), self.error)
        found.history, found._heading = self.history, f"t = {t:.4g}"
        return found

    def at(self, x, y, z=None, t=None):
        """Temperature at one point and moment, by default the last one. z is needed for solid shapes."""
        return self.moment(t).at(x, y, z)

    def over_time(self, x, y, z=None, moments=201):
        """Moments and the temperatures at one point, two arrays."""
        self.at(x, y, z)  # says what is wrong with the point, if anything
        t = self.problem.time * np.linspace(0, 1, moments) ** 2  # closer at the start, where changes are fast
        place = (x, y) if z is None else (x, y, z)
        return t, self._evaluate(*place, t)

    def time_until(self, temperature, x, y, z=None):
        """When the temperature is first reached at a point, or None if that does not happen until the end."""
        temperature = number("temperature", temperature)
        _, last = self.over_time(x, y, z, 2)
        # Closer moments at the start, where the changes are fast.
        end = self.problem.time
        t = np.append(0, np.unique(np.concatenate([np.geomspace(1e-5 * end, end, 1000), np.linspace(1e-3 * end, end, 1000)])))
        u = self._evaluate(*((x, y) if z is None else (x, y, z)), t) - temperature
        if u[0] == 0:
            return 0.0
        crossed = np.flatnonzero(u[1:] * u[0] <= 0)
        if not len(crossed):
            return None
        k = crossed[0]
        return float(t[k] + (t[k + 1] - t[k]) * u[k] / (u[k] - u[k + 1]))

    def plot(self, save=None, t=None, **look):
        """Draw the temperature at one moment, by default the last. For the rest see plot() of a steady state."""
        return self.moment(t).plot(save, **look)

    def plot_over_time(self, places, save=None, units=False):
        """A graph of the temperature over time at one place or several: [(x, y), (x, y)]."""
        from .drawing import draw_over_time

        places = [places] if np.ndim(places[0]) == 0 else list(places)
        return draw_over_time(self, places, save, units)

    def limits(self):
        """The lowest and the highest temperature from the start to the end."""
        if self._limits:
            return self._limits
        shape = self.problem.geometry
        end = self.problem.time
        t = np.append(0, np.geomspace(1e-3 * end, end, 12))[:, None]
        u = self._evaluate(*(line[None] for line in shape.nodes[np.unique(shape.cells)].T), t)
        self._limits = float(u.min()), float(u.max())
        return self._limits

    def animate(self, save, frames=40, **look):
        """Write a moving picture of how the temperature changes to a file such as "heating.gif". look: as for plot()."""
        from .drawing import animate_shape

        if look.get("what", "temperature") == "temperature":
            low, high = self.limits()
            look = {"low": low, "high": high} | look
        animate_shape(self, save, frames, look)

    def save_csv(self, file, t=None):
        """Write the coordinates and u for every point of the original cloud, at one moment or at eleven."""
        shape = self.problem.geometry
        if t is not None:
            return self.moment(t).save_csv(file)
        moments = np.linspace(0, self.problem.time, 11)
        u = self._evaluate(*(line[None] for line in shape.points.T), moments[:, None])
        table = np.column_stack([np.tile(shape.points, (11, 1)), np.repeat(moments, len(shape.points)), u.ravel()])
        np.savetxt(file, table, delimiter=",", header=",".join([*shape.axes, "t", "u"]), comments="", fmt="%.8g")


class FlowResult(_Seeks, FieldResult):
    """Velocity and pressure of a fluid, and its temperature if it was asked for.

    `errors` holds the error of each; `error` is the largest of them.
    """

    _vector_name = "speed"

    def __init__(self, problem, flow, heat, errors):
        super().__init__(problem, flow, max(errors.values()))
        self.errors = errors
        self._heat = heat
        self._take_found()

    def message(self):
        parts = ", ".join(f"{text('speed' if name == 'velocity' else name)} {percent(error)}" for name, error in self.errors.items())
        return self._with_found(f"{super().message()}\n{text('error_parts', parts=parts)}")

    def _fields(self, *place):
        place = np.broadcast_arrays(*(np.asarray(part, float) for part in place))
        with torch.no_grad():
            *velocity, pressure = (
                part.numpy().reshape(place[0].shape)
                for part in self._function(*(torch.tensor(part.ravel(), dtype=DTYPE) for part in place))
            )
        found = {f"velocity_{axis}": part for axis, part in zip("xyz", velocity)}
        found |= {"speed": np.sqrt(sum(part**2 for part in velocity)), "pressure": pressure}
        if self._heat:
            found["temperature"] = self._heat._evaluate(*place)
        return found

    def at(self, x, y, z=None):
        """Everything known at one point: {"velocity_x": ..., "pressure": ..., ...}. z is needed for solid shapes."""
        shape = self.problem.geometry
        given = {"x": x, "y": y} if z is None else {"x": x, "y": y, "z": z}
        if len(given) != shape.dimensions:
            fail("wrong_place", axes=", ".join(shape.axes))
        place = [number(name, value) for name, value in given.items()]
        if not shape.contains(*place):
            fail("outside_shape", place=shape.place(place))
        return {name: float(value) for name, value in self._fields(*place).items()}

    def _known(self):
        axes = self.problem.geometry.axes
        names = ["speed", "pressure", *(f"velocity_{axis}" for axis in axes), "vorticity"]
        return names + (["temperature", "heat_flux"] if self._heat else [])

    def _usual(self, view):
        if view == "wall":
            return ["pressure"]
        if view in ("line", "streams"):
            return ["speed"]
        return ["speed", "temperature" if self._heat else "pressure"]

    def _errors_of(self):
        speed = self.errors["velocity"]
        return {**self.errors, "speed": speed, **{f"velocity_{axis}": speed for axis in "xyz"}}

    def _vector(self, x, y):
        found = self._fields(x, y)
        return found["velocity_x"], found["velocity_y"]

    def _heat_flow(self, *place):
        return self._heat._heat_flow(*place)

    def _field(self, name, *place):
        if name == "vorticity":
            slopes = [_slopes(lambda *at: self._function(*at)[axis], *place) for axis in range(len(place))]
            if len(place) == 2:
                return slopes[1][0] - slopes[0][1]
            turns = [slopes[(a + 2) % 3][(a + 1) % 3] - slopes[(a + 1) % 3][(a + 2) % 3] for a in range(3)]
            return np.sqrt(sum(turn**2 for turn in turns))
        if name == "heat_flux":
            return self._heat._field(name, *place)
        return self._fields(*place)[name]

    def save_csv(self, file):
        """Write the coordinates and all answers for every point of the original cloud."""
        shape = self.problem.geometry
        found = self._fields(*shape.points.T)
        table = np.column_stack([shape.points, *found.values()])
        np.savetxt(file, table, delimiter=",", header=",".join([*shape.axes, *found]), comments="", fmt="%.8g")


class MovingFlowResult(FlowResult):
    """How a flow, and its temperature if it was asked for, changes with time.

    moment(t) gives the answer at one moment, which can do all that the answer of a steady flow can.
    The largest error among all checked moments is in `errors`.
    """

    def _moment(self, t):
        end = self.problem.time
        return end if t is None else _inside("t", t, end)

    def moment(self, t=None):
        """The flow at one moment, by default the last one."""
        t, problem = self._moment(t), self.problem

        def everything(*place):
            return problem.everything(t, *place)

        heat = None
        if "temperature" in self.errors:
            heat = ShapeResult(problem._heated, lambda *place: everything(*place)[-1], self.errors["temperature"])
        found = FlowResult(problem, lambda *place: everything(*place)[: problem.geometry.dimensions + 1], heat, self.errors)
        found.history, found._heading = self.history, f"t = {t:.4g}"
        return found

    def at(self, x, y, z=None, t=None):
        """Everything known at one point and moment, by default the last one."""
        return self.moment(t).at(x, y, z)

    def _known(self):
        return self.moment()._known()

    def over_time(self, x, y, z=None, what=None, moments=101):
        """Moments and one quantity at a point, two arrays. what: "speed", "pressure", "temperature", "velocity_x" and so on."""
        what = what or "speed"
        if what not in self.at(x, y, z):
            fail("what", value=repr(what), known=", ".join(self.at(x, y, z)))
        place = [x, y] if z is None else [x, y, z]
        t = self.problem.time * np.linspace(0, 1, moments)
        return t, np.array([float(self.moment(now)._fields(*place)[what]) for now in t])

    def time_until(self, value, x, y, z=None, what=None):
        """When the temperature, or `what`, is first reached at a point, or None if that does not happen until the end."""
        value = number("value", value)
        t, u = self.over_time(x, y, z, what or ("temperature" if "temperature" in self.errors else "speed"), 201)
        u = u - value
        if u[0] == 0:
            return 0.0
        crossed = np.flatnonzero(u[1:] * u[0] <= 0)
        if not len(crossed):
            return None
        k = crossed[0]
        return float(t[k] + (t[k + 1] - t[k]) * u[k] / (u[k] - u[k + 1]))

    def plot(self, save=None, t=None, **look):
        """Draw one moment, by default the last. For the rest see plot() of a steady flow."""
        return self.moment(t).plot(save, **look)

    def plot_over_time(self, places, save=None, what=None, units=False):
        """A graph over time at one place or several: [(x, y), (x, y)]. what: as for over_time()."""
        from .drawing import draw_over_time

        places = [places] if np.ndim(places[0]) == 0 else list(places)
        return draw_over_time(self, places, save, units, what or "speed")

    def limits(self, what):
        """The lowest and the highest value from the start to the end."""
        if what not in self._limits:
            shape = self.problem.geometry
            places = shape.nodes[np.unique(shape.cells)].T
            # Fluid that is set going presses hard for a short time: that is left out, else nothing would be seen later.
            start = self.problem.starts_in / self.problem.time if what == "pressure" else 0
            found = [self.moment(self.problem.time * part)._field(what, *places) for part in np.linspace(start, 1, 13)]
            self._limits[what] = float(np.min(found)), float(np.max(found))
        return self._limits[what]

    def __init__(self, *known):
        super().__init__(*known)
        self._limits = {}

    def animate(self, save, frames=40, what="speed", **look):
        """Write a moving picture to a file such as "flow.gif". what and look: as for plot()."""
        from .drawing import animate_shape

        low, high = self.limits(what)
        animate_shape(self, save, frames, {"what": what, "low": low, "high": high} | look)

    def save_csv(self, file, t=None):
        """Write the coordinates and all answers for every point of the original cloud, at one moment or at eleven."""
        if t is not None:
            return self.moment(t).save_csv(file)
        shape, rows = self.problem.geometry, []
        for now in np.linspace(0, self.problem.time, 11):
            found = self.moment(now)._fields(*shape.points.T)
            rows.append(np.column_stack([shape.points, np.full(len(shape.points), now), *found.values()]))
        np.savetxt(file, np.concatenate(rows), delimiter=",", header=",".join([*shape.axes, "t", *found]), comments="", fmt="%.8g")

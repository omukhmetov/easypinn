"""What solve() returns: numbers, plots and an honest accuracy verdict."""

import numpy as np
import torch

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
    """Base class. `error` is a fraction (0.01 = 1%), `status` a word."""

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


class ShapeResult(Result):
    """Solution on a flat or solid shape from a CSV file.

    With sensors: found is the number that was looked for, classical the same by a
    classical method, margin its possible error (None with fewer than 3 sensors).
    """

    def __init__(self, problem, function, error):
        super().__init__(problem, function, error)
        self.found = problem.found
        self.classical = problem.classical if self.found is not None else None
        self.margin = problem.margin if self.found is not None else None

    def message(self):
        words = super().message()
        if self.found is None:
            return words
        found = text("found", name=self.problem.unknown_words(), value=f"{self.found:.4g}", classical=f"{self.classical:.4g}")
        found += text("few_sensors") if self.margin is None else text("margin", margin=f"{self.margin:.2g}")
        return f"{found}\n{words}"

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

    def plot(self, save=None, x=None, y=None, z=None):
        """Draw a color map. save="file.png" writes it to a file.

        A solid shape is drawn from outside and cut open. Choose the cut with
        x=..., y=... or z=...; by default it goes through the middle.
        """
        from .drawing import draw_flat, draw_solid

        cut = {axis: value for axis, value in (("x", x), ("y", y), ("z", z)) if value is not None}
        shape = self.problem.geometry
        if shape.dimensions == 2:
            figure, axes = draw_flat(self)
        else:
            if len(cut) > 1:
                fail("one_cut")
            figure, axes = draw_solid(self, *next(iter(cut.items()), (None, None)))
        return self._finish(figure, axes, save)

    def save_csv(self, file):
        """Write the coordinates and u for every point of the original cloud."""
        shape = self.problem.geometry
        table = np.column_stack([shape.points, self._evaluate(*shape.points.T)])
        np.savetxt(file, table, delimiter=",", header=",".join([*shape.axes, "u"]), comments="", fmt="%.8g")


class FlowResult(Result):
    """Velocity and pressure of a fluid, and its temperature if it was asked for.

    `errors` holds the error of each; `error` is the largest of them.
    """

    _names = ("velocity_x", "velocity_y", "speed", "pressure", "temperature")

    def __init__(self, problem, flow, heat, errors):
        super().__init__(problem, flow, max(errors.values()))
        self.errors = errors
        self._heat = heat

    def message(self):
        parts = ", ".join(f"{text('speed' if name == 'velocity' else name)} {percent(error)}" for name, error in self.errors.items())
        return f"{super().message()}\n{text('error_parts', parts=parts)}"

    def _fields(self, *place):
        place = np.broadcast_arrays(*(np.asarray(part, float) for part in place))
        u, v, p = (
            part.numpy().reshape(place[0].shape)
            for part in self._function(*(torch.tensor(part.ravel(), dtype=DTYPE) for part in place))
        )
        found = {"velocity_x": u, "velocity_y": v, "speed": np.hypot(u, v), "pressure": p}
        if self._heat:
            found["temperature"] = self._heat._evaluate(*place)
        return found

    def at(self, x, y):
        """Everything known at one point: {"velocity_x": ..., "pressure": ..., ...}."""
        shape = self.problem.geometry
        place = number("x", x), number("y", y)
        if not shape.contains(*place):
            fail("outside_shape", place=shape.place(place))
        return {name: float(value) for name, value in self._fields(*place).items()}

    def plot(self, save=None, what=None):
        """Draw color maps of the speed and the temperature. save="file.png" writes them to a file.

        what: one of "speed", "pressure", "temperature", "velocity_x", "velocity_y".
        """
        from .drawing import draw_fields

        known = [name for name in self._names if name != "temperature" or self._heat]
        if what is not None and what not in known:
            fail("what_to_draw", value=repr(what), known=", ".join(known))
        chosen = [what] if what else ["speed", "temperature" if self._heat else "pressure"]
        figure, axes = draw_fields(self, chosen)
        return self._finish(figure, axes, save)

    def save_csv(self, file):
        """Write the coordinates and all answers for every point of the original cloud."""
        shape = self.problem.geometry
        found = self._fields(*shape.points.T)
        table = np.column_stack([shape.points, *found.values()])
        np.savetxt(file, table, delimiter=",", header=",".join([*shape.axes, *found]), comments="", fmt="%.8g")

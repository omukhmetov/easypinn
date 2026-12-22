"""Pictures of shapes and of answers on them."""

import numpy as np

from .messages import fail, text

_LABELS = {"x": "position", "y": "position_y", "z": "position_z"}


def _show(figure, save):
    import matplotlib.pyplot as plt

    if save is not None:
        figure.savefig(save, dpi=150, bbox_inches="tight")
    elif plt.isinteractive() or plt.get_backend().lower() != "agg":
        plt.show()
    return figure


def _solid_axes(figure, place, shape):
    axes = figure.add_subplot(place, projection="3d", computed_zorder=False)
    low, high = shape.nodes.min(0), shape.nodes.max(0)
    axes.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
    axes.set_box_aspect(np.maximum(high - low, 0.15 * shape.size), zoom=0.85)
    axes.set(xlabel="x", ylabel="y", zlabel="z")
    axes.locator_params(nbins=4)
    return axes


def draw_groups(shape, labels, save):
    """Outline points colored by group."""
    import matplotlib.pyplot as plt

    colors = plt.get_cmap("tab10")
    if shape.dimensions == 2:
        figure, axes = plt.subplots(figsize=(7.4, 4.8), layout="constrained")
        axes.triplot(*shape.nodes.T, shape.cells, color="#d9d9d9", linewidth=0.5, zorder=0)
        axes.set_aspect("equal")
        axes.set_xlabel(text("position"))
        axes.set_ylabel(text("position_y"))
    else:
        figure = plt.figure(figsize=(8.4, 5), layout="constrained")
        axes = _solid_axes(figure, 111, shape)
    for number, (name, label) in enumerate(labels.items()):
        axes.scatter(*shape.points[shape.groups[name]].T, s=12, color=colors(number % 10), label=label)
    figure.legend(frameon=False, loc="outside right center")
    return _show(figure, save)


def _fine_mesh(shape):
    from matplotlib.tri import Triangulation, UniformTriRefiner

    return UniformTriRefiner(Triangulation(*shape.nodes.T, shape.cells)).refine_triangulation(subdiv=1)


def _draw_map(figure, axes, shape, triangles, values, label):
    from matplotlib.collections import LineCollection

    image = axes.tripcolor(triangles, values, cmap="viridis", shading="gouraud", rasterized=True)
    axes.add_collection(LineCollection(shape.nodes[shape.faces], colors="#333333", linewidths=0.8))
    figure.colorbar(image, ax=axes, label=label)
    axes.set_aspect("equal")
    axes.set_xlabel(text("position"))
    axes.set_ylabel(text("position_y"))


def draw_flat(result):
    import matplotlib.pyplot as plt

    shape = result.problem.geometry
    triangles = _fine_mesh(shape)
    figure, axes = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    values = result._evaluate(triangles.x, triangles.y)
    _draw_map(figure, axes, shape, triangles, values, text(result.problem._quantity))
    return figure, axes


def draw_fields(result, names):
    """One map for each name, with arrows along the flow on the map of the speed."""
    import matplotlib.pyplot as plt

    shape = result.problem.geometry
    triangles = _fine_mesh(shape)
    found = result._fields(triangles.x, triangles.y)
    width, height = np.ptp(shape.nodes, axis=0)
    wide = width > 1.3 * height
    rows, columns = (len(names), 1) if wide else (1, len(names))
    tall = np.clip(6 * height / width, 1.6, 6) + 0.9 if wide else 4.8
    size = (8, tall * rows) if wide else (5.6 * columns, tall)
    figure, places = plt.subplots(rows, columns, figsize=size, layout="constrained", squeeze=False)
    for axes, name in zip(places.flat, names):
        _draw_map(figure, axes, shape, triangles, found[name], text(name))
        if name == "speed":
            step = max(width, height) / 22
            low, high = shape.nodes.min(0), shape.nodes.max(0)
            x, y = np.meshgrid(*(np.arange(a + step / 2, b, step) for a, b in zip(low, high)))
            inside = shape.contains(x, y)
            flow = result._fields(x[inside], y[inside])
            axes.quiver(x[inside], y[inside], flow["velocity_x"], flow["velocity_y"], color="white",
                        angles="xy", scale_units="xy", scale=found["speed"].max() / step / 1.1, width=0.003)
    return figure, places.flat[0]


def draw_solid(result, axis, value):
    """The shape from outside, and a cut through it."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    shape = result.problem.geometry
    low, high = shape.nodes.min(0), shape.nodes.max(0)
    if axis is None:
        axis = shape.axes[int(np.argmin(high - low))]
    k = shape.axes.index(axis)
    if value is None:
        value = float(low[k] + high[k]) / 2
    i, j = (n for n in range(3) if n != k)
    across, up = np.linspace(low[i], high[i], 220), np.linspace(low[j], high[j], 220)
    place = [None] * 3
    place[i], place[j] = np.meshgrid(across, up)
    place[k] = np.full_like(place[i], float(value))
    inside = shape.contains(*place)
    if not inside.any():
        fail("cut_misses", axis=axis, value=value, low=f"{low[k]:.4g}", high=f"{high[k]:.4g}")
    cut = np.where(inside, result._evaluate(*place), np.nan)
    skin = result._evaluate(*shape.nodes[shape.faces].mean(1).T)

    figure = plt.figure(figsize=(11, 4.8), layout="constrained")
    colors = plt.Normalize(min(np.nanmin(cut), skin.min()), max(np.nanmax(cut), skin.max()))
    outside = _solid_axes(figure, 121, shape)
    faces = Poly3DCollection(shape.nodes[shape.faces], rasterized=True)
    paint = plt.get_cmap("viridis")(colors(skin))
    faces.set_facecolor(paint)
    faces.set_edgecolor(paint)
    faces.set_linewidth(0.3)
    outside.add_collection3d(faces)

    axes = figure.add_subplot(122)
    image = axes.pcolormesh(across, up, cut, cmap="viridis", norm=colors, rasterized=True)
    axes.set_aspect("equal")
    axes.set_xlabel(text(_LABELS[shape.axes[i]]))
    axes.set_ylabel(text(_LABELS[shape.axes[j]]))
    axes.set_title(text("cut_title", axis=axis, value=f"{float(value):.4g}"))
    figure.colorbar(image, ax=axes, label=text(result.problem._quantity))
    return figure, axes

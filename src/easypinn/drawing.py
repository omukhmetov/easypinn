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


def _solid_axes(figure, place, shape, units):
    axes = figure.add_subplot(place, projection="3d", computed_zorder=False)
    low, high = shape.nodes.min(0), shape.nodes.max(0)
    axes.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
    axes.set_box_aspect(np.maximum(high - low, 0.15 * shape.size), zoom=0.78)
    axes.set(**{f"{axis}label": f"{axis}, {text('unit_position')}" if units else axis for axis in "xyz"})
    axes.locator_params(nbins=4)
    return axes


def draw_groups(shape, labels, save, units=False):
    """Outline points colored by group."""
    import matplotlib.pyplot as plt

    colors = plt.get_cmap("tab10")
    if shape.dimensions == 2:
        figure, axes = plt.subplots(figsize=(7.4, 4.8), layout="constrained")
        axes.triplot(*shape.nodes.T, shape.cells, color="#d9d9d9", linewidth=0.5, zorder=0)
        axes.set_aspect("equal")
        axes.set_xlabel(_axis("x", {"units": units}))
        axes.set_ylabel(_axis("y", {"units": units}))
    else:
        figure = plt.figure(figsize=(8.4, 5), layout="constrained")
        axes = _solid_axes(figure, 111, shape, units)
    for number, (name, label) in enumerate(labels.items()):
        axes.scatter(*shape.points[shape.groups[name]].T, s=12, color=colors(number % 10), label=label)
    figure.legend(frameon=False, loc="outside right center")
    return _show(figure, save)


def draw_training_points(shape, places, save, units=False):
    """Where the network will be asked to satisfy the equation."""
    import matplotlib.pyplot as plt

    dot = float(np.clip(9 * (1200 / len(places)) ** 0.5, 1.5, 14))
    if shape.dimensions == 2:
        from matplotlib.collections import LineCollection

        figure, axes = plt.subplots(figsize=(7.4, 4.8), layout="constrained")
        axes.scatter(*places.T, s=dot, color="#46307e", linewidths=0)
        axes.add_collection(LineCollection(shape.nodes[shape.faces], colors="#333333", linewidths=1.2))
        axes.set_aspect("equal")
        axes.set_xlabel(_axis("x", {"units": units}))
        axes.set_ylabel(_axis("y", {"units": units}))
    else:
        figure = plt.figure(figsize=(8.4, 5), layout="constrained")
        axes = _solid_axes(figure, 111, shape, units)
        axes.scatter(*places.T, s=dot, color="#46307e", linewidths=0, alpha=0.6, depthshade=False)
        axes.scatter(*shape.nodes[np.unique(shape.faces)].T, s=1.5, color="#9a9a9a", linewidths=0)
    axes.set_title(text("training_points", count=len(places)), fontsize=11)
    return _show(figure, save)


def _fine_mesh(shape):
    from matplotlib.tri import Triangulation, UniformTriRefiner

    rough = Triangulation(*shape.nodes.T, shape.cells)
    return UniformTriRefiner(rough).refine_triangulation(subdiv=1 if len(shape.cells) > 4000 else 2)


def _limits(values, low, high):
    least, most = float(np.nanmin(values)), float(np.nanmax(values))
    least, most = least if low is None else low, most if high is None else high
    if not least < most:
        if low is not None or high is not None:
            fail("bad_limits", low=f"{least:.4g}", high=f"{most:.4g}")
        middle = 1e-6 * max(abs(least), 1e-12)  # the same value everywhere
        least, most = least - middle, most + middle
    return least, most


def _steps(view, values, levels, low, high):
    """Borders between the bands, or values of the lines: round numbers unless a count is given."""
    from matplotlib.ticker import MaxNLocator

    low, high = _limits(values, low, high)
    if levels:
        return np.linspace(low, high, levels + 1) if view == "bands" else np.linspace(low, high, levels + 2)[1:-1]
    steps = MaxNLocator(12, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
    if view == "bands":
        return np.unique(np.clip(steps, low, high))
    return steps[(steps > low) & (steps < high)]


def _paint(figure, axes, surface, values, label, look):
    """Color map, bands or lines of equal value on one flat picture.

    surface: a triangulation, or the two edges of a rectangular grid.
    """
    grid = isinstance(surface, tuple)
    low, high = _limits(values, look["low"], look["high"])
    beyond = {(0, 0): "neither", (1, 0): "min", (0, 1): "max", (1, 1): "both"}[
        int(np.nanmin(values) < low), int(np.nanmax(values) > high)
    ]
    colors = {"cmap": look["colors"], "vmin": low, "vmax": high}
    place = (*surface, np.ma.masked_invalid(values)) if grid else (surface, values)
    view = look["view"]
    if view == "bands":
        steps = _steps(view, values, look["levels"], look["low"], look["high"])
        image = (axes.contourf if grid else axes.tricontourf)(*place, levels=steps, extend=beyond, cmap=look["colors"])
    elif view == "lines":
        steps = _steps(view, values, look["levels"], look["low"], look["high"])
        image = (axes.contour if grid else axes.tricontour)(*place, levels=steps, linewidths=1.4, **colors)
        axes.clabel(image, fontsize=8, colors="#222222", inline_spacing=2)
        from matplotlib.cm import ScalarMappable

        image = ScalarMappable(image.norm, image.cmap)
    elif grid:
        image = axes.pcolormesh(*place, rasterized=True, **colors)
    else:
        image = axes.tripcolor(*place, shading="gouraud", rasterized=True, **colors)
    bar = {} if view == "bands" else {"extend": beyond}
    figure.colorbar(image, ax=axes, label=label, **bar)


def _finish_map(axes, shape, look):
    from matplotlib.collections import LineCollection

    if look["points"]:
        axes.triplot(*shape.nodes.T, shape.cells, color="#ffffff" if look["view"] != "lines" else "#b8b8b8", linewidth=0.35, alpha=0.7)
        axes.plot(*shape.nodes.T, ".", color="#222222", markersize=1.8)
    axes.add_collection(LineCollection(shape.nodes[shape.faces], colors="#333333", linewidths=0.8))
    low, high = shape.nodes.min(0), shape.nodes.max(0)
    edge = 0.01 * shape.size
    axes.set(xlim=(low[0] - edge, high[0] + edge), ylim=(low[1] - edge, high[1] + edge), aspect="equal")
    axes.set_xlabel(_axis("x", look))
    axes.set_ylabel(_axis("y", look))
    if np.ptp(axes.get_xlim()) < 0.1:
        axes.locator_params(axis="x", nbins=5)  # the numbers are long there


def _axis(axis, look):
    return text(_LABELS[axis]) + (f", {text('unit_position')}" if look["units"] else "")


def _arrows(axes, result, look, colored):
    """Arrows along the flow (or along the heat): all of one color, or longer and colored by strength."""
    shape = result.problem.geometry
    low, high = shape.nodes.min(0), shape.nodes.max(0)
    step = float(max(high - low)) / (34 if colored else 22)
    x, y = np.meshgrid(*(np.arange(a + step / 2, b, step) for a, b in zip(low, high)))
    inside = shape.contains(x, y)
    x, y = x[inside], y[inside]
    along, up = result._vector(x, y)
    size = np.hypot(along, up)
    if not colored:
        return axes.quiver(x, y, along, up, color="white", angles="xy", scale_units="xy",
                           scale=(size.max() or 1) / step / 1.1, width=0.003)
    # The slowest arrows still need a visible direction.
    least, most = _limits(size, look["low"], look["high"])
    length = (0.35 + 0.65 * np.clip(size / (size.max() or 1), 0, 1)) * step * 1.15 / np.where(size > 0, size, 1)
    return axes.quiver(x, y, along * length, up * length, size, cmap=look["colors"], clim=(least, most), angles="xy",
                       scale_units="xy", scale=1, width=0.0026, headwidth=4)


def _streams(axes, result, look):
    shape = result.problem.geometry
    low, high = shape.nodes.min(0), shape.nodes.max(0)
    count = np.maximum((240 * (high - low) / max(high - low)).astype(int), 40)
    across, up = (np.linspace(a, b, n) for a, b, n in zip(low, high, count))
    x, y = np.meshgrid(across, up)
    inside = shape.contains(x, y)
    parts = []
    for part in result._vector(x[inside], y[inside]):
        whole = np.full(x.shape, np.nan)
        whole[inside] = part
        parts.append(np.ma.masked_invalid(whole))
    wide = (high - low) / max(high - low)
    axes.streamplot(across, up, *parts, density=tuple(np.maximum(2.0 * wide, 0.5)), color="white", linewidth=0.8,
                    arrowsize=0.8, broken_streamlines=True)


def draw_maps(result, names, look):
    """One flat map for each name, in the chosen view."""
    import matplotlib.pyplot as plt

    shape = result.problem.geometry
    triangles = _fine_mesh(shape)
    width, height = np.ptp(shape.nodes, axis=0)
    wide = width > 1.3 * height
    rows, columns = (len(names), 1) if wide else (1, len(names))
    tall = np.clip(6 * height / width, 1.6, 6) + 0.9 if wide else 4.8
    if getattr(result, "_heading", None) and rows > 1:
        tall += 0.4  # the moment needs a line of its own above each map
    size = (8, tall * rows) if wide else (5.6 * columns + 0.6, tall)
    figure, places = plt.subplots(rows, columns, figsize=size, layout="constrained", squeeze=False)
    for axes, name in zip(places.flat, names):
        label = result._label(name, look["units"])
        if look["view"] == "arrows":
            figure.colorbar(_arrows(axes, result, look, True), ax=axes, label=label)
        else:
            values = result._field(name, triangles.x, triangles.y)
            _paint(figure, axes, triangles, values, label, look)
        _finish_map(axes, shape, look)
        if look["view"] == "streams":
            _streams(axes, result, look)
        elif look["view"] == "map" and name == "speed":
            _arrows(axes, result, look, False)
    return figure, list(places.flat)


def cut_place(shape, axis, value):
    """Axis and position of the cut; without them, through the middle of the thinnest side."""
    low, high = shape.nodes.min(0), shape.nodes.max(0)
    if axis is None:
        axis = shape.axes[int(np.argmin(high - low))]
    k = shape.axes.index(axis)
    return k, float(low[k] + high[k]) / 2 if value is None else float(value)


def cut_values(result, name, k, value, count):
    """The answer on a flat cut: positions along its two axes, values (nan outside the shape)."""
    shape = result.problem.geometry
    low, high = shape.nodes.min(0), shape.nodes.max(0)
    i, j = (n for n in range(3) if n != k)
    across, up = np.linspace(low[i], high[i], count), np.linspace(low[j], high[j], count)
    place = [None] * 3
    place[i], place[j] = np.meshgrid(across, up)
    place[k] = np.full_like(place[i], value)
    inside = shape.contains(*place)
    if not inside.any():
        fail("cut_misses", axis=shape.axes[k], value=value, low=f"{low[k]:.4g}", high=f"{high[k]:.4g}")
    cut = np.full(inside.shape, np.nan)
    cut[inside] = result._field(name, *(part[inside] for part in place))
    return across, up, cut


def draw_solid(result, name, axis, value, look):
    """The shape from outside, and a cut through it."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    shape = result.problem.geometry
    k, value = cut_place(shape, axis, value)
    i, j = (n for n in range(3) if n != k)
    across, up, cut = cut_values(result, name, k, value, 220)
    skin = result._field(name, *shape.nodes[shape.faces].mean(1).T)

    figure = plt.figure(figsize=(11, 4.8), layout="constrained")
    low, high = _limits(np.concatenate([cut[np.isfinite(cut)], skin]), look["low"], look["high"])
    look = {**look, "low": low, "high": high}
    outside = _solid_axes(figure, 121, shape, look["units"])
    outside.view_init(look["tilt"], look["turn"])
    faces = Poly3DCollection(shape.nodes[shape.faces], rasterized=True)
    paint = plt.get_cmap(look["colors"])(plt.Normalize(low, high)(skin))
    faces.set_facecolor(paint)
    faces.set_edgecolor("#444444" if look["points"] else paint)
    faces.set_linewidth(0.3)
    outside.add_collection3d(faces)

    axes = figure.add_subplot(122)
    _paint(figure, axes, (across, up), cut, result._label(name, look["units"]), look)
    axes.set_aspect("equal")
    axes.set_xlabel(_axis(shape.axes[i], look))
    axes.set_ylabel(_axis(shape.axes[j], look))
    where = f"{value:.4g}" + (f" {text('unit_position')}" if look["units"] else "")
    axes.set_title(text("cut_title", axis=shape.axes[k], value=where))
    return figure, [axes]


def solid_model(result, name, axis, value, colors, low=None, high=None):
    """The surface and a cut as plain numbers, for a page that can turn them."""
    import matplotlib.pyplot as plt

    shape = result.problem.geometry
    k, value = cut_place(shape, axis, value)
    across, up, cut = cut_values(result, name, k, value, 70)
    used, faces = np.unique(shape.faces, return_inverse=True)
    skin = result._field(name, *shape.nodes[used].T)
    low, high = _limits(np.concatenate([cut[np.isfinite(cut)], skin]), low, high)
    return {
        "nodes": shape.nodes[used].round(9).tolist(), "faces": faces.reshape(shape.faces.shape).tolist(),
        "values": [float(f"{v:.6g}") for v in skin], "axis": k, "at": value,
        "across": across.tolist(), "up": up.tolist(),
        "cut": [[None if np.isnan(v) else float(f"{v:.6g}") for v in row] for row in cut],
        "low": low, "high": high, "warning": result._warning(name), "label": result._label(name, True),
        "colors": (plt.get_cmap(colors)(np.linspace(0, 1, 64))[:, :3] * 255).round().astype(int).tolist(),
    }


def _curve_axes(look):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(8, 4.4), layout="constrained")
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#e4e4e4", linewidth=0.7)
    unit = f", {text('unit_position')}" if look["units"] else ""
    return figure, axes, unit


def draw_line(result, name, start, end, look):
    """A graph along a straight line; it is broken where the line leaves the shape."""
    shape = result.problem.geometry
    low, high = shape.nodes.min(0), shape.nodes.max(0)
    if start is None or end is None:
        # Along the longest side, through a place that is certainly not in a hole.
        middle = shape.nodes[shape.cells].mean(1)
        middle = middle[((middle - (low + high) / 2) ** 2).sum(1).argmin()]
        k = int(np.argmax(high - low))
        usual = [np.where(np.arange(len(low)) == k, side, middle) for side in (low, high)]
        start, end = usual[0] if start is None else start, usual[1] if end is None else end
    start, end = np.array(start, float), np.array(end, float)
    if start.shape != low.shape or end.shape != low.shape or not np.linalg.norm(end - start) > 0:
        fail("bad_line", axes=", ".join(shape.axes))
    share = np.linspace(0, 1, 601)
    places = start + share[:, None] * (end - start)
    # A line right on the outline would be lost to rounding.
    inside = shape.contains(*places.T)
    if not inside.any():
        fail("line_misses", start=shape.place(start), end=shape.place(end))
    values = np.full(len(share), np.nan)
    values[inside] = result._field(name, *places[inside].T)
    figure, axes, unit = _curve_axes(look)
    axes.plot(share * np.linalg.norm(end - start), values, color="#46307e", linewidth=2)
    axes.set_xlabel(text("along_line", start=shape.place(start), end=shape.place(end)) + unit)
    axes.set_ylabel(result._label(name, look["units"]))
    axes.set_xlim(0, np.linalg.norm(end - start))
    if look["low"] is not None or look["high"] is not None:
        axes.set_ylim(_limits(values, look["low"], look["high"]))
    return figure, [axes]


def draw_over_time(result, places, save, units, what="temperature"):
    """What happens at some places from the start to the end."""
    colors = ("#46307e", "#1b8a7d", "#b8621b", "#8a2b4f", "#4b6a9b", "#6b6b1f")
    if len(places) > len(colors):
        fail("many_places", most=len(colors))
    figure, axes, _ = _curve_axes({"units": units})
    for place, color in zip(places, colors):
        t, u = result.over_time(*place, **({} if what == "temperature" else {"what": what}))
        axes.plot(t, u, color=color, linewidth=2, label=result.problem.geometry.place(place))
    axes.set_xlim(0, result.problem.time)
    axes.set_xlabel(text("time_axis") + (f", {text('unit_time')}" if units else ""))
    axes.set_ylabel(result._label(what, units))
    if len(places) > 1:
        axes.legend(frameon=False)
    else:
        axes.set_title(result.problem.geometry.place(places[0]))
    words, color = result._warning(what)
    if words:
        axes.set_title("\n".join(filter(None, (axes.get_title(), words))), color=color, fontsize=10)
    return _show(figure, save)


def animate_shape(result, save, frames, look):
    """One picture after another, from the start to the end."""
    import io

    import matplotlib.pyplot as plt
    from PIL import Image

    pictures = []
    for t in np.linspace(0, result.problem.time, frames):
        file = io.BytesIO()
        plt.close(result.moment(t).plot(file, **look))
        picture = Image.open(file).convert("RGB")
        size = pictures[0].size if pictures else (720, round(720 * picture.height / picture.width))
        pictures.append(picture.resize(size, Image.LANCZOS))
    pictures[0].save(save, format="GIF", save_all=True, append_images=pictures[1:], duration=[80] * (frames - 1) + [1500], loop=0)


def _chains(faces):
    """Edges joined into lines from end to end; a closed one ends where it begins."""
    near = {}
    for a, b in faces.tolist():
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    out = []
    for node in sorted(near, key=lambda n: len(near[n]) != 1):  # loose ends first
        while near[node]:
            chain = [node]
            while near[chain[-1]]:
                following = near[chain[-1]].pop()
                near[following].remove(chain[-1])
                chain.append(following)
            out.append(chain)
    return out


def draw_wall(result, name, group, look):
    """A graph along one group of the outline. Heat flux: how much enters through it."""
    shape = result.problem.geometry
    if shape.dimensions != 2:
        fail("flat_wall_only")
    if group is None:
        group = max(shape.groups, key=lambda g: len(shape.groups[g]))
    if group not in shape.groups:
        fail("unknown_group", group=group, groups=", ".join(shape.groups))
    own = np.isin(shape.faces, shape.groups[group]).all(1)
    if not own.any():
        fail("no_wall", group=group)
    figure, axes, unit = _curve_axes(look)
    colors = ["#46307e", "#c2571a", "#14694a", "#9c2f6e", "#3b78a8", "#6b6b6b"]
    chains = sorted(_chains(shape.faces[own]), key=len, reverse=True)[:6]
    outward = {frozenset(face): normal for face, normal in zip(shape.faces.tolist(), shape.normals)}
    for number, chain in enumerate(chains):
        spots = shape.nodes[chain]
        if chain[0] == chain[-1]:  # a closed body: start from its left end
            ring, first = chain[:-1], int(np.argmin(spots[:-1, 0]))
            chain = ring[first:] + ring[:first] + [ring[first]]
            spots = shape.nodes[chain]
        steps = np.linalg.norm(np.diff(spots, axis=0), axis=1)
        share = (np.arange(4) + 0.5) / 4
        along = (np.concatenate([[0], np.cumsum(steps)[:-1]])[:, None] + share * steps[:, None]).ravel()
        places = (spots[:-1, None] + share[:, None] * np.diff(spots, axis=0)[:, None]).reshape(-1, 2)
        if name == "heat_flux":
            normals = np.repeat([outward[frozenset((a, b))] for a, b in zip(chain[:-1], chain[1:])], 4, axis=0)
            values = -(np.stack(result._heat_flow(*places.T), 1) * normals).sum(1)
        else:
            values = result._field(name, *places.T)
        axes.plot(along, values, color=colors[number], linewidth=2,
                  label=text("wall_from", place=shape.place(spots[0])))
    axes.set_xlabel(text("along_wall", group=group) + unit)
    axes.set_ylabel(result._label("wall_flux" if name == "heat_flux" else name, look["units"]))
    axes.set_xlim(left=0)
    if look["low"] is not None or look["high"] is not None:
        axes.set_ylim(_limits(axes.dataLim.get_points()[:, 1], look["low"], look["high"]))
    axes.legend(frameon=False, loc="best")
    return figure, [axes]


# Each condition keeps its color on every graph.
_RESIDUAL_COLORS = {
    "equation": "#257de0", "forces": "#257de0", "outline": "#f47230", "flux": "#00b894", "passes": "#00b894",
    "sensors": "#f2a600", "leaves": "#f2a600", "warmth": "#c2408c", "leaves_warm": "#7a6a4f",
}


def network_name(network):
    """temperature@2 is the network for the second stage in time."""
    name, _, stage = network.partition("@")
    return text(f"network_{name}") + (f", {text('stage_in_time', number=stage)}" if stage else "")


def draw_convergence(histories, save):
    """The loss and the residuals of every network at each step, on scales where each line up is ten times more."""
    import matplotlib.pyplot as plt

    figure, table = plt.subplots(len(histories), 2, figsize=(11, 0.4 + 3.7 * len(histories)), layout="constrained", squeeze=False)
    for row, (network, history) in zip(table, histories.items()):
        steps, stages = history.steps, history.stages
        lines = [[("loss", history.loss, "#46307e")], [
            # Forces and heat are the same color, unless one network has both.
            (name, values, "#8e5bd0" if name == "equation" and "forces" in history.residuals else _RESIDUAL_COLORS[name])
            for name, values in history.residuals.items()
        ]]
        for axes, kind, title, group in zip(row, ("loss", "residual"), ("convergence_loss", "convergence_residuals"), lines):
            for name, values, color in group:
                label = None
                if kind == "residual":
                    label = text(f"residual_outline_{network.partition('@')[0]}" if name == "outline" else f"residual_{name}")
                axes.plot(steps, [value if value > 0 else np.nan for value in values], color=color, linewidth=1.6, label=label)
            axes.set_yscale("log")
            axes.set_title(f"{network_name(network)}\n{text(title)}" if len(histories) > 1 else text(title), fontsize=10, loc="left", pad=20)
            axes.set_xlabel(text("convergence_step"))
            axes.set_xlim(steps[0], max(steps[-1], steps[0] + 1))
            axes.grid(axis="y", color="#e7e7e7", linewidth=0.8)
            axes.spines[["top", "right"]].set_visible(False)
            if kind in history.targets:
                axes.axhline(history.targets[kind], color="#666666", linewidth=1, linestyle="--")
                axes.annotate(text("target"), (0, history.targets[kind]), xycoords=("axes fraction", "data"), xytext=(3, 3),
                              textcoords="offset points", fontsize=8.5, color="#666666")
            # Where one stage of the training ends and the next one begins.
            starts = [i for i in range(len(stages)) if i == 0 or stages[i] != stages[i - 1]]
            for number, start in enumerate(starts):
                if number:
                    axes.axvline(steps[start], color="#c2c2c2", linewidth=0.9, zorder=0)
                axes.annotate(text(f"stage_{stages[start]}"), (steps[start], 1), xycoords=("data", "axes fraction"), xytext=(2, 4),
                              textcoords="offset points", fontsize=8.5, color="#666666")
        row[1].legend(frameon=False, fontsize=9)
    return _show(figure, save)

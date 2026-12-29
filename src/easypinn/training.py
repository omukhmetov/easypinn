"""The neural network and its training. Users never need to touch this file.

This is a classical PINN: a multilayer network whose weights are all trained
to make the equation hold at many random points. Adam and L-BFGS look only at the
slope of the total miss. Newton's steps (Levenberg-Marquardt) look at how every
point answers to every weight; a step costs more, but far fewer are needed.
"""

import contextlib
import math
import numbers
from dataclasses import dataclass, replace

import torch

from .history import History
from .inputs import DTYPE
from .inputs import number as check_number
from .messages import fail


def _tanh(h):
    value = torch.tanh(h)
    slope = 1 - value**2
    return value, slope, -2 * value * slope, slope * (6 * value**2 - 2)


def _sin(h):
    value = torch.sin(h)
    slope = torch.cos(h)
    return value, slope, -value, -slope


def _swish(h):
    gate = torch.sigmoid(h)
    change = gate * (1 - gate)
    tilt = 1 - 2 * gate
    third = change * (3 * tilt + h * (tilt**2 - 2 * change))
    return h * gate, gate + h * change, change * (2 + h * tilt), third


# Each gives the value and its first three derivatives.
ACTIVATIONS = {"tanh": _tanh, "sin": _sin, "swish": _swish}


@dataclass(frozen=True)
class Settings:
    layers: int
    neurons: int
    points: int
    adam_steps: int
    lbfgs_steps: int
    learning_rate: float = 5e-3
    activation: str = "tanh"
    newton_steps: int = 0
    stop_loss: float = None
    stop_residual: float = None
    device: str = "cpu"


QUALITY = {
    "fast": Settings(layers=3, neurons=24, points=700, adam_steps=300, lbfgs_steps=700),
    "normal": Settings(layers=3, neurons=32, points=1200, adam_steps=500, lbfgs_steps=1800),
    "high": Settings(layers=4, neurons=40, points=2500, adam_steps=1000, lbfgs_steps=6000),
}
# For the flow, whose equation is not linear.
FLOW_QUALITY = {
    "fast": Settings(layers=3, neurons=24, points=1200, adam_steps=0, lbfgs_steps=0, newton_steps=60),
    "normal": Settings(layers=3, neurons=32, points=2500, adam_steps=0, lbfgs_steps=0, newton_steps=100),
    "high": Settings(layers=4, neurons=36, points=4000, adam_steps=0, lbfgs_steps=0, newton_steps=200),
}
# The same while it changes with time: for each stage, and the points are shared by its moments.
MOVING_FLOW_QUALITY = {
    "fast": replace(FLOW_QUALITY["fast"], points=3000, newton_steps=40),
    "normal": replace(FLOW_QUALITY["normal"], points=4000, newton_steps=50),
    "high": replace(FLOW_QUALITY["high"], points=8000, newton_steps=100),
}
# In a solid shape each point costs more and there are more unknowns.
SOLID_FLOW_QUALITY = {
    "fast": Settings(layers=3, neurons=24, points=1200, adam_steps=0, lbfgs_steps=0, newton_steps=25),
    "normal": Settings(layers=3, neurons=26, points=1500, adam_steps=0, lbfgs_steps=0, newton_steps=60),
    "high": Settings(layers=3, neurons=34, points=2800, adam_steps=0, lbfgs_steps=0, newton_steps=100),
}
# The same while it changes with time: for each stage, and the points are shared by its moments.
MOVING_SOLID_FLOW_QUALITY = {
    "fast": replace(SOLID_FLOW_QUALITY["fast"], points=1500),
    "normal": replace(SOLID_FLOW_QUALITY["normal"], points=1500, newton_steps=50),
    "high": replace(SOLID_FLOW_QUALITY["high"], points=3000, newton_steps=100),
}
# For the heat that the flow carries.
HEAT_QUALITY = {
    "fast": replace(FLOW_QUALITY["fast"], newton_steps=30),
    "normal": replace(FLOW_QUALITY["normal"], newton_steps=60),
    "high": replace(FLOW_QUALITY["high"], newton_steps=120),
}
SOLID_HEAT_QUALITY = {
    "fast": replace(SOLID_FLOW_QUALITY["fast"], newton_steps=20),
    "normal": replace(SOLID_FLOW_QUALITY["normal"], newton_steps=35),
    "high": replace(SOLID_FLOW_QUALITY["high"], newton_steps=60),
}
# The same while it changes with time: the points are shared by several moments.
SOLID_HEATING_QUALITY = {
    "fast": replace(SOLID_HEAT_QUALITY["fast"], points=2000),
    "normal": replace(SOLID_HEAT_QUALITY["normal"], points=4000),
    "high": replace(SOLID_HEAT_QUALITY["high"], points=7000),
}
ROUGH = torch.float32  # digits enough for the slopes that guide Newton's steps
_REFRESH = 5  # after so many of Newton's steps the points are drawn again


def settings_for(quality, manual, usual=None):
    """The chosen quality, with the numbers the user set by hand put on top."""
    usual = usual or QUALITY
    if not isinstance(quality, str) or quality not in usual:
        fail("quality", value=repr(quality))
    for name, value in manual.items():
        if name in ("learning_rate", "stop_loss", "stop_residual"):
            if value is not None or name == "learning_rate":
                check_number(name, value, positive=True)
            continue
        if name == "device":
            find_device(value)
            continue
        if name == "activation":
            if value not in ACTIVATIONS:
                fail("activation", value=repr(value), known=", ".join(ACTIVATIONS))
            continue
        least = 0 if name.endswith("_steps") else 1
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < least:
            fail("whole_number", name=name, least=least, value=repr(value))
    settings = replace(usual[quality], **manual)
    if settings.adam_steps + settings.lbfgs_steps + settings.newton_steps == 0:
        fail("no_steps")
    return settings


def find_device(name):
    """Where to compute: "cpu" is the processor, "gpu" an NVIDIA graphics card. Says what is missing if it is not there."""
    if name == "cpu":
        return torch.device("cpu")
    if name != "gpu":
        fail("device", value=repr(name))
    if not torch.cuda.is_available():
        fail("no_card_support" if torch.version.cuda is None else "no_card")
    return torch.device("cuda")


class Network(torch.nn.Module):
    """A multilayer network. Inputs run from 0 to 1.

    With one output the results are plain rows of numbers; with several, each
    output has its own column.
    """

    def __init__(self, settings, waviness=(1.0, 1.0), outputs=1):
        super().__init__()
        # Further inputs that follow from the place: more(places) gives them and their derivatives.
        self.more = None
        self.activation = ACTIVATIONS[settings.activation]
        # Stretching a wavy input makes fast oscillations as easy as slow ones.
        self.register_buffer("stretch", torch.tensor(waviness, dtype=DTYPE))
        sizes = [len(waviness)] + [settings.neurons] * settings.layers + [outputs]
        self.layers = torch.nn.ModuleList(
            torch.nn.Linear(a, b, dtype=DTYPE) for a, b in zip(sizes, sizes[1:])
        )
        for layer in self.layers:
            torch.nn.init.xavier_normal_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
        # Start from zero: before training the answer is just its known part.
        torch.nn.init.zeros_(self.layers[-1].weight)

    def forward(self, *inputs):
        h = (2 * torch.stack(inputs, dim=1) - 1) * self.stretch[: len(inputs)]
        if self.more is not None:
            h = torch.cat([h, self.more.value(torch.stack(inputs, dim=1))], 1)
        for layer in self.layers[:-1]:
            h = self.activation(layer(h))[0]
        return self._shape(self.layers[-1](h))

    @staticmethod
    def _shape(out):
        return out[..., 0] if out.shape[-1] == 1 else out

    def with_derivatives(self, *inputs):
        """Output, its first derivative along each input, then the second ones.

        They are carried through the layers by the chain rule, which is several
        times faster than asking autograd for second derivatives.
        """
        h = (2 * torch.stack(inputs, dim=1) - 1) * self.stretch
        count = len(inputs)
        firsts = 2 * torch.diag(self.stretch)[:, None, :].expand(count, *h.shape)
        seconds = torch.zeros_like(firsts)
        for number, layer in enumerate(self.layers):
            h, firsts, seconds = layer(h), firsts @ layer.weight.T, seconds @ layer.weight.T
            if number < len(self.layers) - 1:
                h, slope, bend, _ = self.activation(h)
                seconds = bend * firsts**2 + slope * seconds
                firsts = slope * firsts
        return [self._shape(h), *self._shape(firsts), *self._shape(seconds)]

    def _entry(self, inputs, bends=True):
        """What the first layer sees, and its derivatives by each input and, with bends, each pair of them."""
        count = len(inputs)
        plain = (2 * torch.stack(inputs, dim=1) - 1) * self.stretch[:count]
        d = torch.zeros(count + bends * count * (count + 1) // 2, *plain.shape, dtype=DTYPE)
        d[range(count), :, range(count)] = 2 * self.stretch[:count, None]
        if self.more is None:
            return plain, d
        value, slopes = self.more(torch.stack(inputs, dim=1))
        return torch.cat([plain, value], 1), torch.cat([d, slopes[: len(d)]], 2)

    def with_second_derivatives(self, *inputs):
        """Output and its derivatives, a column for each output.

        In order: by each input, then the second ones by each pair, such as x, y, xx, xy, yy.
        """
        return self._look(inputs, True)

    def with_slopes(self, *inputs):
        """The same without the second derivatives, in half the time."""
        return self._look(inputs, False)

    def _look(self, inputs, bends):
        count = len(inputs)
        h, d = self._entry(inputs, bends)
        for number, layer in enumerate(self.layers):
            h, d = layer(h), d @ layer.weight.T
            if number < len(self.layers) - 1:
                h, slope, bend, _ = self.activation(h)
                d = slope * d + _products(d, bend, count) if bends else slope * d
        return h, d


def _products(d, bend, count):
    """What the chain rule adds to the second derivatives."""
    bent = [bend * part for part in d[:count]]
    none = torch.zeros_like(bent[0])
    return torch.stack([none] * count + [bent[i] * d[j] for i in range(count) for j in range(i, count)])


class _Separate:
    """The same network with its own copy of the weights for every few places in a row.

    One backward pass then tells for each of these groups apart how its miss
    depends on the weights. `copies` keeps them after the network was asked.
    """

    def __init__(self, network, together):
        self._network, self._together, self.copies = network, together, None

    def with_second_derivatives(self, *inputs):
        return self._look(inputs, True)

    def with_slopes(self, *inputs):
        return self._look(inputs, False)

    def _look(self, inputs, bends):
        network, together = self._network, self._together
        axes, count = len(inputs), len(inputs[0]) // together
        kinds = axes + bends * axes * (axes + 1) // 2
        self.copies = copies = [
            part.detach().to(ROUGH).expand(count, *part.shape).clone().requires_grad_() for part in network.parameters()
        ]
        # Here groups come first and derivatives second, as batches of matrices.
        h, d = network._entry(inputs, bends)
        h = h.to(ROUGH).unflatten(0, (count, together))
        d = d.to(ROUGH).unflatten(1, (count, together)).transpose(0, 1)
        for number in range(len(network.layers)):
            weight, bias = copies[2 * number].transpose(1, 2), copies[2 * number + 1]
            h, d = h @ weight + bias[:, None, :], (d.flatten(1, 2) @ weight).unflatten(1, (kinds, together))
            if number < len(network.layers) - 1:
                h, slope, bend, _ = network.activation(h)
                d = slope[:, None] * d + _products(d.transpose(0, 1), bend, axes).transpose(0, 1) if bends else slope[:, None] * d
        return h.flatten(0, 1), d.transpose(0, 1).flatten(1, 2)


def derivatives(function, first, second):
    """Value of function(first, second) and its derivatives, in the order of with_derivatives()."""
    first = first.detach().clone().requires_grad_()
    second = second.detach().clone().requires_grad_()
    # Adding zero keeps autograd happy when the function ignores an input.
    value = function(first, second) + 0 * (first**2 + second**2)
    ones = torch.ones_like(value)
    d1, d2 = torch.autograd.grad(value, (first, second), ones, create_graph=True)
    d11 = torch.autograd.grad(d1, first, ones, retain_graph=True)[0]
    d22 = torch.autograd.grad(d2, second, ones)[0]
    return [part.detach() for part in (value, d1, d2, d11, d22)]


def sample(count, dimensions, seed):
    """Evenly spread random points strictly inside the unit square or cube."""
    with torch.device("cpu"):  # the same points wherever the training runs
        points = torch.quasirandom.SobolEngine(dimensions, scramble=True, seed=seed).draw(count, dtype=DTYPE)
    return points.clamp(1e-6, 1 - 1e-6).unbind(1)


_watcher = None
# At first these conditions count less, so that the network finds the equation at all.
_EASED = {"outline": 1 / 3, "flux": 1 / 3}


class _Reached(Exception):
    """The loss is as small as the user asked for."""


@contextlib.contextmanager
def watching(watcher):
    """While this lasts, watcher(done, total, history) is called at every step of every training.

    history is a new one for each network and holds what is known so far, see history.py.

    An exception raised by the watcher stops the training.
    """
    global _watcher
    before, _watcher = _watcher, watcher
    try:
        yield
    finally:
        _watcher = before


def train(make_residual, settings, seed, waviness=(1.0, 1.0), outputs=1, unknowns=0, begin=None, rise=0.5):
    """Return a network trained by Adam, then L-BFGS, then Newton's steps, each if asked for.

    make_residual(*points) gives a function that says how far the equation
    is from being satisfied by a network at those points: for each condition its
    name, how much it counts and the misses. waviness is roughly how
    many half-waves the answer has along each input. unknowns: how many numbers
    of the equation to find along the way; they are in network.unknown, from 0.
    begin(network) may set the first weights in its own way. rise: the part of Newton's
    steps during which the hard part of the equation is switched on.

    For Newton's steps the residual must be a list of parts, see balance.py; share,
    from 0 to 1, says how much of the hard part of the equation to count.

    The training ends after the steps in settings, or earlier if stop_loss and
    stop_residual are given and reached. Points and first weights are the same on the
    processor and on a graphics card, and the network returns to the processor at the
    end. network.history tells how it went.
    """
    # The user's own torch random state stays untouched.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = Network(settings, waviness, outputs)
        if begin:
            begin(network)
    if unknowns:
        network.unknown = torch.nn.Parameter(torch.zeros(unknowns, dtype=DTYPE))
    device = find_device(settings.device)
    if device.type == "cpu":
        _optimize(network, make_residual, settings, seed, waviness, rise)
    else:
        network.to(device)
        try:
            with device:  # new tensors are made there
                _optimize(network, make_residual, settings, seed, waviness, rise)
        except torch.cuda.OutOfMemoryError:
            fail("card_memory")
        network.to("cpu")
    return network.requires_grad_(False)


def _optimize(network, make_residual, settings, seed, waviness, rise):
    residual = make_residual(*sample(settings.points, len(waviness), seed))
    parameters = list(network.parameters())
    targets = {"loss": settings.stop_loss, "residual": settings.stop_residual}
    history = network.history = History({name: value for name, value in targets.items() if value is not None})
    done, total = 0, settings.adam_steps + settings.lbfgs_steps + settings.newton_steps

    def count():
        nonlocal done
        if _watcher:
            _watcher(min(done, total), total, history)
        done += 1

    lowest = {}

    def closure(stage):
        count()
        for parameter in parameters:
            parameter.grad = None
        if isinstance(residual, list):
            squares = _squares(residual, network)
            loss, now = sum(squares), _sizes(residual, squares)
            shown = stage
        else:
            parts = residual(network)
            shown = stage if any(name in _EASED for name, _, _ in parts) or stage == "adam" else "lbfgs"
            loss = _mean_square([(strength * (1 if stage == "polish" else _EASED.get(name, 1)), misses) for name, strength, misses in parts])
            now = {name: float(misses.detach().square().mean().sqrt()) for name, _, misses in parts}
        value = float(loss.detach())
        # L-BFGS tries steps and takes back those that make the loss larger: leave them out.
        if stage == "adam" or value <= lowest.get(stage, math.inf):
            lowest[stage] = value
            if not isinstance(residual, list):  # the same loss at every stage, whatever is eased
                value = sum((strength * now[name]) ** 2 for name, strength, _ in parts)
            if history.add(done - 1, shown, value, now):
                raise _Reached
        loss.backward()
        return loss

    with contextlib.suppress(_Reached):
        if settings.adam_steps:
            rate = settings.learning_rate
            adam = torch.optim.Adam(parameters, lr=rate)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam, settings.adam_steps, eta_min=rate / 10)
            for _ in range(settings.adam_steps):
                adam.step(lambda: closure("adam"))
                schedule.step()
        early = settings.lbfgs_steps // 3
        _lbfgs(parameters, lambda: closure("lbfgs"), early)
        _lbfgs(parameters, lambda: closure("polish"), settings.lbfgs_steps - early)
    if settings.newton_steps and not history.reached:
        planned = settings.adam_steps + settings.lbfgs_steps
        # L-BFGS may look at the loss more often than it makes steps.
        extra, done = max(done - planned, 0), planned
        gentle = round(rise * settings.newton_steps) if done == 0 else 0
        _newton(network, lambda turn: make_residual(*sample(settings.points, len(waviness), seed + turn)),
                settings.newton_steps, gentle, count, lambda *row: history.add(extra + done - 1, *row))
    if _watcher:
        _watcher(total, total, history)


def _mean_square(parts):
    """Each part counts by its mean square, however many points it has."""
    total = sum(len(misses) for _, misses in parts)
    return torch.cat([strength * misses * math.sqrt(total / len(misses)) for strength, misses in parts]).square().mean()


def _squares(parts, network, share=1.0):
    """The sum of the squares of the misses, for each part."""
    return [part.misses(network, share).square().sum() for part in parts]


def _sizes(parts, squares):
    """How far each named condition is from being satisfied, whatever it counts."""
    sizes = {}
    for part, square in zip(parts, squares):
        if part.name:  # one condition may come in several parts
            sizes[part.name] = sizes.get(part.name, 0.0) + float(torch.as_tensor(square).detach()) / part.strength**2
    return {name: math.sqrt(size) for name, size in sizes.items()}


def _size(parts, network, share):
    with torch.no_grad():
        return float(sum(_squares(parts, network, share)))


def _slopes(network, parts, share):
    """The sum of the squares for each part, half the slope of their total along every weight, and the table of Newton's steps.

    How each miss depends on the weights is found with fewer digits, which is twice
    as fast; the misses themselves are not.
    """
    squares, push, square = [], 0.0, 0.0
    for part in parts:
        with torch.no_grad():
            misses = part.misses(network, share)
        slopes = 0.0
        for piece in range(part.pieces):
            separate = _Separate(network, part.together)
            table = part.compute(separate, share, piece)
            found = []
            for number, row in enumerate(table):
                found.append(torch.cat([slope.flatten(1) for slope in torch.autograd.grad(
                    row.sum(), separate.copies, retain_graph=number < len(table) - 1, materialize_grads=True
                )], 1))
            slopes = slopes + part.gather(piece, torch.cat(found))
        slopes = part.weigh(slopes)
        squares.append(float(misses @ misses))
        push = push + (slopes.T @ misses.to(ROUGH)).to(DTYPE)
        square = square + (slopes.T @ slopes).to(DTYPE)
    return squares, push, square


def _newton(network, draw, steps, gentle, count, note):
    """Levenberg-Marquardt: solve for the weights as if every miss were linear in them.

    draw(turn) gives the parts for a new set of points. During the first `gentle`
    steps the hard part of the equation is switched on little by little.
    note(stage, loss, residuals) is told how things stand before each step and at the end;
    if it answers True, that is good enough.
    """
    parameters = list(network.parameters())
    caution = 1e-2
    for step in range(steps):
        count()
        if step % _REFRESH == 0:
            parts = draw(step // _REFRESH)
            share = min(1.0, 0.05 + step / gentle) if gentle else 1.0
        squares, push, square = _slopes(network, parts, share)
        loss = sum(squares)
        if note("newton" if share == 1 else "start", loss, _sizes(parts, squares)):
            break
        if loss < 1e-8 and share == 1:
            break
        usual = square.diagonal().mean()
        before = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
        for _ in range(10):
            careful = square.clone()
            careful.diagonal().add_(caution * usual)
            factor, trouble = torch.linalg.cholesky_ex(careful)
            if not trouble:
                move = torch.cholesky_solve(push[:, None], factor)[:, 0]
                torch.nn.utils.vector_to_parameters(before - move, parameters)
                if _size(parts, network, share) < loss:
                    caution = max(caution / 3, 1e-7)
                    break
            caution *= 4
        else:
            torch.nn.utils.vector_to_parameters(before, parameters)
    else:
        with torch.no_grad():
            squares = [float(square) for square in _squares(parts, network, share)]
        count()
        note("newton" if share == 1 else "start", sum(squares), _sizes(parts, squares))


def _lbfgs(parameters, closure, steps):
    used, last = 0, math.inf
    while used < steps:
        # L-BFGS sometimes stops too early; a fresh start usually gets it going again.
        lbfgs = torch.optim.LBFGS(
            parameters,
            max_iter=steps - used,
            max_eval=2 * steps,
            history_size=100,
            tolerance_grad=1e-12,
            tolerance_change=1e-16,
            line_search_fn="strong_wolfe",
        )
        lbfgs.step(closure)
        used += max(lbfgs.state[parameters[0]]["n_iter"], 1)
        loss = closure().item()
        if not loss < 0.99 * last:
            break
        last = loss

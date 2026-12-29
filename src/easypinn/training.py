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
_NEAR, _TOGETHER = 256, 9600  # places for each thread of a processor, and groups for a graphics card, whose slopes are found together
_WORSE = 0.5  # so much the loss may grow in the first step when only the numbers held during it are to blame, see hold()
EVENLY = 0.1  # for flows, see train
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
    """The same network for those who want to know how each miss depends on the weights, for every few places in a row apart.

    It is asked once and answers as the network does, only with fewer digits. backward() then goes from the
    answers back to the weights for all misses at once.
    """

    def __init__(self, network, together):
        self._network, self._together = network, together

    def with_second_derivatives(self, *inputs):
        return self._look(inputs, True)

    def with_slopes(self, *inputs):
        return self._look(inputs, False)

    def _look(self, inputs, bends):
        network, together = self._network, self._together
        self._axes, self._bends = axes, bends = len(inputs), bends
        # What the layers see: groups of places first, then the value and its derivatives one below the other.
        self._seen, last = [], len(network.layers) - 1
        with torch.no_grad():
            h, d = network._entry(inputs, bends)
            both = torch.cat([h[None], d]).to(ROUGH).unflatten(1, (-1, together)).transpose(0, 1)
            for number, layer in enumerate(network.layers):
                seen, both = both, both @ layer.weight.T.to(ROUGH)
                both[:, 0] += layer.bias.to(ROUGH)
                if number == last:
                    self._seen.append((seen, None))
                    break
                h, slope, bend, third = network.activation(both[:, 0])
                d = both[:, 1:]
                self._seen.append((seen, (slope, bend, third, d)))
                further = slope[:, None] * d
                if bends:
                    further = further + _products(d.transpose(0, 1), bend, axes).transpose(0, 1)
                both = torch.cat([h[:, None], further], 1)
        self.answer = both.requires_grad_()
        both = both.transpose(0, 1).flatten(1, 2)
        return both[0], both[1:]

    def backward(self, table):
        """How each number of the table, a row for each kind and a column for each group, depends on the weights: one below the other."""
        kinds, groups = table.shape
        out = torch.empty(groups, kinds, sum(part.numel() for part in self._network.parameters()), dtype=ROUGH)
        for start, stop, rows in self.pieces(table):
            out[start:stop] = rows
        return out.transpose(0, 1).flatten(0, 1)

    def pieces(self, table):
        """The same for some groups at a time: from which group to which, and for each a row for each kind. The rows are written over by the next ones."""
        pushes = torch.stack([torch.autograd.grad(row.sum(), self.answer, retain_graph=number < len(table) - 1, materialize_grads=True)[0]
                              for number, row in enumerate(table)], 3)  # groups, value and derivatives, places, kinds, outputs
        layers = list(self._network.layers)
        sizes = [part.numel() for part in self._network.parameters()]
        weights = [layer.weight.detach().to(ROUGH) for layer in layers]
        card = pushes.device.type == "cuda"
        at_once = _TOGETHER if card else max(_NEAR * torch.get_num_threads() // pushes.shape[2], 1)
        spare = {}  # memory used again for each piece: new memory costs more time than the sums

        def room(name, *shape):
            if name not in spare or len(spare[name]) < shape[0]:
                spare[name] = torch.zeros(shape, dtype=ROUGH)
            return spare[name][: shape[0]]

        for start in range(0, len(pushes), at_once):
            push = pushes[start : start + at_once]
            groups, inner, together, kinds, _ = push.shape
            rows = room("rows", groups, kinds, sum(sizes))
            for number in reversed(range(len(layers))):
                seen, active = self._seen[number]
                if active is not None:
                    push = self._through(push, room((number, 0), *push.shape), *(part[start : start + at_once] for part in active))
                seen = seen[start : start + at_once].reshape(groups, inner * together, -1)
                found = seen.transpose(1, 2) @ push.reshape(groups, inner * together, -1)
                place = sum(sizes[: 2 * number])
                rows[:, :, place : place + sizes[2 * number]] = found.unflatten(2, (kinds, -1)).permute(0, 2, 3, 1).flatten(2)
                place += sizes[2 * number]
                rows[:, :, place : place + sizes[2 * number + 1]] = push[:, 0].sum(1)
                if number:
                    kept = {} if card else {"out": room((number, 1), *push.shape[:-1], weights[number].shape[1])}
                    push = torch.matmul(push, weights[number], **kept)
            yield start, start + groups, rows

    def _through(self, push, before, slope, bend, third, d):
        """From what comes out of a layer to what went into its activation."""
        axes, slope, bend, third = self._axes, slope[:, :, None], bend[:, :, None], third[:, :, None]
        torch.mul(slope[:, None], push, out=before)
        value = before[:, 0]
        bent = [bend * part[:, :, None] for part in d.unbind(1)]
        for number, part in enumerate(bent):
            value.addcmul_(part, push[:, 1 + number])
        if self._bends:
            place = 1 + axes
            for i in range(axes):
                for j in range(i, axes):
                    given = push[:, place]
                    before[:, 1 + i].addcmul_(bent[j], given)
                    before[:, 1 + j].addcmul_(bent[i], given)
                    value.addcmul_(third * (d[:, i] * d[:, j])[:, :, None], given)
                    place += 1
        return before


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


def train(make_residual, settings, seed, waviness=(1.0, 1.0), outputs=1, unknowns=0, begin=None, rise=0.5, evenly=1.0):
    """Return a network trained by Adam, then L-BFGS, then Newton's steps, each if asked for.

    make_residual(*points) gives a function that says how far the equation
    is from being satisfied by a network at those points: for each condition its
    name, how much it counts and the misses. waviness is roughly how
    many half-waves the answer has along each input. unknowns: how many numbers
    of the equation to find along the way; they are in network.unknown, from 0.
    begin(network) may set the first weights in its own way. rise: the part of Newton's
    steps during which the hard part of the equation is switched on. evenly: the part of
    their caution which is the same for all weights; the rest holds each weight back as much
    as the misses depend on it. Flows are found better with little of the first.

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
        _optimize(network, make_residual, settings, seed, waviness, rise, evenly)
    else:
        network.to(device)
        try:
            with device:  # new tensors are made there
                _optimize(network, make_residual, settings, seed, waviness, rise, evenly)
        except torch.cuda.OutOfMemoryError:
            fail("card_memory")
        network.to("cpu")
    return network.requires_grad_(False)


def _optimize(network, make_residual, settings, seed, waviness, rise, evenly):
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
        try:
            _newton(network, lambda turn: make_residual(*sample(settings.points, len(waviness), seed + turn)),
                    settings.newton_steps, gentle, evenly, count, lambda *row: history.add(extra + done - 1, *row))
        finally:
            _Held.step = None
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


def _misses(parts, network, share):
    with torch.no_grad():
        return [part.misses(network, share) for part in parts]


def _slopes(network, parts, share, known=None):
    """The sum of the squares for each part, half the slope of their total along every weight, and the table of Newton's steps.

    How each miss depends on the weights is found with fewer digits, which is twice
    as fast; the misses themselves are not. known: the misses of each part, if they were asked for before.
    """
    squares, push, square = [], 0.0, 0.0
    for part, misses in zip(parts, known or _misses(parts, network, share)):
        slopes = 0.0
        for piece in range(part.pieces):
            separate = _Separate(network, part.together)
            table = part.compute(separate, share, piece)
            slopes = slopes + part.collect(piece, separate, table)
        slopes = part.weigh(slopes)
        squares.append(float(misses @ misses))
        push = push + (slopes.T @ misses.to(ROUGH)).to(DTYPE)
        square = square + (slopes.T @ slopes).to(DTYPE)
    return squares, push, square


class _Held:
    """Numbers that stay as they were at the beginning of one of Newton's steps, see hold()."""

    step, used = None, False  # no step: nothing is held


def hold(kept, piece, numbers):
    """numbers, taken as given during one of Newton's steps although they depend on the network. kept: an empty table to remember them in."""
    if _Held.step is None:
        return numbers
    if kept.get(piece, (None,))[0] != _Held.step:
        kept[piece] = _Held.step, numbers.detach()
        _Held.used = True
    return kept[piece][1]


def _newton(network, draw, steps, gentle, evenly, count, note):
    """Levenberg-Marquardt: solve for the weights as if every miss were linear in them.

    draw(turn) gives the parts for a new set of points. During the first `gentle`
    steps the hard part of the equation is switched on little by little.
    note(stage, loss, residuals) is told how things stand before each step and at the end;
    if it answers True, that is good enough.
    """
    parameters = list(network.parameters())
    caution = 1e-2
    _Held.used = False
    for step in range(steps):
        count()
        if step % _REFRESH == 0:
            parts = draw(step // _REFRESH)
            share, known = min(1.0, 0.05 + step / gentle) if gentle else 1.0, None
        _Held.step = object()
        squares, push, square = _slopes(network, parts, share, known)
        loss = sum(squares)
        if note("newton" if share == 1 else "start", loss, _sizes(parts, squares)):
            break
        if loss < 1e-8 and share == 1:
            break
        each = square.diagonal()
        held = evenly * each.mean() + (1 - evenly) * each
        before = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
        for _ in range(10):
            careful = square.clone()
            careful.diagonal().add_(caution * held)
            factor, trouble = torch.linalg.cholesky_ex(careful)
            if not trouble:
                move = torch.cholesky_solve(push[:, None], factor)[:, 0]
                torch.nn.utils.vector_to_parameters(before - move, parameters)
                known = _misses(parts, network, share)
                good = sum(float(part @ part) for part in known) < loss
                if good and _Held.used:  # what was held changes now, which may undo the step a little at first, but less and less
                    now, _Held.step = _Held.step, None
                    known = _misses(parts, network, share)
                    good, _Held.step = sum(float(part @ part) for part in known) < (1 + _WORSE * (1 - step / steps)) * loss, now
                if good:
                    caution = max(caution / 3, 1e-7)
                    break
            caution *= 4
        else:
            torch.nn.utils.vector_to_parameters(before, parameters)
            known = None
    else:
        _Held.step = None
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

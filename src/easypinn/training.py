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

import numpy as np
import torch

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


QUALITY = {
    "fast": Settings(layers=3, neurons=24, points=700, adam_steps=300, lbfgs_steps=700),
    "normal": Settings(layers=3, neurons=32, points=1200, adam_steps=500, lbfgs_steps=1800),
    "high": Settings(layers=4, neurons=40, points=2500, adam_steps=1000, lbfgs_steps=6000),
}
# For the flow, whose equation is not linear.
FLOW_QUALITY = {
    "fast": Settings(layers=3, neurons=24, points=1200, adam_steps=0, lbfgs_steps=0, newton_steps=60),
    "normal": Settings(layers=3, neurons=32, points=2500, adam_steps=0, lbfgs_steps=0, newton_steps=150),
    "high": Settings(layers=4, neurons=36, points=4000, adam_steps=0, lbfgs_steps=0, newton_steps=300),
}
_REFRESH = 5  # after so many of Newton's steps the points are drawn again


def settings_for(quality, manual, usual=None):
    """The chosen quality, with the numbers the user set by hand put on top."""
    usual = usual or QUALITY
    if not isinstance(quality, str) or quality not in usual:
        fail("quality", value=repr(quality))
    for name, value in manual.items():
        if name == "learning_rate":
            check_number(name, value, positive=True)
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


class Network(torch.nn.Module):
    """A multilayer network. Inputs run from 0 to 1.

    With one output the results are plain rows of numbers; with several, each
    output has its own column.
    """

    def __init__(self, settings, waviness=(1.0, 1.0), outputs=1):
        super().__init__()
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
        h = (2 * torch.stack(inputs, dim=1) - 1) * self.stretch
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

    def with_third_derivatives(self, x, y):
        """Output and its derivatives by x, y, xx, xy, yy, xxx, xxy, xyy, yyy, for a flat shape."""
        h = (2 * torch.stack([x, y], dim=1) - 1) * self.stretch
        firsts = 2 * torch.diag(self.stretch)[:, None, :].expand(2, *h.shape)
        d = torch.cat([firsts, torch.zeros(7, *h.shape, dtype=DTYPE)])
        for number, layer in enumerate(self.layers):
            h, d = layer(h), d @ layer.weight.T
            if number < len(self.layers) - 1:
                h, slope, bend, third = self.activation(h)
                d = slope * d + _products(d, bend, third)
        return h, d


def _products(d, bend, third):
    """What the chain rule adds to the derivatives up to the third order."""
    x, y, xx, xy, yy = d[:5]
    return torch.stack([
        0 * x, 0 * x, bend * x * x, bend * x * y, bend * y * y,
        third * x**3 + 3 * bend * xx * x, third * x * x * y + bend * (xx * y + 2 * xy * x),
        third * x * y * y + bend * (yy * x + 2 * xy * y), third * y**3 + 3 * bend * yy * y,
    ])


class _Separate:
    """The same network with its own copy of the weights for every point.

    One backward pass then tells for each point apart how its miss depends on the
    weights: `copies` keeps them, one set for each group of points asked for.
    """

    def __init__(self, network):
        self._network = network
        self.copies = []

    def with_third_derivatives(self, x, y):
        network, count = self._network, len(x)
        copies = [part.detach().expand(count, *part.shape).clone().requires_grad_() for part in network.parameters()]
        self.copies.append(copies)
        # Here points come first and derivatives second, as batches of matrices.
        h = ((2 * torch.stack([x, y], dim=1) - 1) * network.stretch)[:, None, :]
        d = torch.zeros(count, 9, 2, dtype=DTYPE)
        d[:, 0, 0], d[:, 1, 1] = 2 * network.stretch
        for number in range(len(network.layers)):
            weight, bias = copies[2 * number].transpose(1, 2), copies[2 * number + 1]
            h, d = h @ weight + bias[:, None, :], d @ weight
            if number < len(network.layers) - 1:
                h, slope, bend, third = network.activation(h)
                d = slope * d + _products(d.transpose(0, 1), bend[:, 0], third[:, 0]).transpose(0, 1)
        return h[:, 0], d.transpose(0, 1)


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
    points = torch.quasirandom.SobolEngine(dimensions, scramble=True, seed=seed).draw(count, dtype=DTYPE)
    return points.clamp(1e-6, 1 - 1e-6).unbind(1)


_watcher = None


@contextlib.contextmanager
def watching(watcher):
    """While this lasts, watcher(done, total) is called at every step of every training.

    An exception raised by it stops the training.
    """
    global _watcher
    before, _watcher = _watcher, watcher
    try:
        yield
    finally:
        _watcher = before


def train(make_residual, settings, seed, waviness=(1.0, 1.0), outputs=1, unknowns=0, begin=None):
    """Return a network trained by Adam, then L-BFGS, then Newton's steps, each if asked for.

    make_residual(*points) gives a function that says how far the equation
    is from being satisfied by a network at those points. It is told the stage:
    0 at first, 1 for the final polish. waviness is roughly how
    many half-waves the answer has along each input. unknowns: how many numbers
    of the equation to find along the way; they are in network.unknown, from 0.
    begin(network) may set the first weights in its own way.

    For Newton's steps the residual must have a function rows(network, share): a
    list of tables with a row for each condition and a column for each point, and
    share, from 0 to 1, says how much of the hard part of the equation to count.
    """
    # The user's own torch random state stays untouched.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = Network(settings, waviness, outputs)
        if begin:
            begin(network)
    if unknowns:
        network.unknown = torch.nn.Parameter(torch.zeros(unknowns, dtype=DTYPE))
    residual = make_residual(*sample(settings.points, len(waviness), seed))
    parameters = list(network.parameters())
    done, total = 0, settings.adam_steps + settings.lbfgs_steps + settings.newton_steps

    def count():
        nonlocal done
        if _watcher:
            _watcher(min(done, total), total)
        done += 1

    def closure(stage):
        count()
        for parameter in parameters:
            parameter.grad = None
        loss = residual(network, stage).square().mean()
        loss.backward()
        return loss

    if settings.adam_steps:
        rate = settings.learning_rate
        adam = torch.optim.Adam(parameters, lr=rate)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam, settings.adam_steps, eta_min=rate / 10)
        for _ in range(settings.adam_steps):
            adam.step(lambda: closure(0))
            schedule.step()
    early = settings.lbfgs_steps // 3
    _lbfgs(parameters, lambda: closure(0), early)
    _lbfgs(parameters, lambda: closure(1), settings.lbfgs_steps - early)
    if settings.newton_steps:
        done = settings.adam_steps + settings.lbfgs_steps
        gentle = settings.newton_steps // 5 if done == 0 else 0
        _newton(network, lambda turn: make_residual(*sample(settings.points, len(waviness), seed + turn)).rows,
                settings.newton_steps, gentle, count)
    return network.requires_grad_(False)


def _slopes(network, rows, share):
    """Misses at all points, and how each of them changes with every weight."""
    separate = _Separate(network)
    tables = rows(separate, share)
    out = []
    for table, copies in zip(tables, separate.copies):
        for row in table:
            slopes = torch.autograd.grad(row.sum(), copies, retain_graph=True, allow_unused=True)
            out.append(torch.cat([
                (torch.zeros_like(copy) if slope is None else slope).reshape(len(row), -1)
                for slope, copy in zip(slopes, copies)
            ], 1))
    return torch.cat([table.detach().reshape(-1) for table in tables]), torch.cat(out)


def _newton(network, draw, steps, gentle, count):
    """Levenberg-Marquardt: solve for the weights as if every miss were linear in them.

    draw(turn) gives the rows for a new set of points. During the first `gentle`
    steps the hard part of the equation is switched on little by little.
    """
    parameters = list(network.parameters())
    caution = 1e-2
    for step in range(steps):
        count()
        if step % _REFRESH == 0:
            rows = draw(step // _REFRESH)
            share = min(1.0, 0.05 + step / gentle) if gentle else 1.0
        miss, slopes = _slopes(network, rows, share)
        loss = float(miss @ miss)
        if loss < 1e-8 and share == 1:
            break
        table = slopes.numpy()
        square = torch.from_numpy(np.dot(table.T, table))
        push = slopes.T @ miss
        usual = square.diagonal().mean()
        before = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
        for _ in range(10):
            careful = square.clone()
            careful.diagonal().add_(caution * usual)
            factor, trouble = torch.linalg.cholesky_ex(careful)
            if not trouble:
                move = torch.cholesky_solve(push[:, None], factor)[:, 0]
                torch.nn.utils.vector_to_parameters(before - move, parameters)
                with torch.no_grad():
                    now = sum(float(part.square().sum()) for part in rows(network, share))
                if now < loss:
                    caution = max(caution / 3, 1e-14)
                    break
            caution *= 4
        else:
            torch.nn.utils.vector_to_parameters(before, parameters)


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

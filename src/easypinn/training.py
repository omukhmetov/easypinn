"""The neural network and its training. Users never need to touch this file.

This is a classical PINN: a multilayer network whose weights are all
trained by gradient descent to make the equation hold at many random points.
"""

import contextlib
import math
import numbers
from dataclasses import dataclass, replace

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


QUALITY = {
    "fast": Settings(layers=3, neurons=24, points=700, adam_steps=300, lbfgs_steps=700),
    "normal": Settings(layers=3, neurons=32, points=1200, adam_steps=500, lbfgs_steps=1800),
    "high": Settings(layers=4, neurons=40, points=2500, adam_steps=1000, lbfgs_steps=6000),
}


def settings_for(quality, manual):
    """The chosen quality, with the numbers the user set by hand put on top."""
    if not isinstance(quality, str) or quality not in QUALITY:
        fail("quality", value=repr(quality))
    for name, value in manual.items():
        if name == "learning_rate":
            check_number(name, value, positive=True)
            continue
        if name == "activation":
            if value not in ACTIVATIONS:
                fail("activation", value=repr(value), known=", ".join(ACTIVATIONS))
            continue
        least = 0 if name in ("adam_steps", "lbfgs_steps") else 1
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < least:
            fail("whole_number", name=name, least=least, value=repr(value))
    settings = replace(QUALITY[quality], **manual)
    if settings.adam_steps + settings.lbfgs_steps == 0:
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
                x, y, xx, xy, yy = d[:5]
                products = torch.stack([
                    0 * x, 0 * x, bend * x * x, bend * x * y, bend * y * y,
                    third * x**3 + 3 * bend * xx * x, third * x * x * y + bend * (xx * y + 2 * xy * x),
                    third * x * y * y + bend * (yy * x + 2 * xy * y), third * y**3 + 3 * bend * yy * y,
                ])
                d = slope * d + products
        return h, d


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


def train(make_residual, settings, seed, waviness=(1.0, 1.0), outputs=1, unknowns=0):
    """Return a network trained by Adam first and L-BFGS after it.

    make_residual(*points) gives a function that says how far the equation
    is from being satisfied by a network at those points. It is told the stage:
    0 at first, 1 for the final polish. waviness is roughly how
    many half-waves the answer has along each input. unknowns: how many numbers
    of the equation to find along the way; they are in network.unknown, from 0.
    """
    # The user's own torch random state stays untouched.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = Network(settings, waviness, outputs)
    if unknowns:
        network.unknown = torch.nn.Parameter(torch.zeros(unknowns, dtype=DTYPE))
    residual = make_residual(*sample(settings.points, len(waviness), seed))
    parameters = list(network.parameters())
    done, total = 0, settings.adam_steps + settings.lbfgs_steps

    def closure(stage):
        nonlocal done
        if _watcher:
            _watcher(min(done, total), total)
        done += 1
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
    return network.requires_grad_(False)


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

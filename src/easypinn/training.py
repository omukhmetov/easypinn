"""The neural network and its training. Users never need to touch this file.

This is a classical PINN: a multilayer tanh network whose weights are all
trained by gradient descent to make the equation hold at many random points.
"""

import math
from dataclasses import dataclass

import torch

from .inputs import DTYPE
from .messages import fail


@dataclass(frozen=True)
class Settings:
    width: int
    depth: int
    points: int
    adam: int
    lbfgs: int


QUALITY = {
    "fast": Settings(width=24, depth=3, points=700, adam=300, lbfgs=700),
    "normal": Settings(width=32, depth=3, points=1200, adam=500, lbfgs=1800),
    "high": Settings(width=40, depth=4, points=2500, adam=1000, lbfgs=6000),
}


def settings_for(quality):
    if not isinstance(quality, str) or quality not in QUALITY:
        fail("quality", value=repr(quality))
    return QUALITY[quality]


class Network(torch.nn.Module):
    """A multilayer tanh network with two inputs from 0 to 1 and one output."""

    def __init__(self, settings, waviness=(1.0, 1.0)):
        super().__init__()
        # Stretching a wavy input makes fast oscillations as easy as slow ones.
        self.register_buffer("stretch", torch.tensor(waviness, dtype=DTYPE))
        sizes = [2] + [settings.width] * settings.depth + [1]
        self.layers = torch.nn.ModuleList(
            torch.nn.Linear(a, b, dtype=DTYPE) for a, b in zip(sizes, sizes[1:])
        )
        for layer in self.layers:
            torch.nn.init.xavier_normal_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
        # Start from zero: before training the answer is just its known part.
        torch.nn.init.zeros_(self.layers[-1].weight)

    def forward(self, first, second):
        return self.with_derivatives(first, second)[0]

    def with_derivatives(self, first, second):
        """Output and its first and second derivatives along both inputs.

        They are carried through the layers by the chain rule, which is several
        times faster than asking autograd for second derivatives.
        """
        h = (2 * torch.stack([first, second], dim=1) - 1) * self.stretch
        h1 = torch.zeros_like(h)
        h1[:, 0] = 2 * self.stretch[0]
        h2 = torch.zeros_like(h)
        h2[:, 1] = 2 * self.stretch[1]
        h11, h22 = torch.zeros_like(h), torch.zeros_like(h)
        for number, layer in enumerate(self.layers):
            h = layer(h)
            h1, h2, h11, h22 = (part @ layer.weight.T for part in (h1, h2, h11, h22))
            if number < len(self.layers) - 1:
                h = torch.tanh(h)
                slope = 1 - h**2
                bend = -2 * h * slope
                h11, h22 = bend * h1**2 + slope * h11, bend * h2**2 + slope * h22
                h1, h2 = slope * h1, slope * h2
        return [part[:, 0] for part in (h, h1, h2, h11, h22)]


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


def sample(count, seed):
    """Evenly spread random points strictly inside the unit square."""
    points = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(count, dtype=DTYPE)
    return points.clamp(1e-6, 1 - 1e-6).unbind(1)


def train(make_residual, settings, seed, waviness=(1.0, 1.0)):
    """Return a network trained by Adam first and L-BFGS after it.

    make_residual(first, second) gives a function that says how far the equation
    is from being satisfied by a network at those points. waviness is roughly how
    many half-waves the answer has along each input.
    """
    # The user's own torch random state stays untouched.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = Network(settings, waviness)
    residual = make_residual(*sample(settings.points, seed))
    parameters = list(network.parameters())

    def closure():
        for parameter in parameters:
            parameter.grad = None
        loss = residual(network).square().mean()
        loss.backward()
        return loss

    adam = torch.optim.Adam(parameters, lr=5e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam, settings.adam, eta_min=5e-4)
    for _ in range(settings.adam):
        adam.step(closure)
        schedule.step()

    used = 0
    last = math.inf
    while used < settings.lbfgs:
        # L-BFGS sometimes stops too early; a fresh start usually gets it going again.
        lbfgs = torch.optim.LBFGS(
            parameters,
            max_iter=settings.lbfgs - used,
            max_eval=2 * settings.lbfgs,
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
    return network.requires_grad_(False)

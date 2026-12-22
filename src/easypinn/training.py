"""The neural network and its training. Users never need to touch this file.

The network has one hidden layer. Its hidden weights are random and stay fixed;
training finds the output weights. Our equations are linear, so the best output
weights come from one least-squares problem instead of thousands of gradient
steps. This is known as a physics-informed extreme learning machine (PIELM,
Dwivedi and Srinivasan, 2019). A nonlinear equation would need another trainer.
"""

from dataclasses import dataclass

import torch

from .inputs import DTYPE
from .messages import fail


@dataclass(frozen=True)
class Settings:
    neurons: int
    points: int


QUALITY = {
    "fast": Settings(neurons=150, points=900),
    "normal": Settings(neurons=350, points=2000),
    "high": Settings(neurons=800, points=4500),
}

# How sharply the hidden neurons bend along each input. Every pair is tried.
SHARPNESS = [(2, 2), (5, 5), (10, 10), (20, 20), (4, 12), (12, 4), (5, 30)]


def settings_for(quality):
    if not isinstance(quality, str) or quality not in QUALITY:
        fail("quality", value=repr(quality))
    return QUALITY[quality]


class Network:
    """output = sum of weight * tanh(slope . input + shift), plus a constant."""

    def __init__(self, neurons, sharpness, seed):
        # Our own random stream: the user's torch random state stays untouched.
        random = torch.Generator().manual_seed(seed)
        sharpness = torch.tensor(sharpness, dtype=DTYPE)
        self.slopes = (2 * torch.rand(neurons, 2, dtype=DTYPE, generator=random) - 1) * sharpness
        # Every neuron bends somewhere inside the unit square.
        centers = torch.rand(neurons, 2, dtype=DTYPE, generator=random)
        self.shifts = -(self.slopes * centers).sum(1)
        self.weights = torch.zeros(neurons + 1, dtype=DTYPE)

    def __call__(self, first, second):
        inputs = torch.stack([first, second], dim=1)
        hidden = torch.tanh(inputs @ self.slopes.T + self.shifts)
        return hidden @ self.weights[:-1] + self.weights[-1]

    def neurons(self, first, second):
        """Each neuron's value and its first and second derivatives along both inputs."""
        h = torch.tanh(torch.stack([first, second], dim=1) @ self.slopes.T + self.shifts)
        slope = 1 - h**2
        bend = -2 * h * slope
        a, b = self.slopes[:, 0], self.slopes[:, 1]

        def constant(value):
            return torch.full((len(h), 1), value, dtype=DTYPE)

        parts = [(h, 1.0), (slope * a, 0.0), (slope * b, 0.0), (bend * a**2, 0.0), (bend * b**2, 0.0)]
        return [torch.cat([part, constant(last)], dim=1) for part, last in parts]


def derivatives(function, first, second):
    """Value of function(first, second) and its derivatives, in the order of neurons()."""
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


def train(make_system, settings, seed):
    """Return the network that satisfies the equation best.

    make_system(network, first, second) gives a matrix and a vector such that
    matrix @ weights + vector is how far the equation is from being satisfied.
    Networks of different sharpness compete on points they were not trained on.
    """
    training, exam = sample(settings.points, seed), sample(500, seed + 1)
    best, best_score = None, float("inf")
    for sharpness in SHARPNESS:
        network = Network(settings.neurons, sharpness, seed)
        matrix, vector = make_system(network, *training)
        network.weights = torch.linalg.lstsq(
            matrix, -vector[:, None], rcond=1e-13, driver="gelsd"
        ).solution[:, 0]
        matrix, vector = make_system(network, *exam)
        score = float((matrix @ network.weights + vector).square().mean())
        if best is None or score < best_score:
            best, best_score = network, score
    return best

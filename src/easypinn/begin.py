"""The first layer of a network that works on a shape, before any training."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from .inputs import DTYPE

LEAN = 0.4  # share of the points, and of the neurons, that go where a closer look is needed


def begin_flat(network, shape):
    """Set the first layer: every neuron bends at a random point of the cloud.

    It bends as sharply as the file has points there, or less. So the network
    sees small details from the start where the user has put many points.
    """
    layer, extent = network.layers[0], np.ptp(shape.nodes, axis=0)
    count = layer.out_features
    near = cKDTree(shape.nodes).query(shape.nodes, k=5)[0][:, 1:].mean(1)
    chance = torch.rand(3, count, dtype=DTYPE).numpy()
    at = (chance[0] * len(shape.nodes)).astype(int)
    size = np.exp(np.log(2 * near[at]) * (1 - chance[1]) + np.log(shape.size / 2) * chance[1])
    slope = np.stack([np.cos(2 * np.pi * chance[2]), np.sin(2 * np.pi * chance[2])], 1) / size[:, None]
    shift = (slope * (shape.nodes.min(0) + extent / 2 - shape.nodes[at])).sum(1)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, :2] = _tensor(slope * extent / 2) / network.stretch[:2]
        layer.bias.copy_(_tensor(shift))


def begin_solid(network, shape, close):
    """Every neuron of the first layer bends at a random point, many of them where a closer look is needed."""
    layer, low, middle = network.layers[0], shape.nodes.min(0), np.ptp(shape.nodes, axis=0) / 2
    count = layer.out_features
    used = np.unique(shape.cells)
    near = cKDTree(shape.nodes[used]).query(shape.nodes[used], k=7)[0][:, 1:].mean(1)
    chance = torch.rand(2, count, dtype=DTYPE).numpy()
    way = torch.randn(count, 3, dtype=DTYPE).numpy()
    way /= np.linalg.norm(way, axis=1)[:, None]
    at = (chance[0] * len(used)).astype(int)
    if len(close):
        some = int(LEAN * count)
        at[:some] = np.searchsorted(used, close[(chance[0, :some] * len(close)).astype(int)])
    size = np.exp(np.log(2 * near[at]) * (1 - chance[1]) + np.log(shape.size / 2) * chance[1])
    slope = way / size[:, None]
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, :3] = _tensor(slope * middle) / network.stretch[:3]
        layer.bias.copy_(_tensor((slope * (low + middle - shape.nodes[used[at]])).sum(1)))


def _tensor(array):
    return torch.tensor(np.asarray(array), dtype=DTYPE)

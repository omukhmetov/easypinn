"""A graphics card made of ordinary memory, to test without one that nothing is mixed up.

Its tensors say that they are on the card. An operation that mixes them with
tensors of the processor fails here as it would on a real card.
"""

import contextlib

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_flatten, tree_map

CARD = torch.device("cuda", 0)


def _is_card(device):
    return device is not None and torch.device(device).type == "cuda"


class CardTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, inner):
        steps = {"strides": inner.stride()} if inner.layout == torch.strided else {}
        return torch.Tensor._make_wrapper_subclass(cls, inner.shape, dtype=inner.dtype, requires_grad=False, **steps)

    def __init__(self, inner):
        self.inner = inner

    @property
    def device(self):
        return CARD

    def __repr__(self):
        return f"on the card: {self.inner}"

    def numpy(self, *args, **options):
        raise TypeError("can't convert cuda:0 device type tensor to numpy")

    @classmethod
    def __torch_dispatch__(cls, function, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        flat = tree_flatten((args, kwargs))[0]
        moves = function.overloadpacket in (torch.ops.aten._to_copy, torch.ops.aten.copy_)
        if not moves:
            # Single numbers and the numbers of rows may come from anywhere, as on a real card.
            # Going backward, torch itself puts in zeros, here from the processor.
            index = function.overloadpacket in (torch.ops.aten.index, torch.ops.aten.index_put_, torch.ops.aten.index_put)
            foreign = [part for part in flat if isinstance(part, torch.Tensor) and not isinstance(part, CardTensor) and part.dim()
                       and not (index and part.dtype == torch.int64)
                       and (torch._C._current_autograd_node() is None or part.any())]
            if foreign:
                raise RuntimeError(f"Expected all tensors to be on the same device: {function}")
        stays = not moves or kwargs.get("device") is None or _is_card(kwargs["device"])
        if function.overloadpacket is torch.ops.aten.copy_:
            stays = isinstance(args[0], CardTensor)
        if "device" in kwargs:
            kwargs["device"] = torch.device("cpu")
        inner = tree_map(lambda part: part.inner if isinstance(part, CardTensor) else part, (args, kwargs))
        out = function(*inner[0], **inner[1])
        if function._schema.name.endswith("_") and isinstance(args[0], torch.Tensor):
            return args[0]
        return tree_map(lambda part: CardTensor(part) if isinstance(part, torch.Tensor) else part, out) if stays else out


class _Factories(TorchFunctionMode):
    """Makes new tensors on the pretended card, or moves them there, when that is asked for."""

    def __torch_function__(self, function, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if function == torch.Tensor.data.__set__ and isinstance(args[0], CardTensor):
            args[0].inner = args[1].inner
        moves = function is torch.Tensor.to
        back = function is torch.Tensor.cpu or moves and any(part == "cpu" or part == torch.device("cpu") for part in args[1:] if isinstance(part, (str, torch.device)))
        if back and isinstance(args[0], CardTensor):
            return args[0].inner.detach().clone()
        there = _is_card(kwargs.get("device")) or moves and any(isinstance(part, torch.device) and _is_card(part) for part in args)
        if not there:
            return function(*args, **kwargs)
        if (moves or function is torch.as_tensor) and isinstance(args[0], CardTensor):
            kind = kwargs.get("dtype")
            return args[0] if kind is None else args[0].to(kind)
        if "device" in kwargs:
            kwargs["device"] = torch.device("cpu")
        args = [torch.device("cpu") if isinstance(part, torch.device) else part.inner if isinstance(part, CardTensor) else part for part in args]
        return CardTensor(function(*args, **kwargs).detach())


@contextlib.contextmanager
def pretend_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "of ordinary memory")
    before = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        with _Factories():
            yield
    finally:
        torch.__future__.set_swap_module_params_on_conversion(before)

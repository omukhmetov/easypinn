"""Turns numbers, strings such as "sin(pi*x)" and Python functions into torch functions."""

import ast
import math
import numbers
import operator
from functools import partial

import torch

from .messages import EasyPinnError, fail

DTYPE = torch.float64

_FUNCTIONS = {
    name: getattr(torch, name)
    for name in ("sin", "cos", "tan", "sinh", "cosh", "tanh", "exp", "log", "sqrt", "abs")
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def number(name, value, positive=False):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        fail("number", name=name, value=repr(value))
    if positive and value <= 0:
        fail("positive", name=name, value=value)
    return float(value)


def at_home(function, *places):
    """Call the function on the processor: formulas and finished networks stay there when training uses the graphics card."""
    where = places[0].device
    if where.type == "cpu":
        return function(*places)
    with torch.device("cpu"):
        return function(*(place.cpu() for place in places)).to(where)


def field(name, value, variables):
    """Return f(*tensors) -> tensor for a number, a string or a Python function.

    Strings are parsed, never executed, so text from an untrusted source is safe.
    If time is one of the variables, "20; 600: 100; 1200: 20" or {0: 20, 600: 100, 1200: 20}
    changes the value at these moments.
    """
    example = f"sin(pi*{variables[0]})"
    parts = _schedule(name, value)
    if parts:
        if variables[-1] != "t":
            fail("only_over_time", name=name, value=value)
        starts, functions = [start for start, _ in parts], [field(name, part, variables) for _, part in parts]

        def value(*tensors):
            out = functions[0](*tensors)
            for start, function in zip(starts[1:], functions[1:]):
                out = torch.where(tensors[-1] >= start, function(*tensors), out)
            return out
    if isinstance(value, str):
        compute = _parse(name, value, variables, example)
    elif callable(value):
        compute = value
    else:
        constant = number(name, value)
        compute = lambda *tensors: constant  # noqa: E731

    def evaluate(*tensors):
        try:
            out = compute(*tensors)
            out = torch.as_tensor(out, dtype=DTYPE)
            return out.expand_as(tensors[0]) if out.ndim == 0 else out.reshape(tensors[0].shape)
        except EasyPinnError:
            raise
        except Exception as error:
            if isinstance(value, str):
                fail("bad_expression", name=name, text=value, example=example)
            fail("bad_function", name=name, reason=error, example=example)

    return partial(at_home, evaluate)


def _schedule(name, value):
    """[(from when, value)] if the value changes at given moments."""
    if isinstance(value, dict):
        parts = list(value.items())
    elif isinstance(value, str) and (":" in value or ";" in value):
        parts = [part.partition(":") for part in value.strip().strip(";").split(";")]
        parts = [(start, part) if colon else (0, start) if not index else (None, "") for index, (start, colon, part) in enumerate(parts)]
    else:
        return None
    try:
        parts = [(float(start), part) for start, part in parts]
        good = parts[0][0] == 0 and all(one[0] < other[0] < math.inf for one, other in zip(parts, parts[1:]))
    except (TypeError, ValueError, IndexError):
        good = False
    if not good or any(isinstance(part, dict) or isinstance(part, str) and not part.strip() for _, part in parts):
        fail("bad_schedule", name=name, value=value)
    return parts


def switches(name, value):
    """The moments at which such a value changes at once."""
    return [start for start, _ in _schedule(name, value) or ()][1:]


def require_finite(name, tensor):
    if not torch.isfinite(tensor).all():
        fail("not_finite", name=name)
    return tensor


def _parse(name, source, variables, example):
    def bad():
        fail("bad_expression", name=name, text=source, example=example)

    def build(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                bad()
            constant = float(node.value)
            return lambda env: constant
        if isinstance(node, ast.Name):
            word = node.id
            if word in variables:
                return lambda env: env[word]
            if word in _CONSTANTS:
                return lambda env: _CONSTANTS[word]
            unknown(word)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            apply, left, right = _BINARY[type(node.op)], build(node.left), build(node.right)
            return lambda env: apply(left(env), right(env))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            apply, inner = _UNARY[type(node.op)], build(node.operand)
            return lambda env: apply(inner(env))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in _FUNCTIONS:
                unknown(node.func.id)
            if len(node.args) != 1 or node.keywords:
                bad()
            apply, inner = _FUNCTIONS[node.func.id], build(node.args[0])
            return lambda env: apply(torch.as_tensor(inner(env), dtype=DTYPE))
        bad()

    def unknown(word):
        fail(
            "unknown_name",
            name=name,
            word=word,
            text=source,
            variables=", ".join(variables),
            functions=", ".join(_FUNCTIONS),
        )

    try:
        tree = ast.parse(source.strip().replace("^", "**"), mode="eval")
    except (SyntaxError, ValueError):
        bad()
    compute = build(tree.body)
    return lambda *tensors: compute(dict(zip(variables, tensors)))

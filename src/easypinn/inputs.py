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
    """
    example = f"sin(pi*{variables[0]})"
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

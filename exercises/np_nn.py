"""
np_nn — a tiny, pure-NumPy stand-in for the slice of torch.nn used by the
NumPy ports of the exercises.

WHY this exists
---------------
The interview-relevant exercises (attention, kv-cache, decoder transformer,
loss functions, ...) are forward-pass / numerically-defined problems.  NumPy
has no autograd, so we do NOT try to reproduce torch.Tensor.  Instead we give
just enough of an nn.Module / nn.Linear API that:

  * structural tests still mean something  (param counts, "has 4 Linears",
    .modules(), .named_parameters())
  * two modules built with the same seed have identical weights, so tests can
    compare implementations against a reference deterministically.

Initialisation matches torch.nn.Linear's default (Kaiming-uniform with
bound = 1/sqrt(fan_in)) and draws from the GLOBAL numpy RNG, so the
`np.random.seed(42)` autouse fixture in tests_np/conftest.py fully controls it.

This module is intentionally small — read it once, it is part of the drill.
"""

from __future__ import annotations

import math
from typing import Iterator

import numpy as np


class Module:
    """Minimal nn.Module analogue: parameter/submodule registry + introspection."""

    def __init__(self) -> None:
        # Use object.__setattr__ so __setattr__ below doesn't recurse before
        # these registries exist.
        object.__setattr__(self, "_params", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)

    # -- attribute registration -------------------------------------------------
    def __setattr__(self, name: str, value) -> None:
        if isinstance(value, Module):
            self._modules[name] = value
        elif isinstance(value, np.ndarray):
            self._params[name] = value
        object.__setattr__(self, name, value)

    def register_parameter(self, name: str, value: np.ndarray) -> None:
        self._params[name] = value
        object.__setattr__(self, name, value)

    # -- introspection ----------------------------------------------------------
    def parameters(self) -> Iterator[np.ndarray]:
        for p in self._params.values():
            yield p
        for m in self._modules.values():
            yield from m.parameters()

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, np.ndarray]]:
        for n, p in self._params.items():
            yield (f"{prefix}{n}", p)
        for mod_name, m in self._modules.items():
            yield from m.named_parameters(prefix=f"{prefix}{mod_name}.")

    def modules(self) -> Iterator["Module"]:
        yield self
        for m in self._modules.values():
            yield from m.modules()

    def num_params(self) -> int:
        return sum(p.size for p in self.parameters())

    # -- train / eval -----------------------------------------------------------
    def train(self, mode: bool = True) -> "Module":
        object.__setattr__(self, "training", mode)
        for m in self._modules.values():
            m.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    # -- call -------------------------------------------------------------------
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):  # pragma: no cover - overridden
        raise NotImplementedError


class Linear(Module):
    """y = x @ W.T + b, matching torch.nn.Linear param shapes & default init.

    Weight shape is (out_features, in_features) and bias is (out_features,),
    so num_params == out_features * in_features + out_features, identical to
    torch.  Init: U(-k, k) with k = 1/sqrt(in_features), drawn from the global
    numpy RNG (seed it for reproducibility).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        k = 1.0 / math.sqrt(in_features)
        self.weight = np.random.uniform(-k, k, size=(out_features, in_features))
        if bias:
            self.bias = np.random.uniform(-k, k, size=(out_features,))
        else:
            self.bias = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        y = x @ self.weight.T
        if self.bias is not None:
            y = y + self.bias
        return y


class Dropout(Module):
    """Inverted dropout. Identity in eval() or when p == 0 (the common case)."""

    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: np.ndarray) -> np.ndarray:
        if self.p <= 0.0 or not self.training:
            return x
        mask = (np.random.rand(*x.shape) >= self.p) / (1.0 - self.p)
        return x * mask


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax (max-subtraction)."""
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

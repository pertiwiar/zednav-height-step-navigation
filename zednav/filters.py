"""Filter ringan: One-Euro (adaptif), jendela median robust."""
from __future__ import annotations

import math
from collections import deque
from typing import Deque, List, Optional, Sequence

import numpy as np


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """One-Euro filter skalar (Casiez et al., 2012)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: Optional[float] = None
        self._dx = 0.0
        self._t: Optional[float] = None

    def __call__(self, x: float, t: float) -> float:
        if self._x is None or self._t is None:
            self._x, self._t, self._dx = float(x), float(t), 0.0
            return float(x)
        dt = max(t - self._t, 1e-3)
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = _alpha(cutoff, dt)
        self._x = a * x + (1.0 - a) * self._x
        self._t = t
        return self._x


class OneEuroVec:
    """One-Euro untuk vektor kecil (mis. posisi xz)."""

    def __init__(self, dim: int, **kw):
        self.f: List[OneEuroFilter] = [OneEuroFilter(**kw) for _ in range(dim)]

    def reset(self) -> None:
        for f in self.f:
            f.reset()

    def __call__(self, v: Sequence[float], t: float) -> np.ndarray:
        return np.array([f(float(x), t) for f, x in zip(self.f, v)])


class RobustWindow:
    """Jendela geser dengan median dan simpangan robust (MAD*1.4826)."""

    def __init__(self, maxlen: int):
        self.buf: Deque[float] = deque(maxlen=maxlen)

    def add(self, x: float) -> None:
        self.buf.append(float(x))

    def clear(self) -> None:
        self.buf.clear()

    def __len__(self) -> int:
        return len(self.buf)

    def median(self) -> Optional[float]:
        return float(np.median(self.buf)) if self.buf else None

    def std(self) -> Optional[float]:
        if not self.buf:
            return None
        a = np.asarray(self.buf)
        return float(1.4826 * np.median(np.abs(a - np.median(a))))

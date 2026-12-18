"""Modul 2 - Dynamic, personalized step length.

L_prior = k0 * H                              (H dari modul tinggi, tidak ada input manual)
L_dyn   = EMA dari separasi langkah terukur yang lolos gerbang
L_est   = w * L_dyn + (1-w) * L_prior,  w = min(1, n_valid / n_full)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional


@dataclass
class StepLengthConfig:
    k0: float = 0.415          # pendekatan umum; perlu divalidasi pada pengguna
    min_ratio: float = 0.20    # batas ukur terhadap H
    max_ratio: float = 0.70
    rel_gate: float = 0.40     # |s - L_est| < rel_gate * L_est setelah n_gate langkah
    n_gate: int = 3
    n_full: int = 6
    alpha_fast: float = 0.40
    alpha_slow: float = 0.15


class StepLengthEstimator:
    def __init__(self, cfg: Optional[StepLengthConfig] = None):
        self.cfg = cfg or StepLengthConfig()
        self.height: Optional[float] = None
        self.n_valid = 0
        self.l_dyn: Optional[float] = None
        self.recent: Deque[float] = deque(maxlen=8)
        self.k_override: Optional[float] = None   # rasio personal hasil re-identifikasi terverifikasi

    def set_height(self, h: Optional[float]) -> None:
        self.height = h

    @property
    def prior(self) -> Optional[float]:
        if self.height is None:
            return None
        k = self.k_override if self.k_override is not None else self.cfg.k0
        return k * self.height

    @property
    def value(self) -> Optional[float]:
        p = self.prior
        if p is None:
            return None
        if self.l_dyn is None:
            return p
        w = min(1.0, self.n_valid / self.cfg.n_full)
        est = w * self.l_dyn + (1 - w) * p
        c = self.cfg
        return min(max(est, c.min_ratio * self.height), c.max_ratio * self.height)

    @property
    def personal_ratio(self) -> Optional[float]:
        v = self.value
        return None if v is None or not self.height else v / self.height

    def adopt_ratio(self, k: float) -> None:
        self.k_override = k

    def on_step(self, separation_m: float) -> bool:
        """Masukkan pengukuran satu langkah. Mengembalikan True bila diterima."""
        c = self.cfg
        if self.height is None:
            return False
        if not (c.min_ratio * self.height <= separation_m <= c.max_ratio * self.height):
            return False
        cur = self.value
        if self.n_valid >= c.n_gate and cur is not None and abs(separation_m - cur) > c.rel_gate * cur:
            return False
        a = c.alpha_fast if self.n_valid < c.n_gate else c.alpha_slow
        self.l_dyn = separation_m if self.l_dyn is None else self.l_dyn + a * (separation_m - self.l_dyn)
        self.n_valid += 1
        self.recent.append(separation_m)
        return True

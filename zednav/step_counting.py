"""Modul 3 - Step Counting dan pengukuran panjang langkah dari separasi pergelangan kaki.

d(t) = (ankle_kiri - ankle_kanan)_xz . u   (u = arah jalan dari kecepatan pelvis)
Satu langkah = satu setengah-siklus tanda d; panjang langkah terukur = |d| puncak.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np

from .filters import OneEuroFilter


@dataclass
class StepConfig:
    window_s: float = 1.0
    walk_on_speed: float = 0.25
    walk_off_speed: float = 0.12
    walk_off_hold_s: float = 0.5
    deadband_m: float = 0.03
    min_peak_m: float = 0.12
    drop_abs_m: float = 0.015
    drop_frac: float = 0.12
    min_interval_s: float = 0.25
    invalid_reset_s: float = 0.6
    heading_alpha: float = 0.2
    one_euro_min_cutoff: float = 3.0
    one_euro_beta: float = 0.05


@dataclass
class StepEvent:
    t: float
    separation_m: float
    side: int
    index: int


class StepCounter:
    def __init__(self, cfg: Optional[StepConfig] = None):
        self.cfg = cfg or StepConfig()
        self.step_count = 0
        self._f = OneEuroFilter(self.cfg.one_euro_min_cutoff, self.cfg.one_euro_beta)
        self._hist: Deque[tuple] = deque()
        self.walking = False
        self.speed = 0.0
        self.heading: Optional[np.ndarray] = None
        self._below_since: Optional[float] = None
        self._invalid_since: Optional[float] = None
        self._last_step_t = -1e9
        self._intervals: Deque[float] = deque(maxlen=6)
        self._reset_machine()

    def _reset_machine(self) -> None:
        self._sign = 0
        self._peak = 0.0
        self._peak_t = 0.0
        self._emitted = False
        self._f.reset()

    def reset_counter(self) -> None:
        self.step_count = 0

    @property
    def cadence_spm(self) -> Optional[float]:
        if len(self._intervals) < 3:
            return None
        return 60.0 / float(np.median(self._intervals))

    def _update_walk(self, t: float, pelvis_xz: np.ndarray) -> None:
        c = self.cfg
        self._hist.append((t, pelvis_xz.copy()))
        while self._hist and t - self._hist[0][0] > c.window_s:
            self._hist.popleft()
        if len(self._hist) < 3 or t - self._hist[0][0] < 0.5 * c.window_s:
            return
        dt = t - self._hist[0][0]
        v = (pelvis_xz - self._hist[0][1]) / dt
        self.speed = float(np.linalg.norm(v))
        if not self.walking:
            if self.speed >= c.walk_on_speed:
                self.walking = True
                self._below_since = None
        else:
            if self.speed < c.walk_off_speed:
                self._below_since = self._below_since if self._below_since is not None else t
                if t - self._below_since >= c.walk_off_hold_s:
                    self.walking = False
                    self.heading = None
                    self._reset_machine()
            else:
                self._below_since = None
        if self.walking and self.speed >= c.walk_on_speed:
            u_new = v / self.speed
            if self.heading is None:
                self.heading = u_new
            else:
                if float(np.dot(u_new, self.heading)) < 0.0:   # balik arah mendadak
                    self._reset_machine()
                    self.heading = u_new
                else:
                    h = (1 - c.heading_alpha) * self.heading + c.heading_alpha * u_new
                    self.heading = h / (np.linalg.norm(h) + 1e-9)

    def update(self, t: float, pelvis_xz: Optional[np.ndarray],
               l_ankle: Optional[np.ndarray], r_ankle: Optional[np.ndarray]) -> Optional[StepEvent]:
        c = self.cfg
        valid = pelvis_xz is not None and l_ankle is not None and r_ankle is not None
        if not valid:
            self._invalid_since = self._invalid_since if self._invalid_since is not None else t
            if t - self._invalid_since > c.invalid_reset_s:
                self._reset_machine()
                self._hist.clear()
                self.walking = False
                self.heading = None
            return None
        self._invalid_since = None
        self._update_walk(t, np.asarray(pelvis_xz, dtype=float))
        if not self.walking or self.heading is None:
            return None

        sep_xz = np.array([l_ankle[0] - r_ankle[0], l_ankle[2] - r_ankle[2]])
        d = self._f(float(np.dot(sep_xz, self.heading)), t)
        s = 0 if abs(d) < c.deadband_m else (1 if d > 0 else -1)
        ev: Optional[StepEvent] = None
        if s != 0 and s != self._sign:
            self._sign, self._peak, self._peak_t, self._emitted = s, abs(d), t, False
        elif s != 0:
            if abs(d) > self._peak:
                self._peak, self._peak_t = abs(d), t
            elif (not self._emitted and self._peak >= c.min_peak_m
                  and self._peak - abs(d) >= max(c.drop_abs_m, c.drop_frac * self._peak)):
                self._emitted = True
                if self._peak_t - self._last_step_t >= c.min_interval_s:
                    if self._last_step_t > 0:
                        self._intervals.append(self._peak_t - self._last_step_t)
                    self._last_step_t = self._peak_t
                    self.step_count += 1
                    ev = StepEvent(self._peak_t, self._peak, self._sign, self.step_count)
        return ev

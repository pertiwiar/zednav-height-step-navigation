"""Modul 1 - Automatic Height Estimation.

Tiga estimator per frame (rasio antropometri Winter / Drillis-Contini):
  mata   : H = tinggi_mata  / 0.936      (butuh lantai)
  bahu   : H = tinggi_bahu  / 0.818      (butuh lantai)
  tungkai: H = (paha+betis) / 0.491      (jarak 3D antar-keypoint, tanpa lantai)
Hanya diperbarui saat tubuh utuh, tegak, tidak terpotong frame, dalam rentang jarak.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from .body38 import Skeleton38
from .filters import RobustWindow


@dataclass
class HeightConfig:
    min_kp_conf: float = 50.0
    min_dist_m: float = 1.0
    max_dist_m: float = 6.0
    max_trunk_tilt_deg: float = 25.0
    min_thigh_verticality: float = 0.6     # |dy|/panjang paha; menolak duduk/jongkok
    foot_floor_tol: tuple = (-0.15, 0.25)  # y titik kaki terendah relatif lantai
    ratio_eye: float = 0.936
    ratio_shoulder: float = 0.818
    ratio_leg: float = 0.491               # 0.245 (paha) + 0.246 (betis)
    weights: Dict[str, float] = field(default_factory=lambda: {"eye": 0.35, "shoulder": 0.25, "leg": 0.40})
    disagree_frac: float = 0.08
    plausible: tuple = (1.00, 2.20)
    buffer_size: int = 90
    min_samples: int = 20
    converge_samples: int = 45
    converge_std_m: float = 0.03
    ema_alpha: float = 0.08
    max_rate_m_s: float = 0.03
    outlier_m: float = 0.12


@dataclass
class HeightState:
    height_m: Optional[float] = None
    converged: bool = False
    n_samples: int = 0
    updated: bool = False
    reason: str = "INIT"
    raw_m: Optional[float] = None
    parts: Dict[str, float] = field(default_factory=dict)


class HeightEstimator:
    def __init__(self, cfg: Optional[HeightConfig] = None):
        self.cfg = cfg or HeightConfig()
        self.buf = RobustWindow(self.cfg.buffer_size)
        self.height: Optional[float] = None
        self.converged = False
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self.buf.clear()
        self.height = None
        self.converged = False
        self._t_prev = None

    def _state(self, reason: str, updated=False, raw=None, parts=None) -> HeightState:
        return HeightState(self.height, self.converged, len(self.buf), updated, reason, raw, parts or {})

    def update(self, sk: Skeleton38, t: float, cam_pos: Optional[np.ndarray],
               floor_y: Optional[float], in_frame: bool = True) -> HeightState:
        c = self.cfg
        names = ["PELVIS", "NECK", "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP",
                 "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE"]
        P = {n: sk.p(n) for n in names}
        if any(v is None for v in P.values()):
            return self._state("BODY_NOT_FULL")
        eye = sk.mid("LEFT_EYE", "RIGHT_EYE")
        if eye is None:
            eye = sk.mid("LEFT_EAR", "RIGHT_EAR")
        if eye is None:
            return self._state("HEAD_NOT_VISIBLE")
        if not in_frame:
            return self._state("BODY_CUT_BY_FRAME")
        if cam_pos is not None:
            d = float(np.linalg.norm(P["PELVIS"] - cam_pos))
            if not (c.min_dist_m <= d <= c.max_dist_m):
                return self._state("OUT_OF_RANGE")

        trunk = P["NECK"] - P["PELVIS"]
        n = np.linalg.norm(trunk)
        if n < 1e-6 or np.degrees(np.arccos(np.clip(trunk[1] / n, -1, 1))) > c.max_trunk_tilt_deg:
            return self._state("NOT_UPRIGHT")

        legs = []
        for s in ("LEFT", "RIGHT"):
            thigh = P[f"{s}_KNEE"] - P[f"{s}_HIP"]
            shank = P[f"{s}_ANKLE"] - P[f"{s}_KNEE"]
            lt, ls = np.linalg.norm(thigh), np.linalg.norm(shank)
            if lt < 1e-6 or ls < 1e-6 or abs(thigh[1]) / lt < c.min_thigh_verticality:
                return self._state("NOT_STANDING")
            if not (0.7 <= lt / ls <= 1.4):
                return self._state("LEG_GEOMETRY_INVALID")
            legs.append(lt + ls)

        parts: Dict[str, float] = {"leg": float(np.mean(legs)) / c.ratio_leg}

        # Estimator berbasis lantai: hanya jika lantai konsisten dengan posisi kaki.
        floor_ok = False
        if floor_y is not None:
            foot_names = ["LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL",
                          "LEFT_BIG_TOE", "RIGHT_BIG_TOE"]
            ys = [sk.p(nm)[1] for nm in foot_names if sk.p(nm) is not None]
            lo, hi = c.foot_floor_tol
            floor_ok = bool(ys) and (lo <= min(ys) - floor_y <= hi)
        if floor_ok:
            sh = 0.5 * (P["LEFT_SHOULDER"] + P["RIGHT_SHOULDER"])
            parts["eye"] = float(eye[1] - floor_y) / c.ratio_eye
            parts["shoulder"] = float(sh[1] - floor_y) / c.ratio_shoulder

        vals = np.array(list(parts.values()))
        med = float(np.median(vals))
        if len(parts) >= 3:
            parts = {k: v for k, v in parts.items() if abs(v - med) / med <= c.disagree_frac}
        elif len(parts) == 2 and abs(vals[0] - vals[1]) / med > 2 * c.disagree_frac:
            return self._state("ESTIMATORS_DISAGREE", parts=parts)
        w = np.array([c.weights[k] for k in parts])
        raw = float(np.dot(w, [parts[k] for k in parts]) / w.sum())

        if not (c.plausible[0] <= raw <= c.plausible[1]):
            return self._state("IMPLAUSIBLE", raw=raw, parts=parts)
        if self.converged and self.height is not None and abs(raw - self.height) > c.outlier_m:
            return self._state("OUTLIER", raw=raw, parts=parts)

        self.buf.add(raw)
        if len(self.buf) >= c.min_samples:
            target = self.buf.median()
            if self.height is None:
                self.height = target
            else:
                dt = max(t - (self._t_prev if self._t_prev is not None else t), 1e-3)
                step = c.ema_alpha * (target - self.height)
                lim = c.max_rate_m_s * dt
                self.height += float(np.clip(step, -lim, lim))
            self._t_prev = t
            std = self.buf.std()
            self.converged = len(self.buf) >= c.converge_samples and std is not None and std <= c.converge_std_m
        return self._state("OK", updated=True, raw=raw, parts=parts)

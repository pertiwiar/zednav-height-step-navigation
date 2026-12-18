"""Modul 4 - Navigation ke target, evaluasi jarak, dan konteks ruangan (RoomContext).

Frame: WORLD, RIGHT_HANDED_Y_UP, meter. Bidang horizontal = (x, z).
Bearing: + = target di KANAN arah jalan, - = di KIRI.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .filters import OneEuroVec


# --------------------------------------------------------------------------- Room / frame
@dataclass
class CameraContext:
    t: float
    cam_pos: Optional[np.ndarray] = None
    pos_tracking_state: str = "UNKNOWN"      # nama POSITIONAL_TRACKING_STATE
    odometry_status: str = "UNKNOWN"         # nama ODOMETRY_STATUS
    spatial_memory_status: str = "UNKNOWN"   # nama SPATIAL_MEMORY_STATUS
    img_wh: tuple = (0, 0)


class RoomContext:
    """Menjaga konsistensi koordinat. TIDAK mengklaim mengetahui identitas ruangan.

    Epoch baru dibuat bila frame koordinat kehilangan kontinuitas (lompatan pose kamera,
    odometry gagal lama, spatial memory LOST) atau diminta manual (request_new_room).
    Target milik epoch lama dinyatakan tidak valid.
    """

    def __init__(self, jump_thresh_m: float = 0.5, odom_fail_s: float = 0.5):
        self.epoch = 0
        self.jump_thresh_m = jump_thresh_m
        self.odom_fail_s = odom_fail_s
        self.frame_valid = False
        self.note = "WAIT_TRACKING"
        self.events: List[str] = []
        self._prev_cam: Optional[np.ndarray] = None
        self._odom_bad_since: Optional[float] = None
        self._ever_ok = False

    @property
    def label(self) -> str:
        return f"R{self.epoch}"

    def _new_epoch(self, reason: str) -> None:
        self.epoch += 1
        self.events.append(f"EPOCH->{self.epoch}: {reason}")
        self.note = f"NEW_FRAME ({reason})"

    def request_new_room(self) -> None:
        self._new_epoch("manual")

    def update(self, cam: CameraContext) -> None:
        self.events = []
        if cam.pos_tracking_state != "OK":
            self.frame_valid = False
            self.note = f"TRACKING:{cam.pos_tracking_state}"
            return
        self._ever_ok = True
        self.frame_valid = True
        self.note = "OK"
        if cam.cam_pos is not None:
            if self._prev_cam is not None and np.linalg.norm(cam.cam_pos - self._prev_cam) > self.jump_thresh_m:
                self._new_epoch("camera pose jump")
            self._prev_cam = np.asarray(cam.cam_pos, dtype=float)
        if cam.odometry_status not in ("OK", "UNKNOWN"):
            self._odom_bad_since = self._odom_bad_since if self._odom_bad_since is not None else cam.t
            if cam.t - self._odom_bad_since >= self.odom_fail_s:
                self.frame_valid = False
                self.note = f"ODOMETRY:{cam.odometry_status}"
        else:
            if self._odom_bad_since is not None and not self.frame_valid:
                self._new_epoch("odometry recovered after failure")
            self._odom_bad_since = None
        sms = cam.spatial_memory_status
        if sms == "LOST":
            self.frame_valid = False
            self.note = "SPATIAL_MEMORY:LOST"
            self._new_epoch("spatial memory lost")
        elif sms == "LOOP_CLOSED":
            self.note = "LOOP_CLOSED (relocalized / koordinat dapat bergeser kecil)"
        elif sms == "KNOWN_MAP":
            self.note = "KNOWN_MAP (terlokalisasi di area map)"


# --------------------------------------------------------------------------- Target
@dataclass
class Target:
    xyz: np.ndarray
    epoch: int
    label: str = "target"


@dataclass
class NavState:
    status: str = "NO_TARGET"
    dist_h: Optional[float] = None
    dist_3d: Optional[float] = None
    bearing_deg: Optional[float] = None
    progress: Optional[float] = None
    steps_remaining: Optional[float] = None
    d0: Optional[float] = None


class NavigationModule:
    def __init__(self, arrive_radius_m: float = 0.5):
        self.target: Optional[Target] = None
        self.d0: Optional[float] = None
        self.arrive_radius_m = arrive_radius_m
        self.arrived = False

    def set_target(self, xyz, epoch: int, label: str = "target") -> None:
        self.target = Target(np.asarray(xyz, dtype=float), epoch, label)
        self.d0 = None
        self.arrived = False

    def clear_target(self) -> None:
        self.target, self.d0, self.arrived = None, None, False

    def compute(self, user_pos: Optional[np.ndarray], heading: Optional[np.ndarray],
                step_len: Optional[float], room: RoomContext, user_visible: bool) -> NavState:
        if self.target is None:
            return NavState("NO_TARGET")
        if self.target.epoch != room.epoch:
            return NavState("TARGET_FRAME_INVALID")
        if not room.frame_valid:
            return NavState("FRAME_NOT_VALID")
        if not user_visible or user_pos is None:
            return NavState("USER_NOT_VISIBLE", d0=self.d0)
        delta = self.target.xyz - user_pos
        dh = float(np.hypot(delta[0], delta[2]))
        d3 = float(np.linalg.norm(delta))
        if self.d0 is None:
            self.d0 = dh
        bearing = None
        if heading is not None and dh > 1e-6:
            w = np.array([delta[0], delta[2]]) / dh
            u = np.asarray(heading, dtype=float)
            cross = u[0] * w[1] - u[1] * w[0]
            bearing = math.degrees(math.atan2(cross, float(np.dot(u, w))))
        prog = None if not self.d0 else float(np.clip(1.0 - dh / self.d0, 0.0, 1.0))
        rem = dh / step_len if step_len else None
        self.arrived = dh <= self.arrive_radius_m
        return NavState("ARRIVED" if self.arrived else "NAVIGATING", dh, d3, bearing, prog, rem, self.d0)


# --------------------------------------------------------------------------- Odometri referensi
class PathOdometer:
    """Panjang lintasan pelvis (xz) hasil depth - referensi pembanding, BUKAN ground truth."""

    def __init__(self, deadband_m: float = 0.015):
        self.f = OneEuroVec(2, min_cutoff=1.0, beta=0.5)
        self.deadband = deadband_m
        self.total = 0.0
        self._last: Optional[np.ndarray] = None

    def break_continuity(self) -> None:
        """Dipanggil saat pengguna hilang / ID berganti: celah tidak dihitung."""
        self._last = None
        self.f.reset()

    def reset(self) -> None:
        self.total = 0.0
        self.break_continuity()

    def update(self, t: float, pelvis_xz: np.ndarray) -> float:
        p = self.f(pelvis_xz, t)
        if self._last is None:
            self._last = p
            return self.total
        d = float(np.linalg.norm(p - self._last))
        if d >= self.deadband:
            self.total += d
            self._last = p
        return self.total


# --------------------------------------------------------------------------- Evaluasi
class NavEvaluator:
    """Bandingkan jarak prediksi (langkah x panjang) vs lintasan pelvis vs pengurangan jarak ke target."""

    def __init__(self):
        self.active = False
        self.s0 = self.p0 = self.n0 = 0.0
        self.d0: Optional[float] = None

    def begin(self, step_dist: float, path: float, steps: int, d0: Optional[float]) -> None:
        self.active, self.s0, self.p0, self.n0, self.d0 = True, step_dist, path, steps, d0

    def snapshot(self, step_dist: float, path: float, steps: int, d_now: Optional[float]) -> dict:
        if not self.active:
            return {}
        pred = step_dist - self.s0
        act = path - self.p0
        out = {"steps": steps - self.n0, "pred_m": pred, "path_m": act}
        out["err_vs_path_m"] = pred - act
        out["err_vs_path_pct"] = 100.0 * (pred - act) / act if act > 0.3 else None
        if self.d0 is not None and d_now is not None:
            prog = self.d0 - d_now
            out["progress_m"] = prog
            out["err_vs_progress_m"] = pred - prog
        return out

"""Orkestrasi per-frame. Murni Python/NumPy: input berupa BodyInput + CameraContext
yang dibangun oleh adapter PyZED di main."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .body38 import Skeleton38
from .height_estimation import HeightConfig, HeightEstimator, HeightState
from .navigation import (CameraContext, NavEvaluator, NavigationModule, NavState,
                         PathOdometer, RoomContext)
from .step_counting import StepConfig, StepCounter, StepEvent
from .step_length import StepLengthConfig, StepLengthEstimator


@dataclass
class BodyInput:
    id: int
    ok: bool                       # tracking_state == OK
    conf: float
    kp: np.ndarray                 # (38,3) WORLD, meter
    kp_conf: np.ndarray            # (38,)
    kp2d: Optional[np.ndarray] = None
    bbox_height: Optional[float] = None   # hanya diagnostik (dimensions[1])


@dataclass
class PipelineConfig:
    min_kp_conf: float = 50.0
    frame_margin_px: int = 8
    reid_window_s: float = 30.0
    reid_height_tol_m: float = 0.05
    lost_after_s: float = 1.0
    height: HeightConfig = field(default_factory=HeightConfig)
    step: StepConfig = field(default_factory=StepConfig)
    step_len: StepLengthConfig = field(default_factory=StepLengthConfig)


class UserSession:
    def __init__(self, user_id: int, cfg: PipelineConfig):
        self.id = user_id
        self.height = HeightEstimator(cfg.height)
        self.counter = StepCounter(cfg.step)
        self.step_len = StepLengthEstimator(cfg.step_len)
        self.pending_prior: Optional[dict] = None   # profil lama menunggu verifikasi tinggi
        self.reid_verified = False


@dataclass
class FrameResult:
    t: float = 0.0
    status: str = "NO_USER"
    user_id: Optional[int] = None
    track_state: str = "NONE"
    conf: Optional[float] = None
    height: HeightState = field(default_factory=HeightState)
    step_len: Optional[float] = None
    step_ratio: Optional[float] = None
    steps: int = 0
    step_dist: float = 0.0
    path_dist: float = 0.0
    speed: float = 0.0
    cadence: Optional[float] = None
    heading: Optional[np.ndarray] = None
    pelvis: Optional[np.ndarray] = None
    nav: NavState = field(default_factory=NavState)
    eval: dict = field(default_factory=dict)
    room_epoch: int = 0
    room_note: str = ""
    events: List[str] = field(default_factory=list)
    bbox_height: Optional[float] = None
    step_event: Optional[StepEvent] = None


class NavigationPipeline:
    def __init__(self, idx: Dict[str, int], cfg: Optional[PipelineConfig] = None):
        self.idx = idx
        self.cfg = cfg or PipelineConfig()
        self.room = RoomContext()
        self.nav = NavigationModule()
        self.odo = PathOdometer()
        self.evaluator = NavEvaluator()
        self.session: Optional[UserSession] = None
        self.archive: Optional[dict] = None
        self.total_steps = 0
        self.total_step_dist = 0.0
        self._lost_since: Optional[float] = None
        self._last_t = 0.0

    # ----- API publik
    def set_target(self, xyz, label: str = "target") -> None:
        self.nav.set_target(xyz, self.room.epoch, label)
        self.evaluator.begin(self.total_step_dist, self.odo.total, self.total_steps, None)

    def clear_target(self) -> None:
        self.nav.clear_target()
        self.evaluator.active = False

    def reset_counters(self) -> None:
        self.total_steps, self.total_step_dist = 0, 0.0
        self.odo.reset()
        if self.session:
            self.session.counter.reset_counter()
        self.evaluator.begin(0.0, 0.0, 0, self.nav.d0)

    def request_new_room(self) -> None:
        self.room.request_new_room()
        self.nav.clear_target()
        self.odo.break_continuity()

    # ----- internal
    def _in_frame(self, b: BodyInput, wh) -> bool:
        if b.kp2d is None or not wh or wh[0] <= 0:
            return True
        m = self.cfg.frame_margin_px
        for n in ("LEFT_EYE", "RIGHT_EYE", "LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL"):
            i = self.idx.get(n)
            if i is None or i >= len(b.kp2d):
                continue
            x, y = b.kp2d[i]
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            if x < m or y < m or x > wh[0] - m or y > wh[1] - m:
                return False
        return True

    def _choose(self, bodies: List[BodyInput], cam_pos) -> Optional[BodyInput]:
        ok = [b for b in bodies if b.ok]
        if not ok:
            return None
        if self.session is not None:
            for b in ok:
                if b.id == self.session.id:
                    return b
        def dist(b):
            p = b.kp[self.idx["PELVIS"]]
            if cam_pos is None or not np.all(np.isfinite(p)):
                return 0.0
            return float(np.linalg.norm(p - cam_pos))
        return min(ok, key=dist)

    def _start_session(self, b: BodyInput, t: float) -> None:
        sess = UserSession(b.id, self.cfg)
        if self.archive and (t - self.archive["t_lost"]) <= self.cfg.reid_window_s:
            sess.pending_prior = dict(self.archive)
        self.archive = None
        self.session = sess
        self.odo.break_continuity()

    def process(self, cam: CameraContext, bodies: List[BodyInput]) -> FrameResult:
        t = cam.t
        self._last_t = t
        self.room.update(cam)
        res = FrameResult(t=t, room_epoch=self.room.epoch, room_note=self.room.note,
                          events=list(self.room.events))
        if self.room.events:
            self.nav.clear_target() if self.nav.target and self.nav.target.epoch != self.room.epoch else None
            self.odo.break_continuity()

        b = self._choose(bodies, cam.cam_pos)
        if b is None:
            if self.session is not None:
                self._lost_since = self._lost_since if self._lost_since is not None else t
                if t - self._lost_since >= self.cfg.lost_after_s:
                    h = self.session.height
                    self.archive = {"t_lost": self._lost_since, "height": h.height,
                                    "converged": h.converged, "k": self.session.step_len.personal_ratio}
                    self.session = None
                    self.odo.break_continuity()
                    res.events.append("USER_LOST")
            res.status = "USER_NOT_VISIBLE"
            self._fill_totals(res)
            res.nav = self.nav.compute(None, None, None, self.room, False)
            return res
        self._lost_since = None

        if self.session is None or self.session.id != b.id:
            if self.session is not None:
                res.events.append(f"ID_CHANGED {self.session.id}->{b.id}")
            self._start_session(b, t)
            res.events.append(f"NEW_SESSION id={b.id}")
        s = self.session
        assert s is not None

        sk = Skeleton38(b.kp, b.kp_conf, self.idx, self.cfg.min_kp_conf)
        floor_y = 0.0 if cam.pos_tracking_state == "OK" else None
        hs = s.height.update(sk, t, cam.cam_pos, floor_y, self._in_frame(b, cam.img_wh))
        s.step_len.set_height(hs.height_m)

        # verifikasi re-identifikasi berdasarkan kecocokan tinggi
        if s.pending_prior is not None and hs.converged and hs.height_m is not None:
            pr = s.pending_prior
            if pr.get("height") is not None and abs(hs.height_m - pr["height"]) <= self.cfg.reid_height_tol_m:
                if pr.get("k"):
                    s.step_len.adopt_ratio(pr["k"])
                s.reid_verified = True
                res.events.append("REID_VERIFIED (tinggi cocok)")
            else:
                res.events.append("REID_REJECTED (tinggi beda) -> profil baru")
            s.pending_prior = None

        pelvis = sk.p("PELVIS")
        la, ra = sk.p("LEFT_ANKLE"), sk.p("RIGHT_ANKLE")
        pelvis_xz = None if pelvis is None else np.array([pelvis[0], pelvis[2]])
        ev = s.counter.update(t, pelvis_xz, la, ra) if (self.room.frame_valid) else None
        if pelvis_xz is not None and self.room.frame_valid:
            self.odo.update(t, pelvis_xz)

        if ev is not None and hs.height_m is not None:
            s.step_len.on_step(ev.separation_m)
            L = s.step_len.value or 0.0
            self.total_steps += 1
            self.total_step_dist += L
            res.step_event = ev
        elif ev is not None:
            self.total_steps += 1    # langkah terhitung, jarak belum bisa (tinggi belum ada)

        res.user_id = b.id
        res.track_state = "OK"
        res.conf = b.conf
        res.height = hs
        res.step_len = s.step_len.value
        res.step_ratio = s.step_len.personal_ratio
        res.speed = s.counter.speed
        res.cadence = s.counter.cadence_spm
        res.heading = s.counter.heading
        res.pelvis = pelvis
        res.bbox_height = b.bbox_height
        res.status = "TRACKING"
        self._fill_totals(res)

        res.nav = self.nav.compute(pelvis, s.counter.heading, res.step_len, self.room, True)
        if self.nav.target is not None and self.nav.d0 is not None and self.evaluator.d0 is None:
            self.evaluator.d0 = self.nav.d0
        if self.evaluator.active:
            res.eval = self.evaluator.snapshot(self.total_step_dist, self.odo.total, self.total_steps,
                                               res.nav.dist_h)
        return res

    def _fill_totals(self, res: FrameResult) -> None:
        res.steps = self.total_steps
        res.step_dist = self.total_step_dist
        res.path_dist = self.odo.total

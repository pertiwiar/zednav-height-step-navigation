"""Overlay OpenCV: skeleton BODY_38, ID, tinggi, langkah, jarak, target, status."""
from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np

from .body38 import BONES
from .pipeline import BodyInput, FrameResult


def _col(conf: float):
    if not np.isfinite(conf):
        return (128, 128, 128)
    if conf >= 70:
        return (0, 200, 0)
    if conf >= 50:
        return (0, 200, 255)
    return (0, 0, 255)


def draw_skeleton(img: np.ndarray, b: BodyInput, idx: Dict[str, int], min_draw_conf: float = 30.0) -> Optional[tuple]:
    """Gambar skeleton dari keypoint_2d. Mengembalikan titik jangkar (kepala) untuk label."""
    if b.kp2d is None:
        return None
    h, w = img.shape[:2]
    pts = {}
    for n, i in idx.items():
        if i >= len(b.kp2d):
            continue
        x, y = b.kp2d[i]
        c = b.kp_conf[i] if i < len(b.kp_conf) else np.nan
        if np.isfinite(x) and np.isfinite(y) and np.isfinite(c) and c >= min_draw_conf and 0 <= x < w and 0 <= y < h:
            pts[n] = (int(x), int(y), c)
    for a, c in BONES:
        if a in pts and c in pts:
            cv2.line(img, pts[a][:2], pts[c][:2], (255, 200, 0), 2, cv2.LINE_AA)
    for n, (x, y, c) in pts.items():
        cv2.circle(img, (x, y), 3, _col(c), -1, cv2.LINE_AA)
    return pts.get("NOSE", pts.get("NECK", None))


def _put(img, text, org, color=(255, 255, 255), scale=0.5):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_overlay(img: np.ndarray, r: FrameResult, fps: float, gt_height: Optional[float] = None) -> None:
    lines = []
    ok = r.status == "TRACKING"
    h = r.height
    lines.append((f"ID: {r.user_id if r.user_id is not None else '-'}   Track: {r.track_state}   "
                  f"Conf: {'-' if r.conf is None else f'{r.conf:.0f}'}   FPS: {fps:.0f}",
                  (0, 255, 0) if ok else (0, 0, 255)))
    if h.height_m is not None:
        conv = "stabil" if h.converged else f"menghitung ({h.n_samples})"
        extra = f"  err GT {100*(h.height_m-gt_height):+.1f} cm" if gt_height else ""
        lines.append((f"Tinggi: {100*h.height_m:.1f} cm [{conv}]{extra}", (255, 255, 255)))
    else:
        lines.append((f"Tinggi: -  ({h.reason}, n={h.n_samples})", (0, 200, 255)))
    if r.step_len is not None:
        lines.append((f"Panjang langkah: {100*r.step_len:.1f} cm ({r.step_ratio:.3f} H)", (255, 255, 255)))
    else:
        lines.append(("Panjang langkah: -", (0, 200, 255)))
    cad = "-" if r.cadence is None else f"{r.cadence:.0f}"
    lines.append((f"Langkah: {r.steps}   Kec: {r.speed:.2f} m/s   Kadens: {cad} spm", (255, 255, 255)))
    lines.append((f"Jarak (langkah): {r.step_dist:.2f} m   Lintasan pelvis: {r.path_dist:.2f} m", (255, 255, 255)))

    n = r.nav
    if n.status in ("NAVIGATING", "ARRIVED"):
        brg = "-" if n.bearing_deg is None else f"{n.bearing_deg:+.0f} deg ({'kanan' if n.bearing_deg > 0 else 'kiri'})"
        rem = "-" if n.steps_remaining is None else f"{n.steps_remaining:.0f}"
        prog = "-" if n.progress is None else f"{100*n.progress:.0f}%"
        lines.append((f"TARGET {n.status}: {n.dist_h:.2f} m (3D {n.dist_3d:.2f})  bearing {brg}", (0, 255, 255)))
        lines.append((f"Sisa ~{rem} langkah   Progres {prog}", (0, 255, 255)))
    else:
        lines.append((f"Target: {n.status}  (klik video untuk set target)", (0, 200, 255)))
    e = r.eval
    if e:
        pct = "-" if e.get("err_vs_path_pct") is None else f"{e['err_vs_path_pct']:+.1f}%"
        lines.append((f"Eval: prediksi {e['pred_m']:.2f} m vs lintasan {e['path_m']:.2f} m (galat {pct})", (255, 180, 255)))
    lines.append((f"Ruang: {r.room_epoch}  Frame: {r.room_note}", (200, 200, 200)))
    if r.status != "TRACKING":
        lines.append((f"STATUS: {r.status}  (jarak/langkah tidak dihitung saat tidak terlihat)", (0, 0, 255)))
    for ev in r.events:
        lines.append((f"! {ev}", (0, 165, 255)))

    pad, lh = 8, 20
    box_w = min(img.shape[1] - 2 * pad, 640)
    overlay = img.copy()
    cv2.rectangle(overlay, (pad, pad), (pad + box_w, pad + lh * len(lines) + 8), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
    for i, (txt, col) in enumerate(lines):
        _put(img, txt, (pad + 6, pad + 18 + i * lh), col)

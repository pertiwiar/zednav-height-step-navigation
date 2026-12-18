"""Akses keypoint BODY_38 berdasarkan NAMA (bukan angka indeks hardcode).

Indeks di-resolve saat runtime dari enum PyZED: sl.BODY_38_PARTS.<NAMA>.value
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

REQUIRED = (
    "PELVIS", "NECK",
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_HIP", "RIGHT_HIP",
    "LEFT_KNEE", "RIGHT_KNEE",
    "LEFT_ANKLE", "RIGHT_ANKLE",
    "LEFT_EYE", "RIGHT_EYE",
)
OPTIONAL = (
    "NOSE", "LEFT_EAR", "RIGHT_EAR",
    "LEFT_HEEL", "RIGHT_HEEL",
    "LEFT_BIG_TOE", "RIGHT_BIG_TOE", "LEFT_SMALL_TOE", "RIGHT_SMALL_TOE",
    "SPINE_1", "SPINE_2", "SPINE_3",
    "LEFT_CLAVICLE", "RIGHT_CLAVICLE",
    "LEFT_ELBOW", "RIGHT_ELBOW", "LEFT_WRIST", "RIGHT_WRIST",
)

# Pasangan tulang untuk visualisasi (hanya digambar jika kedua nama ter-resolve).
BONES: Tuple[Tuple[str, str], ...] = (
    ("PELVIS", "SPINE_1"), ("SPINE_1", "SPINE_2"), ("SPINE_2", "SPINE_3"), ("SPINE_3", "NECK"),
    ("NECK", "NOSE"), ("NOSE", "LEFT_EYE"), ("NOSE", "RIGHT_EYE"),
    ("LEFT_EYE", "LEFT_EAR"), ("RIGHT_EYE", "RIGHT_EAR"),
    ("NECK", "LEFT_CLAVICLE"), ("NECK", "RIGHT_CLAVICLE"),
    ("LEFT_CLAVICLE", "LEFT_SHOULDER"), ("RIGHT_CLAVICLE", "RIGHT_SHOULDER"),
    ("LEFT_SHOULDER", "LEFT_ELBOW"), ("LEFT_ELBOW", "LEFT_WRIST"),
    ("RIGHT_SHOULDER", "RIGHT_ELBOW"), ("RIGHT_ELBOW", "RIGHT_WRIST"),
    ("PELVIS", "LEFT_HIP"), ("PELVIS", "RIGHT_HIP"),
    ("LEFT_HIP", "LEFT_KNEE"), ("LEFT_KNEE", "LEFT_ANKLE"),
    ("RIGHT_HIP", "RIGHT_KNEE"), ("RIGHT_KNEE", "RIGHT_ANKLE"),
    ("LEFT_ANKLE", "LEFT_HEEL"), ("LEFT_ANKLE", "LEFT_BIG_TOE"), ("LEFT_ANKLE", "LEFT_SMALL_TOE"),
    ("RIGHT_ANKLE", "RIGHT_HEEL"), ("RIGHT_ANKLE", "RIGHT_BIG_TOE"), ("RIGHT_ANKLE", "RIGHT_SMALL_TOE"),
)


def resolve_indices(enum_cls) -> Tuple[Dict[str, int], List[str]]:
    """Resolve nama -> indeks dari enum (mis. sl.BODY_38_PARTS).

    Mengembalikan (idx, optional_hilang). Melempar RuntimeError bila ada nama wajib yang tidak ada.
    """
    idx: Dict[str, int] = {}
    missing_req: List[str] = []
    missing_opt: List[str] = []
    for name in REQUIRED + OPTIONAL:
        member = getattr(enum_cls, name, None)
        if member is None:
            (missing_req if name in REQUIRED else missing_opt).append(name)
            continue
        idx[name] = int(getattr(member, "value", member))
    if missing_req:
        avail = sorted(n for n in dir(enum_cls) if n.isupper())
        raise RuntimeError(
            f"Nama keypoint wajib tidak ditemukan di enum: {missing_req}. Nama tersedia: {avail}"
        )
    return idx, missing_opt


class Skeleton38:
    """Pembungkus satu frame skeleton: kp (38,3) meter, conf (38,) skala 0-100."""

    def __init__(self, kp: np.ndarray, conf: np.ndarray, idx: Dict[str, int], min_conf: float):
        self.kp = np.asarray(kp, dtype=float)
        self.conf = np.asarray(conf, dtype=float)
        self.idx = idx
        self.min_conf = min_conf

    def p(self, name: str) -> Optional[np.ndarray]:
        i = self.idx.get(name)
        if i is None or i >= len(self.kp):
            return None
        v = self.kp[i]
        c = self.conf[i] if i < len(self.conf) else np.nan
        if not np.all(np.isfinite(v)) or not np.isfinite(c) or c < self.min_conf:
            return None
        return v

    def mid(self, a: str, b: str) -> Optional[np.ndarray]:
        pa, pb = self.p(a), self.p(b)
        if pa is None or pb is None:
            return None
        return 0.5 * (pa + pb)

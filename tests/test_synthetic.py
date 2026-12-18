"""Uji logika dengan skeleton sintetis (tanpa kamera). Menguji kode, bukan akurasi ZED nyata.
Jalankan: python -I tests/test_synthetic.py  (dari folder zed_nav)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from zednav.body38 import REQUIRED, OPTIONAL
from zednav.pipeline import NavigationPipeline, BodyInput
from zednav.navigation import CameraContext

NAMES = list(REQUIRED + OPTIONAL)
IDX = {n: i for i, n in enumerate(NAMES)}
N = 38
rng = np.random.default_rng(0)


def skeleton(H, p_xz, u, d, noise=0.01, lift=0.0):
    """Pelvis di p_xz (m), arah jalan u (xz), separasi ankle d (kiri-kanan, m)."""
    kp = np.full((N, 3), np.nan)
    def put(name, y, off=0.0, lat=0.0):
        side = np.array([-u[1], u[0]])  # tegak lurus u
        xz = np.asarray(p_xz) + off * np.asarray(u) + lat * side
        kp[IDX[name]] = [xz[0], y, xz[1]]
    put("PELVIS", 0.53 * H)
    put("SPINE_1", 0.60 * H); put("SPINE_2", 0.66 * H); put("SPINE_3", 0.72 * H)
    put("NECK", 0.818 * H)
    for s, lat in (("LEFT", 0.09), ("RIGHT", -0.09)):
        put(f"{s}_SHOULDER", 0.818 * H, lat=lat * H / 1.7 * 2)
        put(f"{s}_HIP", 0.530 * H, lat=lat * H / 1.7)
        put(f"{s}_EYE", 0.936 * H, lat=0.03)
        off = 0.5 * d if s == "LEFT" else -0.5 * d
        put(f"{s}_KNEE", 0.285 * H, off=off * 0.5, lat=lat * H / 1.7)
        put(f"{s}_ANKLE", 0.039 * H + (lift if s == "RIGHT" else 0), off=off, lat=lat * H / 1.7)
        put(f"{s}_HEEL", 0.01, off=off - 0.05, lat=lat * H / 1.7)
    kp += rng.normal(0, noise, kp.shape)
    return kp


def run(H, step_len_true=None, T=0.55, dur=14.0, fps=30, u=(0.0, -1.0), start=(0.0, 3.0),
        occl=None, target=None):
    u = np.array(u, float)
    s_true = step_len_true or 0.415 * H
    pipe = NavigationPipeline(IDX)
    if target is not None:
        pipe.set_target(target)
    cam = np.array([0.0, 1.4, 0.0])
    res = None
    dt = 1.0 / fps
    t = 0.0
    walk_from = 2.0
    pos = np.array(start, float)
    n_true = 0
    while t < dur:
        if t < walk_from:
            d = 0.0; speed = 0.0
        else:
            ph = (t - walk_from)
            d = s_true * np.sin(np.pi * ph / T)
            speed = s_true / T
            pos = pos + u * speed * dt
        kp = skeleton(H, pos, u, d)
        conf = np.full(N, 80.0)
        ok = True
        if occl and occl[0] <= t < occl[1]:
            kp[[IDX["LEFT_ANKLE"], IDX["RIGHT_ANKLE"], IDX["LEFT_KNEE"], IDX["RIGHT_KNEE"]]] = np.nan
        b = BodyInput(id=1, ok=ok, conf=85.0, kp=kp, kp_conf=conf, kp2d=None)
        c = CameraContext(t=t, cam_pos=cam, pos_tracking_state="OK", odometry_status="OK",
                          spatial_memory_status="OFF", img_wh=(1280, 720))
        res = pipe.process(c, [b])
        t += dt
    walked = np.linalg.norm(pos - np.array(start, float))
    true_steps = int((dur - walk_from) / T)
    return pipe, res, walked, true_steps, s_true


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))
    return cond


allok = True
print("== Tinggi badan (150-175 cm), noise 1 cm ==")
for H in (1.50, 1.52, 1.65, 1.75):
    pipe, r, walked, ns, s_true = run(H)
    h = r.height.height_m
    allok &= check(f"H={H:.2f}", h is not None and abs(h - H) < 0.02,
                   f"est={h:.3f} conv={r.height.converged}")

print("== Langkah & jarak (H=1.65) ==")
pipe, r, walked, ns, s_true = run(1.65)
allok &= check("jumlah langkah", abs(r.steps - ns) <= 2, f"hit={r.steps} true~{ns}")
err = (r.step_dist - walked) / walked * 100
allok &= check("jarak langkah vs jalan nyata", abs(err) < 15, f"step={r.step_dist:.2f} walked={walked:.2f} err={err:.1f}%")
allok &= check("panjang langkah ~ benar", abs(r.step_len - s_true) < 0.08, f"est={r.step_len:.3f} true={s_true:.3f}")

print("== Personalisasi: langkah pendek pengguna 1.50 m (0.33*H) ==")
pipe, r, walked, ns, s_true = run(1.50, step_len_true=0.33 * 1.50)
allok &= check("adaptasi ke langkah aktual", abs(r.step_len - s_true) < 0.07,
               f"est={r.step_len:.3f} true={s_true:.3f} prior={0.415*1.5:.3f}")

print("== Occlusion kaki 3 detik: tinggi tidak berubah ==")
pipe, r0, *_ = run(1.65, dur=9.0)
pipe2, r1, *_ = run(1.65, dur=14.0, occl=(9.0, 12.0))
allok &= check("tinggi stabil", abs(r1.height.height_m - r0.height.height_m) < 0.03,
               f"{r0.height.height_m:.3f} vs {r1.height.height_m:.3f}")

print("== Navigasi: target 6 m di depan, sedikit ke kanan ==")
# jalan ke -z; target di x=+1 (kanan arah -z?) cek tanda bearing
pipe, r, walked, ns, s_true = run(1.65, dur=6.0, target=(1.0, 0.0, -3.0))
print("   nav:", r.nav.status, None if r.nav.dist_h is None else round(r.nav.dist_h, 2),
      None if r.nav.bearing_deg is None else round(r.nav.bearing_deg, 1), r.eval)
allok &= check("nav aktif", r.nav.status in ("NAVIGATING", "ARRIVED"))
# arah -z, kanan pengguna = -x? (kiri = -x menurut turunan di navigation.py) => target x=+1 adalah KANAN
allok &= check("bearing positif (kanan)", r.nav.bearing_deg is not None and r.nav.bearing_deg > 0,
               f"{r.nav.bearing_deg}")

print("== Epoch ruangan: lompatan pose kamera ==")
pipe = NavigationPipeline(IDX)
c = CameraContext(t=0, cam_pos=np.array([0, 1.4, 0.0]), pos_tracking_state="OK", odometry_status="OK")
pipe.process(c, [])
pipe.set_target((0, 0, -3))
c2 = CameraContext(t=1, cam_pos=np.array([4.0, 1.4, 0.0]), pos_tracking_state="OK", odometry_status="OK")
r = pipe.process(c2, [])
allok &= check("epoch naik & target dibuang", pipe.room.epoch == 1 and pipe.nav.target is None, str(r.events))

print("\nSEMUA LULUS" if allok else "\nADA YANG GAGAL")
sys.exit(0 if allok else 1)

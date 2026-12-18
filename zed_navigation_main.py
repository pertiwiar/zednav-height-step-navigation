#!/usr/bin/env python3
"""ZED 2 + Jetson Orin Nano: estimasi tinggi otomatis, panjang langkah dinamis, hitung langkah,
navigasi ke target, dan visualisasi real-time (ZED SDK 5.4.1, PyZED, BODY_38).

Kontrol: klik video = set target (posisi 3D dari point cloud WORLD) | c = hapus target |
         r = reset hitungan langkah/lintasan | n = mulai ruangan/epoch baru (manual) | q/ESC = keluar
Contoh : python3 zed_navigation_main.py --model medium --log run.csv
"""
import argparse
import csv
import sys
import time

import cv2
import numpy as np
import pyzed.sl as sl

from zednav.body38 import resolve_indices
from zednav.navigation import CameraContext
from zednav.pipeline import BodyInput, NavigationPipeline
from zednav.visualization import draw_overlay, draw_skeleton


def enum_by_name(enum_cls, name, what):
    m = getattr(enum_cls, name, None)
    if m is None:
        avail = sorted(n for n in dir(enum_cls) if n.isupper())
        sys.exit(f"{what} '{name}' tidak ada di SDK ini. Tersedia: {avail}")
    return m


def ename(x) -> str:
    return getattr(x, "name", str(x))


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", default="HD720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--depth-mode", default="PERFORMANCE", help="nama sl.DEPTH_MODE (default sama dg skrip eksplorasi)")
    ap.add_argument("--model", default="medium", choices=["fast", "medium", "accurate"])
    ap.add_argument("--max-depth", type=float, default=8.0)
    ap.add_argument("--area-file", default="", help="opsional: file .area untuk relokalisasi")
    ap.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"), help="target di WORLD (m)")
    ap.add_argument("--gt-height", type=float, default=None, help="HANYA untuk evaluasi/log, tidak dipakai estimasi")
    ap.add_argument("--display-width", type=int, default=1280)
    ap.add_argument("--log", default="")
    ap.add_argument("--no-gui", action="store_true")
    return ap.parse_args()


def main():
    args = parse()
    idx, missing_opt = resolve_indices(sl.BODY_38_PARTS)
    if missing_opt:
        print("[info] nama opsional tidak ada di enum (diabaikan):", missing_opt)

    zed = sl.Camera()
    init = sl.InitParameters()
    init.camera_resolution = enum_by_name(sl.RESOLUTION, args.resolution, "Resolusi")
    init.camera_fps = args.fps
    init.depth_mode = enum_by_name(sl.DEPTH_MODE, args.depth_mode, "Depth mode")
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    init.depth_maximum_distance = args.max_depth
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        sys.exit(f"Gagal membuka kamera: {err}")

    pt = sl.PositionalTrackingParameters()
    pt.set_floor_as_origin = True          # lantai = y 0 (butuh IMU; state SEARCHING_FLOOR_PLANE sampai ketemu)
    pt.enable_pose_smoothing = False
    if args.area_file:
        pt.area_file_path = args.area_file
    err = zed.enable_positional_tracking(pt)
    if err != sl.ERROR_CODE.SUCCESS:
        zed.close(); sys.exit(f"enable_positional_tracking: {err}")

    bt = sl.BodyTrackingParameters()
    bt.detection_model = enum_by_name(
        sl.BODY_TRACKING_MODEL, {"fast": "HUMAN_BODY_FAST", "medium": "HUMAN_BODY_MEDIUM",
                                 "accurate": "HUMAN_BODY_ACCURATE"}[args.model], "Model body tracking")
    bt.body_format = sl.BODY_FORMAT.BODY_38
    bt.enable_tracking = True
    bt.enable_body_fitting = True
    bt.enable_segmentation = False
    err = zed.enable_body_tracking(bt)
    if err != sl.ERROR_CODE.SUCCESS:
        zed.close(); sys.exit(f"enable_body_tracking: {err}")

    rt = sl.RuntimeParameters()
    rt.measure3D_reference_frame = sl.REFERENCE_FRAME.WORLD
    brt = sl.BodyTrackingRuntimeParameters()
    brt.detection_confidence_threshold = 40

    bodies, image, pose, cloud = sl.Bodies(), sl.Mat(), sl.Pose(), sl.Mat()
    pipe = NavigationPipeline(idx)
    if args.target:
        pipe.set_target(args.target, "cli")

    click = {"pt": None, "scale": 1.0}
    win = "ZED Navigation"
    if not args.no_gui:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, lambda e, x, y, f, p: click.update(pt=(x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)

    logf = writer = None
    if args.log:
        logf = open(args.log, "w", newline="")
        writer = csv.writer(logf)
        writer.writerow(["t", "status", "id", "conf", "H_est_m", "H_raw_m", "H_conv", "bbox_h_m", "step_len_m",
                         "steps", "step_dist_m", "path_dist_m", "speed_mps", "nav_status", "dist_h_m",
                         "bearing_deg", "epoch", "room_note"])

    fps, t_fps, n_fps = 0.0, time.monotonic(), 0
    try:
        while True:
            if zed.grab(rt) != sl.ERROR_CODE.SUCCESS:
                continue
            try:
                t = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_milliseconds() / 1000.0
            except Exception:
                t = time.monotonic()
            zed.retrieve_bodies(bodies, brt)
            zed.retrieve_image(image, sl.VIEW.LEFT)

            pstate = zed.get_position(pose, sl.REFERENCE_FRAME.WORLD)
            cam_pos = np.array(pose.get_translation().get(), dtype=float)
            tstat = zed.get_positional_tracking_status()
            cam = CameraContext(t=t, cam_pos=cam_pos, pos_tracking_state=ename(pstate),
                                odometry_status=ename(tstat.odometry_status),
                                spatial_memory_status=ename(tstat.spatial_memory_status),
                                img_wh=(image.get_width(), image.get_height()))

            blist = []
            for b in bodies.body_list:
                dims = np.array(b.dimensions, dtype=float) if b.dimensions is not None else None
                blist.append(BodyInput(
                    id=int(b.id), ok=(ename(b.tracking_state) == "OK"), conf=float(b.confidence),
                    kp=np.array(b.keypoint, dtype=float), kp_conf=np.array(b.keypoint_confidence, dtype=float),
                    kp2d=np.array(b.keypoint_2d, dtype=float),
                    bbox_height=float(dims[1]) if dims is not None and dims.size >= 2 else None))

            # klik -> target 3D dari point cloud (WORLD); median 5x5 agar robust terhadap NaN
            if click["pt"] is not None:
                cx, cy = int(click["pt"][0] / click["scale"]), int(click["pt"][1] / click["scale"])
                click["pt"] = None
                zed.retrieve_measure(cloud, sl.MEASURE.XYZ)
                vals = []
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        e, v = cloud.get_value(cx + dx, cy + dy)
                        if e == sl.ERROR_CODE.SUCCESS and np.all(np.isfinite(v[:3])):
                            vals.append(np.array(v[:3], dtype=float))
                if len(vals) >= 5:
                    pipe.set_target(np.median(vals, axis=0), "click")
                    print("[target] WORLD xyz =", np.round(np.median(vals, axis=0), 3))
                else:
                    print("[target] tidak ada depth valid di titik klik")

            res = pipe.process(cam, blist)
            for ev in res.events:
                print(f"[{t:.2f}] {ev}")
            if res.step_event is not None:
                se = res.step_event
                print(f"[{t:.2f}] langkah #{se.index} sep={100*se.separation_m:.1f} cm "
                      f"L_est={100*(res.step_len or 0):.1f} cm")

            if writer:
                h = res.height
                writer.writerow([f"{t:.3f}", res.status, res.user_id, res.conf, h.height_m, h.raw_m, h.converged,
                                 res.bbox_height, res.step_len, res.steps, f"{res.step_dist:.3f}",
                                 f"{res.path_dist:.3f}", f"{res.speed:.3f}", res.nav.status, res.nav.dist_h,
                                 res.nav.bearing_deg, res.room_epoch, res.room_note])

            n_fps += 1
            now = time.monotonic()
            if now - t_fps >= 1.0:
                fps, n_fps, t_fps = n_fps / (now - t_fps), 0, now

            if not args.no_gui:
                frame = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
                for b in blist:
                    draw_skeleton(frame, b, idx)
                    if b.ok and res.user_id == b.id:
                        i = idx["NOSE"] if "NOSE" in idx else idx["NECK"]
                        x, y = b.kp2d[i]
                        if np.isfinite(x) and np.isfinite(y):
                            h = res.height.height_m
                            cv2.putText(frame, f"ID {b.id}" + (f" | {100*h:.0f} cm" if h else ""),
                                        (int(x) - 30, max(int(y) - 30, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                        (0, 255, 255), 2, cv2.LINE_AA)
                draw_overlay(frame, res, fps, args.gt_height)
                if frame.shape[1] > args.display_width:
                    s = args.display_width / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                    click["scale"] = s
                else:
                    click["scale"] = 1.0
                cv2.imshow(win, frame)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                elif k == ord("c"):
                    pipe.clear_target()
                elif k == ord("r"):
                    pipe.reset_counters()
                elif k == ord("n"):
                    pipe.request_new_room()
    finally:
        if logf:
            logf.close()
        cv2.destroyAllWindows()
        zed.disable_body_tracking()
        zed.disable_positional_tracking()
        zed.close()


if __name__ == "__main__":
    main()

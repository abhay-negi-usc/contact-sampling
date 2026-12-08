#!/usr/bin/env python3
"""Calibrate the hook cell's success pose to the simulation's definition: start from a hand-placed seat, probe the
eyelet from there, and fit the eyelet's pose (and the crook's place on the flange) to the CAD contact model.

THE TARGET. The simulation's success pose (hook_eyelet_model.py; pictures: hook_success_pose_views.py): the hook's
pose in the eyelet frame is the identity, i.e. the loop's top wire resting in the bottom of the crook, the shaft
vertical, the hook's plane square to the loop's, the crook mid-wire. --success-flange is the flange pose that puts
the hook there; the policy and every controller target it (kuka_hook_deploy: the eyelet = success flange x mount).

THE STEPS (robot ones over ROS2ClientV2 in the sunrise_wrapper env, as kuka_hook_probe.py; fit in mujoco_env):
  record  Put the hook at the success pose by hand first (hardware_v7.sh guide / kuka_hand_guide.py, or the pendant),
          matching the pictures. Records the flange pose there (several readings) and the static wrench, and
          reports how far it is from the current calibration: OUT/seat.json. --pose X Y Z A B C takes the pose
          typed from the pendant instead of connecting.
  probe   From that pose (the hook still seated, within START_TOL): the hook is lowered --drop-mm off the wire
          (free, inside the loop) and turned about the crook to each of a few centre orientations (nominal, yaw
          +-, tilt +- about both horizontal eyelet axes); from each centre it is moved in steps of STEP_MM along
          sampled directions (the six eyelet axes and --extra-dirs more on a Fibonacci sphere), each step commanded
          from the last command, until the hook lags its command (contact) or --reach-mm, then retraced. At HIGH
          impedance with lag-only stops (--force-n 99), the settings of the 2026-11-02 probes: at HOOK_LOW the arm
          follows ~50% of a step and sags 2.4 mm. Writes OUT/probes.npz in kuka_hook_probe.py's format.
          --sim: the same in kuka_hook_sim's iiwa with known errors (--sim-mount-error: crook position, flange
          frame, mm; --sim-seat-error: the true eyelet relative to the placed one, mm and rotation vector deg);
          --fake: a kinematic stand-in for rehearsing the flow (nothing touches).
  fit     The CAD contact model (the simulation's geometry: hook_warp_contact.WarpContact on the GPU, or the same
          meshes' signed-distance grid on the CPU / torch) gives the separation s of the hook from the eyelet at
          any hook pose. Parameters: the seat correction ds (6: mm, rotation vector deg, eyelet frame; the true
          eyelet = placed flange x mount x se3(ds)) and the crook's position on the flange dm (flange frame mm;
          --mount-dof none | xy | xyz). Data, per translation probe, as the 2026-11-02 analysis found works: the
          steps up to the first touch only (the first step, from step 1 on, where the hook follows less than
          --touch-advance of the step; after a touch the measured pose keeps sinking 0.3-1.8 mm into the wire
          with the arm's elasticity, and those steps are dropped); every kept step must be clear (s >= 0), the
          first touch on the surface (s = 0). Rotation probes and force aborts are not used. Robust least squares
          (soft_l1) from the nominal and random starts, with priors; reports the fit's standard deviations and
          correlations, the residuals before and after, and writes OUT/fit.json with the corrected
          --success-flange and --flange-to-hook (and the hardware_v7.sh lines), plus fit.png.
          Sim probes carry their true errors: compared.

    PY=/home/rp/miniconda3/envs/sunrise_wrapper/bin/python; MPY=/home/rp/miniconda3/envs/mujoco_env/bin/python
    $PY  scripts/kuka_hook_seat_calib.py record --out-dir DIR
    $PY  scripts/kuka_hook_seat_calib.py probe  --seat DIR/seat.json
    $MPY scripts/kuka_hook_seat_calib.py fit    DIR/probes.npz
    $MPY scripts/kuka_hook_seat_calib.py probe --sim --sim-seat-error 1.5 -2 0.5 0 0 3 --sim-mount-error 2 -1 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import kuka_hook_deploy as D
from kuka_hook_probe import (ABORT_N, LAG_DEG, LAG_MM, STEP_MM, bel_pose, hook_move, kuka_pose, lag_of, run_probe,
                             se3, static_force)

OUT_ROOT = Path("/home/rp/abhay_ws/sim_local/v7_assets/seat_calib")  # local disk (the external drive is failing)
CACHE = Path("/home/rp/abhay_ws/sim_local/cache")
V7_MOUNT = [-22.13, -22.13, 112.24, 0.0, 180.0, 0.0]  # hardware_v7.sh, 2026-11-02 probe calibration
V7_SUCCESS = [546.04, -259.61, 206.34, -94.03, 1.24, -179.90]
START_TOL = (15.0, 15.0)  # mm, deg: the robot must be this close to the recorded seat to start probing
DROP_MM, REACH_MM, YAW_DEG, TILT_DEG = 3.5, 12.0, 10.0, 6.0
TOUCH_ADVANCE = 0.5
SIGMA_CONTACT, SIGMA_FREE = 0.4, 0.25  # mm
SEAT_SIGMA = np.array([5.0, 5.0, 5.0, 8.0, 8.0, 8.0])  # prior on the hand placement's error (mm, deg)
MOUNT_SIGMA = 8.0  # mm, prior on the crook's position correction
SEAT_NAMES = ["seat x mm", "seat y mm", "seat z mm", "seat rx deg", "seat ry deg", "seat rz deg"]
MOUNT_NAMES = ["mount x mm", "mount y mm", "mount z mm"]


# ------------------------------------------------------------------------------------------------------- robot side
def open_io(args, T_succ, T_fh, log):
    """(io, cleanup) for the robot (ROS2ClientV2), --fake (FakeSunrise) or --sim (kuka_hook_sim's iiwa)."""
    if getattr(args, "sim", False):
        import kuka_hook_sim as K
        # Sunrise's impedance settings the sim cell lacks (kuka_sunrise/common.py SunriseImpedanceValues: N/m, N m/rad)
        K.IMPEDANCE.setdefault("HIGH", [3000.0, 3000.0, 3000.0, 200.0, 200.0, 200.0])
        K.IMPEDANCE.setdefault("MEDIUM", [1000.0, 1000.0, 1000.0, 100.0, 100.0, 100.0])
        dm = np.r_[args.sim_mount_error, 0.0, 0.0, 0.0][:3]
        T_fh_true = T_fh.copy()
        T_fh_true[:3, 3] += dm * 1e-3
        T_e_true = T_succ @ T_fh_true @ se3(args.sim_seat_error)
        cell = D.cell_def(Namespace(cell="hook_v6", flange_to_hook=kuka_pose(T_fh_true), success_flange=None,
                                    gripper_box=None))
        cell["base_to_eyelet"] = kuka_pose(T_e_true)
        kc = K.KukaCell(impedance=args.impedance, cell=cell)
        io = D.SimIO(kc, chunk_s=0.3, settle_s=0.3)
        kc.reset(np.array([0, 0, -DROP_MM]), np.array([1.0, 0, 0, 0]), np.zeros(6))  # in the loop, off the wire
        truth = {"sim_mount_error": list(map(float, dm)), "sim_seat_error": list(map(float, args.sim_seat_error)),
                 "true_flange_to_hook": kuka_pose(T_fh_true), "true_eyelet": kuka_pose(T_e_true)}
        log(f"SIM: crook position error {dm} mm (flange frame), seat error {args.sim_seat_error} (eyelet frame)")
        return io, (lambda: None), truth
    if getattr(args, "fake", False):
        args.system_ip = args.robot_ip = "127.0.0.1"
        D.FakeSunrise(args.port, T_succ.copy())
        log("FAKE SUNRISE: a kinematic stand-in on 127.0.0.1, nothing moves and nothing touches")
    sys.path.insert(0, str(D.SUNRISE_REPO))
    from kuka_sunrise.kuka_motion import KukaRobot
    from kuka_sunrise.common import SunriseImpedanceValues
    log(f"waiting for the robot at {args.system_ip}:{args.port} (start ROS2ClientV2 on the pendant)")
    robot = KukaRobot()
    robot.configure({"system_IP": args.system_ip, "robot_IP": args.robot_ip, "port": args.port})
    io = D.SunriseIO(robot, args.speed)
    robot.set_control_mode_sunrise("CART_IMP", impedance_setting=getattr(SunriseImpedanceValues, args.impedance))
    return io, io.close, None


def logger(out_dir):
    f = open(out_dir / "session.log", "a")

    def log(msg):
        print(msg, flush=True)
        f.write(msg + "\n")
        f.flush()
    return log


def cmd_record(args):
    out = args.out_dir or OUT_ROOT / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log = logger(out)
    T_fh = D.kuka_tf(np.asarray(args.flange_to_hook[:3]) * 1e-3, args.flange_to_hook[3:])
    T_ref = D.kuka_tf(np.asarray(args.reference[:3]) * 1e-3, args.reference[3:])
    F = None
    if args.pose:
        T = D.kuka_tf(np.asarray(args.pose[:3]) * 1e-3, args.pose[3:])
        source = "typed"
    else:
        io, close, _ = open_io(args, T_ref, T_fh, log)
        try:
            Ts = [io.flange() for _ in range(args.readings)]
            T = Ts[-1].copy()
            T[:3, 3] = np.median([t[:3, 3] for t in Ts], axis=0)
            if args.wrench:
                F = static_force(io)  # dithers 0.5 mm up and back
            source = "robot"
        finally:
            close()
    pose = kuka_pose(T, args.reference)
    # the placed hook in the reference calibration's eyelet frame: how far the new seat is from the old
    d = bel_pose(T, T_ref @ T_fh, T_fh)
    rec = {"success_flange": pose, "flange_to_hook": args.flange_to_hook, "source": source,
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "reference_success_flange": args.reference,
           "placed_in_reference_eyelet": d.round(3).tolist(),
           "static_wrench": None if F is None else np.asarray(F).round(3).tolist(), "note": args.note}
    (out / "seat.json").write_text(json.dumps(rec, indent=1))
    log(f"seat (flange, KUKA mm, deg): {np.round(pose, 2).tolist()}  [{source}]")
    log(f"the placed hook in the reference calibration's eyelet frame: {np.round(d, 2).tolist()} (mm, rotation vector deg)")
    if F is not None:
        log(f"static wrench at the seat: {np.round(F, 2).tolist()}")
    log(f"wrote {out / 'seat.json'}; next: probe --seat {out / 'seat.json'}")


def fibonacci_dirs(n, seed=0):
    if n <= 0:
        return []
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i + seed
    return [np.array([np.cos(t) * np.sin(p), np.sin(t) * np.sin(p), np.cos(p)]) for p, t in zip(phi, th)]


def centre_rotations(yaw, tilt):
    r = [np.zeros(3)]
    r += [np.array([0, 0, s * yaw]) for s in (1, -1) if yaw]
    r += [np.array([s * tilt, 0, 0]) for s in (1, -1) if tilt]
    r += [np.array([0, s * tilt, 0]) for s in (1, -1) if tilt]
    return r


def cmd_probe(args):
    if args.seat:
        seat = json.loads(Path(args.seat).read_text())
        args.success_flange = seat["success_flange"]
        args.flange_to_hook = seat["flange_to_hook"]
    out = args.out_dir or (Path(args.seat).parent if args.seat and not args.sim else
                           OUT_ROOT / f"{'sim_' if args.sim else ''}{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    log = logger(out)
    T_fh = D.kuka_tf(np.asarray(args.flange_to_hook[:3]) * 1e-3, args.flange_to_hook[3:])
    T_succ = D.kuka_tf(np.asarray(args.success_flange[:3]) * 1e-3, args.success_flange[3:])
    T_bel = T_succ @ T_fh  # the eyelet as the placed seat and the mount put it
    meta = {"set": "seat", "flange_to_hook": list(args.flange_to_hook), "success_flange": list(args.success_flange),
            "impedance": args.impedance, "step_mm": STEP_MM, "step_deg": 1.5, "lag_mm": LAG_MM, "lag_deg": LAG_DEG,
            "force_n": args.force_n, "drop_mm": args.drop_mm, "reach_mm": args.reach_mm, "sim": bool(args.sim),
            "fake": bool(args.fake), "seat_file": str(args.seat) if args.seat else None}
    io, close, truth = open_io(args, T_succ, T_fh, log)
    if truth:
        meta.update(truth)
    ask = (lambda prompt: True) if (args.yes or args.sim) else (
        lambda prompt: input(f"{prompt} [y/N] ").strip().lower() == "y")
    guard = D.Guard(np.array([[-1e9, 1e9]] * 3), io.q_lo, io.q_hi)
    rows, probes = [], []
    try:
        T0 = io.flange()
        dp = np.linalg.norm((T0[:3, 3] - T_succ[:3, 3]) * 1e3)
        da = np.degrees(Rotation.from_matrix(T0[:3, :3] @ T_succ[:3, :3].T).magnitude())
        log(f"start: {dp:.1f} mm, {da:.1f} deg from the recorded seat; hook in its eyelet frame "
            f"{np.round(bel_pose(T0, T_bel, T_fh), 1).tolist()}")
        if (dp > START_TOL[0] or da > START_TOL[1]) and not args.sim:
            log(f"farther than {START_TOL} from the recorded seat: put the hook back at the seat first; stopping")
            return
        C0 = T_bel @ se3([0, 0, -args.drop_mm, 0, 0, 0]) @ D.inv_tf(T_fh)
        centres = [hook_move(C0, T_bel, T_fh, np.zeros(3), r) for r in centre_rotations(args.yaw_deg, args.tilt_deg)]
        rots = centre_rotations(args.yaw_deg, args.tilt_deg)
        dirs = [s * np.eye(3)[i] for i in range(3) for s in (1.0, -1.0)] + fibonacci_dirs(args.extra_dirs)
        n_steps = int(round(args.reach_mm / STEP_MM))
        plan = [(c, C, d) for c, C in enumerate(centres) for d in dirs]
        if args.max_probes:
            plan = plan[:args.max_probes]
        log(f"{len(plan)} probes: {len(centres)} centres (lowered {args.drop_mm} mm; turns {[r.tolist() for r in rots]} "
            f"deg about the crook) x {len(dirs)} directions, steps of {STEP_MM} mm up to {args.reach_mm} mm; "
            f"contact at lag {LAG_MM} mm or {args.force_n} N; impedance {args.impedance}")
        if not ask("the hook is seated as placed; lower it and probe?"):
            return
        io.move_to(C0, args.speed)
        last_c, skipped = None, set()
        for j, (c, C, d) in enumerate(plan):
            if c != last_c:  # a new centre: turn about the crook from the lowered one, check it is free
                last_c = c
                io.move_to(C0, args.speed)
                io.move_to(C, args.speed)
                lag = lag_of(C, io.flange(), T_bel, T_fh)
                if np.linalg.norm(lag[:3]) > 2 * LAG_MM or np.linalg.norm(lag[3:]) > 2 * LAG_DEG:
                    log(f"centre {c} {rots[c].tolist()}: the hook lags {np.round(lag, 2).tolist()} at the centre "
                        "(touching?): its probes are skipped")
                    skipped.add(c)
            if c in skipped:
                continue
            t0 = time.time()
            steps, stop = run_probe(io, C, d, np.zeros(3), n_steps, STEP_MM, T_bel, T_fh, guard, None, 0.0,
                                    args.force_n, args.speed, log)
            last = steps[-1] if steps else None
            log(f"probe {j:3d} centre {c} dir {np.round(d, 2).tolist()}: {stop:11s} after {len(steps):2d} steps"
                + (f", lag {np.round(last['lag'][:3], 2).tolist()} mm, dF {last['dF']:.1f} N" if last else "")
                + f" ({time.time() - t0:.1f} s)")
            probes.append({"probe": j, "label": f"centre {c}", "centre": c, "centre_rot": rots[c].tolist(),
                           "d": d.tolist(), "r": [0.0, 0.0, 0.0], "stop": stop, "start": C.tolist(), "n": len(steps)})
            for s in steps:
                rows.append({"probe": j, "k": s["k"], "contact": stop == "contact" and s is last, "T_cmd": s["T_cmd"],
                             "T_meas": s["T_meas"], "q": s["q"], "F": s["F"], "F_start": s["F_start"],
                             "lag": s["lag"], "dF": s["dF"]})
            if stop == "abort force":
                log(f"force abort (> {ABORT_N} N): stopping")
                break
        io.move_to(C0, args.speed)
        log("the hook is left lowered in the loop (off the wire); lift it onto the wire or take it out by hand")
    finally:
        if rows:
            np.savez(out / "probes.npz", meta=json.dumps(meta), probes=json.dumps(probes),
                     **{k: np.array([r[k] for r in rows]) for k in rows[0]})
            log(f"wrote {out / 'probes.npz'}: {len(rows)} steps in {len(probes)} probes; next: fit {out / 'probes.npz'}")
        close()


# --------------------------------------------------------------------------------------------- the contact model
class GridSeparation:
    """Signed separation of the hook from the eyelet (mm; < 0 inside), from the same CAD meshes the simulation's
    contact model loads (hook_warp_contact._load_part): the eyelet's signed distance on a 0.2 mm grid (nearest of
    dense surface samples, signed by its face normal; built once and cached), interpolated trilinearly at hook
    surface samples (the part of the hook within 40 mm of the crook), minimum per pose. torch on the GPU when there
    is one, else scipy."""

    H, CAP = 0.2, 16.0
    LO, HI = np.array([-22.0, -26.0, -42.0]), np.array([22.0, 26.0, 26.0])

    def __init__(self, n_eye=400_000, n_hook=8_000, hook_zmax=40.0):
        import trimesh
        import hook_warp_contact as W
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / f"eyelet_sdf_h{self.H}_{n_eye}.npz"
        if path.exists():
            z = np.load(path)
            sdf = z["sdf"]
        else:
            from scipy.spatial import cKDTree
            eye = W._load_part("eyelet", W.EYELET_YAW_DEG)
            P, fi = trimesh.sample.sample_surface_even(eye, n_eye, seed=0)
            N = eye.face_normals[fi]
            tree = cKDTree(P)
            axes = [np.arange(a, b + 1e-9, self.H) for a, b in zip(self.LO, self.HI)]
            shape = tuple(len(a) for a in axes)
            sdf = np.empty(shape, np.float32)
            yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), -1).reshape(-1, 2)
            t0 = time.time()
            for i, x in enumerate(axes[0]):  # one x slice at a time: a few MB, not the whole grid
                g = np.c_[np.full(len(yz), x), yz]
                d, j = tree.query(g, distance_upper_bound=self.CAP, workers=4)
                far = ~np.isfinite(d)
                j[far] = 0
                sgn = np.sign(np.einsum("ij,ij->i", g - P[j], N[j]))
                sdf[i] = np.where(far, self.CAP, np.where(sgn < 0, -d, d)).reshape(shape[1:])
            np.savez(path, sdf=sdf)
            print(f"eyelet signed-distance grid {shape} built in {time.time() - t0:.0f} s, cached at {path}")
        self.sdf = sdf
        hook = W._load_part("hook", W.HOOK_YAW_DEG)
        P, _ = trimesh.sample.sample_surface_even(hook, n_hook, seed=1)
        self.pts = P[P[:, 2] < hook_zmax]
        try:
            import torch
            self.torch = torch if torch.cuda.is_available() else None
        except ImportError:
            self.torch = None
        if self.torch is not None:
            t = self.torch
            self.dev = "cuda"
            self.vol = t.tensor(np.ascontiguousarray(sdf.transpose(2, 1, 0)), device=self.dev)[None, None]
            self.tp = t.tensor(self.pts, dtype=t.float32, device=self.dev)

    def __call__(self, H):
        """H (n, 4, 4) hook poses in the eyelet frame, translation in mm -> separation (n,) mm."""
        R, t = H[:, :3, :3], H[:, :3, 3]
        if self.torch is not None:
            tt = self.torch
            Rt = tt.tensor(R, dtype=tt.float32, device=self.dev)
            Tt = tt.tensor(t, dtype=tt.float32, device=self.dev)
            Q = tt.einsum("nij,mj->nmi", Rt, self.tp) + Tt[:, None, :]  # (n, m, 3)
            lo = tt.tensor(self.LO, dtype=tt.float32, device=self.dev)
            hi = tt.tensor(self.HI, dtype=tt.float32, device=self.dev)
            g = 2 * (Q - lo) / (hi - lo) - 1  # (x, y, z) -> grid_sample's (W, H, D)
            v = tt.nn.functional.grid_sample(self.vol, g[None, :, :, None, :], mode="bilinear", padding_mode="border",
                                             align_corners=True)  # (1, 1, n, m, 1)
            return v[0, 0, :, :, 0].min(dim=1).values.cpu().numpy().astype(float)
        from scipy.ndimage import map_coordinates
        Q = np.einsum("nij,mj->nmi", R, self.pts) + t[:, None, :]
        idx = ((Q - self.LO) / self.H).reshape(-1, 3).T
        v = map_coordinates(self.sdf, idx, order=1, mode="nearest").reshape(len(H), -1)
        return v.min(axis=1)


class WarpSeparation:
    """hook_warp_contact.WarpContact (the simulation's own GPU contact geometry)."""

    def __init__(self):
        from hook_warp_contact import WarpContact
        self.geo = WarpContact(verbose=False)

    def __call__(self, H):
        p = np.hstack([H[:, :3, 3], np.degrees(Rotation.from_matrix(H[:, :3, :3]).as_rotvec())])
        return self.geo.separation(p).astype(float)


def separation_model(backend):
    if backend in ("auto", "warp"):
        try:
            return WarpSeparation(), "warp"
        except Exception as e:  # noqa: BLE001  (no CUDA for warp: fall back to the grid)
            if backend == "warp":
                raise
            print(f"warp contact model unavailable ({type(e).__name__}: {str(e)[:80]}); using the CAD grid")
    return GridSeparation(), "grid"


# --------------------------------------------------------------------------------------------------------- fit
def select_steps(paths, touch_advance, use_rotations=False):
    """Per file: measured flange poses of the kept steps, a contact flag (first touch) and the probe id; the meta of
    the first file. Translation probes: steps before the first touch (free) and the first touch (contact); the
    first touch is the first step from step 1 on whose measured advance along the probe is < touch_advance of the
    step (step 0's is measured from the commanded start, whose measured pose is not recorded)."""
    T_all, contact_all, probe_all, info, metas = [], [], [], [], []
    for path in paths:
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        if metas and (meta["flange_to_hook"] != metas[0]["flange_to_hook"]
                      or meta["success_flange"] != metas[0]["success_flange"]):
            raise SystemExit(f"{path}: probed from another seat or mount than {paths[0]}")
        T_fh = D.kuka_tf(np.asarray(meta["flange_to_hook"][:3]) * 1e-3, meta["flange_to_hook"][3:])
        T_bel = D.kuka_tf(np.asarray(meta["success_flange"][:3]) * 1e-3, meta["success_flange"][3:]) @ T_fh
        iTb = D.inv_tf(T_bel)
        step = meta["step_mm"] if meta.get("set") != "outside" else meta.get("step_outside_mm", meta["step_mm"])
        n_kept = n_touch = n_probes = 0
        for pr in json.loads(str(z["probes"])):
            d = np.asarray(pr["d"], float)
            if pr["stop"] == "abort force" or (not d.any() and not use_rotations):
                continue
            idx = np.where(z["probe"] == pr["probe"])[0]
            if not len(idx) or not d.any():
                continue
            n_probes += 1
            H = np.stack([iTb @ T @ T_fh for T in z["T_meas"][idx]])
            adv = np.r_[np.inf, np.diff(H[:, :3, 3] * 1e3, axis=0) @ d / step]
            touch = np.where(adv < touch_advance)[0]
            k_end = int(touch[0]) if len(touch) else len(idx) - 1
            keep = idx[:k_end + 1]
            c = np.zeros(len(keep), bool)
            if len(touch):
                c[-1] = True
                n_touch += 1
            T_all.append(z["T_meas"][keep])
            contact_all.append(c)
            probe_all.append(np.full(len(keep), len(info) * 100000 + pr["probe"]))
            n_kept += len(keep)
        info.append(f"{path}: {n_probes} translation probes, {n_touch} with a first touch, {n_kept} steps kept")
        metas.append(meta)
    return np.concatenate(T_all), np.concatenate(contact_all), np.concatenate(probe_all), metas[0], info


def cmd_fit(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.optimize import least_squares

    T_m, contact, probe_id, meta, info = select_steps(args.probes, args.touch_advance, args.use_rotations)
    for line in info:
        print(line)
    T_fh0 = D.kuka_tf(np.asarray(meta["flange_to_hook"][:3]) * 1e-3, meta["flange_to_hook"][3:])
    T_s0 = D.kuka_tf(np.asarray(meta["success_flange"][:3]) * 1e-3, meta["success_flange"][3:])
    sep, backend = separation_model(args.backend)
    seat_mask = np.array([True] * 3 + {"xyz": [False] * 3, "xyzrz": [False, False, True], "6": [True] * 3}[args.seat_dof])
    mount_mask = {"none": [False] * 3, "xy": [True, True, False], "xyz": [True] * 3}[args.mount_dof]
    mask = np.r_[seat_mask, mount_mask]
    names = np.array(SEAT_NAMES + MOUNT_NAMES)[mask]
    prior = np.r_[np.asarray(args.seat_sigma), [args.mount_sigma] * 3][mask]
    c_idx = np.where(contact)[0]

    def full(x):
        th = np.zeros(9)
        th[mask] = x
        return th

    def frames(th):
        T_fh = T_fh0.copy()
        T_fh[:3, 3] += th[6:] * 1e-3
        T_e = T_s0 @ T_fh @ se3(th[:6])
        return T_fh, T_e

    def hook_poses(th):
        T_fh, T_e = frames(th)
        H = D.inv_tf(T_e)[None] @ T_m @ T_fh[None]
        H = H.copy()
        H[:, :3, 3] *= 1e3
        return H

    def residuals(x):
        s = sep(hook_poses(full(x)))
        return np.concatenate([s[c_idx] / args.sigma_contact, np.maximum(0.0, -s) / args.sigma_free, x / prior])

    def stats(x):
        s = sep(hook_poses(full(x)))
        sc = s[c_idx]
        return {"contact_abs_median_mm": float(np.median(np.abs(sc))), "contact_abs_p90_mm": float(np.percentile(np.abs(sc), 90)),
                "contact_inside_0.5": int(np.sum(sc < -0.5)), "contact_clear_1": int(np.sum(sc > 1.0)),
                "poses_inside_0.5": int(np.sum(s < -0.5)), "poses": int(len(s)), "min_mm": float(s.min())}, s

    print(f"{len(T_m)} kept steps, {len(c_idx)} first touches; contact model: {backend}; fitting {', '.join(names)}")
    rng = np.random.default_rng(args.seed)
    x0s = [np.zeros(mask.sum())] + [rng.uniform(-1, 1, mask.sum()) * prior * 0.6 for _ in range(args.starts)]
    best, t0 = None, time.time()
    for x0 in x0s:
        r = least_squares(residuals, x0, loss="soft_l1", f_scale=1.0, diff_step=1e-3, x_scale=prior / 4, max_nfev=300)
        if best is None or r.cost < best.cost:
            best = r
    x = best.x
    J = best.jac
    dof = max(len(best.fun) - len(x), 1)
    cov = np.linalg.pinv(J.T @ J) * max(1.0, 2 * best.cost / dof)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    before, s0 = stats(np.zeros_like(x))
    after, s1 = stats(x)
    th = full(x)
    T_fh, T_e = frames(th)
    mount = kuka_pose(T_fh, meta["flange_to_hook"])
    success = kuka_pose(T_e @ D.inv_tf(T_fh), meta["success_flange"])
    print(f"fitted from {len(x0s)} starts in {time.time() - t0:.0f} s; cost {best.cost:.1f}")
    for name, st in (("placed", before), ("fitted", after)):
        print(f"  {name}: first touches |s| median {st['contact_abs_median_mm']:.2f} mm, p90 {st['contact_abs_p90_mm']:.2f}, "
              f"inside >0.5 mm {st['contact_inside_0.5']}, clear >1 mm {st['contact_clear_1']}; kept poses inside "
              f">0.5 mm {st['poses_inside_0.5']} of {st['poses']} (min {st['min_mm']:.2f})")
    print("parameters (fitted +- sd)")
    for n, v, e in zip(names, x, sd):
        print(f"  {n:12s} {v:+7.2f} +- {e:.2f}")
    strong = [(names[i], names[j], corr[i, j]) for i in range(len(x)) for j in range(i + 1, len(x)) if abs(corr[i, j]) > 0.8]
    if strong:
        print("poorly separated (|correlation| > 0.8): " + "; ".join(f"{a} / {b} {c:+.2f}" for a, b, c in strong))
    move = np.linalg.norm(np.asarray(success[:3]) - np.asarray(meta["success_flange"][:3]))
    rot = float(np.linalg.norm(th[3:6]))
    if move > 8.0 or rot > 5.0 or np.abs(th[6:]).max() > 10.0:
        print(f"WARNING: a large correction (success flange moved {move:.1f} mm, seat turned {rot:.1f} deg, crook "
              f"moved {np.abs(th[6:]).max():.1f} mm): check the placement against the pictures and the sd / "
              "correlations above before using it")
    r_xy = float(np.hypot(*mount[:2]))
    print(f"crook {r_xy:.2f} mm from the flange axis at {np.degrees(np.arctan2(mount[1], mount[0])):.1f} deg (flange xy)")
    print(f"--flange-to-hook {' '.join(f'{v:.2f}' for v in mount)}")
    print(f"--success-flange {' '.join(f'{v:.2f}' for v in success)}")
    print("hardware_v7.sh: " + (f"R={mount[0]:.2f} (x = y = R assumed there; fitted x {mount[0]:.2f}, y {mount[1]:.2f})  "
                                if args.mount_dof != "none" else "") + f"HZ={mount[2]:.2f}  "
          f"SUCC=\"{' '.join(f'{v:.2f}' for v in success)}\"")
    out = {"probes": [str(p) for p in args.probes], "backend": backend, "names": names.tolist(), "x": x.tolist(),
           "sd": sd.tolist(), "corr": corr.round(3).tolist(), "seat_correction": th[:6].tolist(),
           "mount_correction_mm": th[6:].tolist(), "flange_to_hook": mount, "success_flange": success,
           "placed_success_flange": meta["success_flange"], "placed_flange_to_hook": meta["flange_to_hook"],
           "before": before, "after": after, "first_touches": int(len(c_idx)), "kept_steps": int(len(T_m)),
           "settings": {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()
                        if k not in ("func", "probes")}}
    if meta.get("sim"):
        true = np.r_[meta["sim_seat_error"], meta.get("sim_mount_error", [0, 0, 0])]
        print("sim truth:   " + " ".join(f"{t:+.2f}" for t in true[mask]))
        print("fit - truth: " + " ".join(f"{d:+.2f}" for d in (th - true)[mask]))
        out["truth"] = true.tolist()
    path = args.out or Path(args.probes[0]).parent / "fit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))

    # figure: first-touch separations before / after; the touches in the fitted eyelet frame on the CAD's cuts
    H1 = hook_poses(th)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    b = np.linspace(-3, 3, 61)
    ax[0].hist(np.clip(s0[c_idx], -3, 3), b, alpha=0.6, label="placed seat")
    ax[0].hist(np.clip(s1[c_idx], -3, 3), b, alpha=0.6, label="fitted")
    ax[0].set_xlabel("CAD separation at the first touch (mm)")
    ax[0].legend()
    ax[0].set_title("first touches should sit at 0")
    import hook_warp_contact as W
    cl = np.load(W.ASSET_DIR / "centrelines.npz")
    for k, (i, j, lab) in enumerate(((0, 2, "eyelet x"), (1, 2, "eyelet y"))):
        a = ax[k + 1]
        a.plot(cl["loop"][:, i], cl["loop"][:, j], color=(0.35, 0.55, 0.85), lw=6, alpha=0.4, label="loop wire")
        sc = a.scatter(H1[c_idx, i, 3], H1[c_idx, j, 3], c=np.clip(s1[c_idx], -1, 1), cmap="coolwarm", s=18,
                       vmin=-1, vmax=1, label="hook origin at first touch")
        a.scatter(H1[~contact, i, 3], H1[~contact, j, 3], s=2, color="0.6", alpha=0.4, label="free steps")
        a.set_aspect("equal")
        a.set_xlabel(f"{lab} (mm)")
        a.set_ylabel("eyelet z (mm)")
        a.grid(alpha=0.3)
        a.legend(fontsize=7, loc="lower right")
        a.set_title("hook origin (crook) positions, fitted frame")
    fig.colorbar(sc, ax=ax[2], label="separation after the fit (mm)")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=100)
    print(f"wrote {path} and {path.with_suffix('.png')}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def robot_args(q):
        q.add_argument("--flange-to-hook", type=float, nargs=6, default=V7_MOUNT, help="KUKA mm, deg")
        q.add_argument("--impedance", default="HIGH")
        q.add_argument("--speed", type=float, default=0.1)
        q.add_argument("--fake", action="store_true")
        q.add_argument("--system-ip", default="192.168.10.150")
        q.add_argument("--robot-ip", default="192.168.10.122")
        q.add_argument("--port", type=int, default=30015)
        q.add_argument("--out-dir", type=Path)
        q.add_argument("--yes", action="store_true")

    r = sub.add_parser("record", help="record the hand-placed seat")
    robot_args(r)
    r.add_argument("--pose", type=float, nargs=6, help="the flange pose typed from the pendant (KUKA mm, deg)")
    r.add_argument("--reference", type=float, nargs=6, default=V7_SUCCESS, help="the current calibration, to compare")
    r.add_argument("--readings", type=int, default=5)
    r.add_argument("--wrench", action="store_true", help="also read the static wrench (dithers the hook 0.5 mm)")
    r.add_argument("--note", default="")
    r.set_defaults(func=cmd_record, sim=False)

    q = sub.add_parser("probe", help="probe the eyelet from the recorded seat")
    robot_args(q)
    q.add_argument("--seat", type=Path, help="seat.json from record (else --success-flange)")
    q.add_argument("--success-flange", type=float, nargs=6, default=V7_SUCCESS)
    q.add_argument("--force-n", type=float, default=99.0, help="contact at this force change (N); 99: lag only")
    q.add_argument("--drop-mm", type=float, default=DROP_MM)
    q.add_argument("--reach-mm", type=float, default=REACH_MM)
    q.add_argument("--yaw-deg", type=float, default=YAW_DEG)
    q.add_argument("--tilt-deg", type=float, default=TILT_DEG)
    q.add_argument("--extra-dirs", type=int, default=6, help="directions besides the six axes, per centre")
    q.add_argument("--max-probes", type=int)
    q.add_argument("--sim", action="store_true", help="kuka_hook_sim's iiwa (mujoco_env) with known errors")
    q.add_argument("--sim-mount-error", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="crook position, flange mm")
    q.add_argument("--sim-seat-error", type=float, nargs=6, default=[0.0] * 6, help="mm, rotation vector deg")
    q.set_defaults(func=cmd_probe)

    f = sub.add_parser("fit", help="fit the seat (and the crook's position) to probes")
    f.add_argument("probes", type=Path, nargs="+")
    f.add_argument("--seat-dof", choices=["xyz", "xyzrz", "6"], default="xyz",
                   help="xyz (default): the seat's rotation stays the hand placement's; xyzrz: also its yaw about the "
                        "eyelet's z (the one rotation the yawed / tilted centres determine, sim self-test 2.9 vs 3.0 "
                        "deg); 6: all three (the tilts trade against x / y: 11-02 probes rx/y correlation -0.98)")
    f.add_argument("--mount-dof", choices=["none", "xy", "xyz"], default="xy")
    f.add_argument("--touch-advance", type=float, default=TOUCH_ADVANCE)
    f.add_argument("--use-rotations", action="store_true", help=argparse.SUPPRESS)
    f.add_argument("--seat-sigma", type=float, nargs=6, default=SEAT_SIGMA.tolist(), help="prior, mm and deg")
    f.add_argument("--mount-sigma", type=float, default=MOUNT_SIGMA)
    f.add_argument("--sigma-contact", type=float, default=SIGMA_CONTACT)
    f.add_argument("--sigma-free", type=float, default=SIGMA_FREE)
    f.add_argument("--starts", type=int, default=8)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--backend", choices=["auto", "warp", "grid"], default="auto")
    f.add_argument("--out", type=Path)
    f.set_defaults(func=cmd_fit)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Identify the payload on the iiwa's flange (mass and centre of mass, for the Sunrise tool's load data) from the
external wrench Sunrise estimates at rest in several orientations.

ROS2ClientV2 attaches a Sunrise tool ("BNC") whose load data Sunrise uses for gravity compensation and for its
external-force estimate. When they do not match what is on the flange, the estimate at rest reads the mismatch:
    reading = b + [dm g_F; dp x g_F]
g_F gravity in the flange frame, dm = true - modelled mass (kg), dp = true - modelled first moment (mass x centre,
flange frame), b a constant bias: kuka_hook_deploy.WrenchModel (its mu and pi). The sign is Sunrise's, the force
on the robot (kuka_hook_deploy's wrench sign +1). Given the load data currently in Sunrise (--current-mass,
--current-com) the script reports the true load data to enter; without them, the mismatch only. After entering
them, a second run should find dm ~ 0.

Poses: the flange first goes --lift-mm straight up (base z) from where it is, then only the wrist joints move from
there: A6 by each of --a6 (deg) with A7 by each of --a7 at every one (serpentine), then A5 by each of --a5;
joint-space PTP in position control (no impedance sag), Sunrise's 0.1 joint speed; a pose within --margin of a
joint limit is skipped. The arm (A1-A4) stays put, which keeps the joint-torque estimate's configuration-dependent
errors common to all poses. At each pose: settle --settle-s, a 0.5 mm dither (Sunrise records only while a motion
runs), the median reading. Then back to the lifted configuration and down to the starting pose.

Start with the robot in free space: the lift must be clear, and the tool sweeps up to ~0.25 m about A6.

    /home/rp/miniconda3/envs/sunrise_wrapper/bin/python scripts/kuka_load_calibration.py \\
        [--current-mass KG --current-com X Y Z] [--yes] [--fake-sunrise [--fake-load KG X Y Z]]
Writes load_calibration.json (poses, readings, fit, load data to enter) to --out-dir.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import kuka_hook_deploy as D

OUT = D.BULK.parent / "load_calibration"


def plan(q0, a5, a6, a7, margin_deg):
    """Joint configurations (rad) from q0: A6 x A7 serpentine, then A5; those within margin of a limit dropped."""
    lim = np.deg2rad(D.IIWA14_LIMITS_DEG - margin_deg)
    out = []
    for i, d6 in enumerate(a6):
        for d7 in (a7 if i % 2 == 0 else a7[::-1]):
            q = q0.copy()
            q[5] += np.deg2rad(d6)
            q[6] += np.deg2rad(d7)
            out.append(q)
    for d5 in a5:
        q = q0.copy()
        q[4] += np.deg2rad(d5)
        out.append(q)
    keep = [q for q in out if np.all(np.abs(q) <= lim)]
    return keep, len(out) - len(keep)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system-ip", default="192.168.10.150")
    p.add_argument("--robot-ip", default="192.168.10.122")
    p.add_argument("--port", type=int, default=30015)
    p.add_argument("--lift-mm", type=float, default=150.0)
    p.add_argument("--a5", type=float, nargs="*", default=[-30.0, 30.0])
    p.add_argument("--a6", type=float, nargs="*", default=[-30.0, 0.0, 30.0])
    p.add_argument("--a7", type=float, nargs="*", default=[-120.0, -60.0, 0.0, 60.0, 120.0])
    p.add_argument("--margin", type=float, default=10.0, help="deg from a joint limit")
    p.add_argument("--settle-s", type=float, default=1.0)
    p.add_argument("--current-mass", type=float, help="the Sunrise tool's mass now (kg)")
    p.add_argument("--current-com", type=float, nargs=3, help="its centre of mass now (mm, tool root = flange)")
    p.add_argument("--yes", action="store_true", help="no confirmations")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--fake-sunrise", action="store_true", help="rehearse offline (kuka_hook_deploy.FakeSunrise)")
    p.add_argument("--fake-load", type=float, nargs=4, default=[0.0] * 4, metavar=("KG", "X", "Y", "Z"),
                   help="with --fake-sunrise: the simulated mismatch, kg and centre mm")
    args = p.parse_args()
    sys.path.insert(0, str(D.SUNRISE_REPO))
    from kuka_sunrise.kuka_motion import KukaRobot

    out_dir = args.out_dir or OUT / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "session.log", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    def ask(prompt):
        return args.yes or input(f"{prompt} [y/N] ").strip().lower() == "y"

    if args.fake_sunrise:
        args.system_ip = args.robot_ip = "127.0.0.1"
        D.FakeSunrise(args.port, q0=np.deg2rad([35.9, 72.1, -66.4, -90.6, -19.4, 51.7, -61.5]),
                      load_error=args.fake_load, bias=[0.4, -0.3, 0.2, 0.02, -0.01, 0.01])
        log(f"FAKE SUNRISE: simulated mismatch {args.fake_load[0]} kg at {args.fake_load[1:]} mm; nothing moves")
    log(f"waiting for the robot at {args.system_ip}:{args.port} (start ROS2ClientV2 on the pendant)")
    robot = KukaRobot()
    robot.configure({"system_IP": args.system_ip, "robot_IP": args.robot_ip, "port": args.port})
    io = D.SunriseIO(robot, 0.1)
    rows = []
    try:
        robot.set_control_mode_sunrise("POS")
        T_home, q_home = io.flange(), io.joints()
        log(f"start: flange {np.round(T_home[:3, 3] * 1e3, 1)} mm, joints {np.round(np.degrees(q_home), 1)} deg")
        T_lift = T_home.copy()
        T_lift[2, 3] += args.lift_mm * 1e-3
        if not ask(f"lift the flange {args.lift_mm:.0f} mm (LIN, position control)?"):
            return
        io.move_to(T_lift, 0.1)
        q0 = io.joints()
        poses, dropped = plan(q0, args.a5, args.a6, args.a7, args.margin)
        log(f"lifted: joints {np.round(np.degrees(q0), 1)} deg; {len(poses)} wrist poses ({dropped} dropped near "
            f"joint limits): A6 {args.a6}, A7 {args.a7}, A5 {args.a5} deg")
        if not ask("run the wrist poses?"):
            return
        for k, q in enumerate(poses):
            robot.move_joint(np.degrees(q)[None], degrees=True)
            robot.reset_trajectory_continuity()
            io.T_cmd = None  # dither about where the joint move ended
            time.sleep(args.settle_s)
            smp = io.sample_static()
            if not len(smp["t"]):
                log(f"  pose {k}: no samples, skipped")
                continue
            T, raw = io.flange(), np.median(smp["raw"], axis=0)
            g = T[:3, :3].T @ D.GRAVITY
            rows.append({"q_deg": np.degrees(io.joints()).tolist(), "T_bf": T.tolist(), "raw": raw.tolist(),
                         "raw_std": np.std(smp["raw"], axis=0).tolist(), "n": int(len(smp["t"]))})
            log(f"  pose {k:2d}: gravity in flange {np.round(g / 9.81, 2)}, reading F {np.round(raw[:3], 2)} N, "
                f"tau {np.round(raw[3:], 3)} N m ({len(smp['t'])} samples)")
        robot.move_joint(np.degrees(q0)[None], degrees=True)
        robot.reset_trajectory_continuity()
        io.move_to(T_home, 0.1)
    finally:
        if rows:
            report(rows, args, out_dir, log)
        io.close()
        logf.close()


def report(rows, args, out_dir, log):
    R = np.array([r["T_bf"] for r in rows])[:, :3, :3]
    raw = np.array([r["raw"] for r in rows])
    wm = D.WrenchModel()
    A = wm.design(R).reshape(-1, 10)
    cond = float(np.linalg.cond(A))
    rms = wm.fit(R, raw)
    res = raw - wm.predict(R)
    dm, dp = float(wm.theta[3]), wm.theta[7:10]
    fit = {"poses": len(rows), "dm_kg": dm, "dp_kg_mm": (dp * 1e3).tolist(),
           "bias": wm.info["bias"], "residual_rms_N_Nm": rms, "design_condition": cond,
           "per_pose_residual_N": np.linalg.norm(res[:, :3], axis=1).round(3).tolist()}
    log(f"\nfit over {len(rows)} poses (condition {cond:.0f}): Sunrise's load data are off by {dm:+.3f} kg "
        f"({'lighter' if dm < 0 else 'heavier'} on the flange than modelled), first moment {np.round(dp * 1e3, 1)} "
        f"kg mm; bias {np.round(wm.info['bias'], 2)}; residual {rms[0]:.2f} N, {rms[1]:.3f} N m rms")
    if args.current_mass is not None:
        m0, c0 = args.current_mass, np.asarray(args.current_com if args.current_com else [0, 0, 0], dtype=float) * 1e-3
        m = m0 + dm
        fit.update(current_mass_kg=m0, current_com_mm=(c0 * 1e3).tolist(), mass_kg=m)
        if m <= 0:
            log(f"true mass {m:.3f} kg <= 0: the readings and the stated load data disagree; check --current-mass")
        else:
            c = (m0 * c0 + dp) / m
            fit["com_mm"] = (c * 1e3).tolist()
            log(f"enter for the tool ROS2ClientV2 attaches (BNC): mass {m:.3f} kg, centre of mass "
                f"{np.round(c * 1e3, 1)} mm (tool root frame = flange)")
    else:
        log("pass --current-mass / --current-com (the tool's load data now) for the values to enter; the fit gives "
            "only the difference")
    if abs(dm) < 0.05:
        log("|dm| < 0.05 kg: the load data match the flange's payload")
    (out_dir / "load_calibration.json").write_text(json.dumps({"fit": fit, "readings": rows}, indent=1))
    log(f"wrote {out_dir / 'load_calibration.json'}")


if __name__ == "__main__":
    main()

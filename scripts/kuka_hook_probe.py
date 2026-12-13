#!/usr/bin/env python3
"""Contact probes for the sim/real calibration of the hook mount (flange -> hook) and the taught success pose
(kuka_hook_calib_fit.py fits both to them): the hook is pushed into the eyelet from known poses along known
directions, in small steps, until the robot registers contact; every step's commanded and measured pose is kept.

Frames as kuka_hook_deploy: bel is the eyelet as the taught success pose and the mount put it (--success-flange,
--flange-to-hook); probe directions are along bel's axes, rotations about the hook's origin (the crook).

A probe: from its start (one absolute move there, then a static reading), steps of STEP_MM (outside set:
STEP_OUTSIDE_MM; rotations STEP_DEG), each commanded from the last command, not the measured pose (the command has to
push), under Cartesian impedance. After each step: the hook's lag (commanded minus measured, bel axes) and Sunrise's
force reading, both less the first step's (run_probe). Contact: lag beyond LAG_MM / LAG_DEG or a force change beyond FORCE_N; the probe stops
there and the robot retraces its commands back to the start. No contact within reach: a free probe (also data).
A force change beyond ABORT_N, a joint near its limit or (outside set) the arm within --table-margin of the table
ends the probe early.

Sets:
  threaded  the hook through the loop. Put the robot at the seated (success) pose by hand first (the start must be
            within START_TOL of the taught pose). Centres: the taught pose lowered CENTRE_DROP_MM off the bar, and that
            turned by +-YAW_DEG about bel z; from each, 26 translations (cube faces, edges, corners) up to REACH_MM
            and 6 rotations about the crook up to REACH_DEG.
  outside   the hook above the loop, from the eval set's starts (exact belief): translations at the bar's top
            centre, in a 20 deg cone round that, and straight down, up to the bar's distance + 8 mm.

    /home/rp/miniconda3/envs/sunrise_wrapper/bin/python scripts/kuka_hook_probe.py --set threaded \\
        --flange-to-hook X Y Z A B C --success-flange X Y Z A B C [--table-mm 33] [--yes]
    conda run -n mujoco_env python scripts/kuka_hook_probe.py --set threaded ... --sim \\
        --sim-mount-error dx dy dz rx ry rz --sim-seat-error dx dy dz rx ry rz     # rehearsal with known errors
Writes probes.npz (every step) and session.log to --out-dir.
"""

import argparse
import itertools
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import kuka_hook_deploy as D

OUT = D.BULK.parent / "probe"
STEP_MM, STEP_DEG, STEP_OUTSIDE_MM = 0.75, 1.5, 1.5
REACH_MM, REACH_DEG = 12.0, 24.0
LAG_MM, LAG_DEG, FORCE_N, ABORT_N = 1.2, 1.2, 3.0, 12.0
CENTRE_DROP_MM, YAW_DEG = 3.5, 10.0
START_TOL = (15.0, 15.0)  # mm, deg from the taught success pose (threaded set)


def se3(v):
    """4x4 (m) of (x, y, z mm, rotation vector deg)."""
    return D.make_tf(Rotation.from_rotvec(np.deg2rad(v[3:])).as_matrix(), np.asarray(v[:3], dtype=float) * 1e-3)


def kuka_pose(T, near=None):
    """KUKA x, y, z mm, A, B, C deg of a 4x4; of the two A, B, C for the rotation, the one nearer `near`'s."""
    a, b, c = Rotation.from_matrix(T[:3, :3]).as_euler("ZYX", degrees=True)
    abc = np.array([a, b, c])
    if near is not None:
        alt = np.array([a + 180, 180 - b, c + 180])
        alt = (alt + 180) % 360 - 180
        gap = lambda v: np.abs((v - np.asarray(near[3:]) + 180) % 360 - 180).sum()  # noqa: E731
        abc = alt if gap(alt) < gap(abc) else abc
        abc = np.asarray(near[3:]) + (abc - np.asarray(near[3:]) + 180) % 360 - 180
    return [*(T[:3, 3] * 1e3), *abc]


def hook_move(T_bf, T_base_bel, T_fh, d_mm, r_deg):
    """The flange pose that moves the hook by d_mm along bel's axes and turns it by r_deg (rotation vector, bel
    axes) about its origin."""
    T_bh = T_bf @ T_fh
    R = T_base_bel[:3, :3]
    T = D.make_tf(Rotation.from_rotvec(R @ np.deg2rad(r_deg)).as_matrix() @ T_bh[:3, :3],
                  T_bh[:3, 3] + R @ np.asarray(d_mm, dtype=float) * 1e-3)
    return T @ D.inv_tf(T_fh)


def bel_pose(T_bf, T_base_bel, T_fh):
    """The hook in bel: (x, y, z mm, rotation vector deg)."""
    H = D.inv_tf(T_base_bel) @ T_bf @ T_fh
    return np.concatenate([H[:3, 3] * 1e3, np.degrees(Rotation.from_matrix(H[:3, :3]).as_rotvec())])


def lag_of(T_cmd, T_meas, T_base_bel, T_fh):
    """Commanded minus measured hook pose, bel axes (mm, deg)."""
    Hc, Hm = (D.inv_tf(T_base_bel) @ T @ T_fh for T in (T_cmd, T_meas))
    return np.concatenate([(Hc[:3, 3] - Hm[:3, 3]) * 1e3,
                           np.degrees(Rotation.from_matrix(Hc[:3, :3] @ Hm[:3, :3].T).as_rotvec())])


def cube_directions():
    """26 translations (unit, bel axes) and 6 rotations about bel's axes: (d, r) unit pairs."""
    t = [np.array(v, dtype=float) / np.linalg.norm(v) for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]
    r = [s * np.eye(3)[i] for i in range(3) for s in (1.0, -1.0)]
    return [(v, np.zeros(3)) for v in t] + [(np.zeros(3), v) for v in r]


def static_force(io):
    smp = io.sample_static()
    return np.median(smp["raw"], axis=0) if len(smp["t"]) else np.full(6, np.nan)


def run_probe(io, T_start, d, r, n_steps, step, T_base_bel, T_fh, guard, clear, margin, force_n, speed, log):
    """One probe from the flange pose T_start along translation d (unit, bel) or rotation r (unit axis, bel), steps
    of step (mm or deg). Lag and force are measured from the first step's (the start's reading, taken after a move
    from elsewhere, carries Sunrise's direction-dependent offset). Returns (steps: list of dicts, stop reason)."""
    io.move_to(T_start, speed)
    F_start = static_force(io)
    steps, T_cmd, stop, lag0, F0 = [], T_start, "reach", None, None
    for k in range(n_steps):
        T_next = hook_move(T_cmd, T_base_bel, T_fh, d * step, r * step)
        if clear is not None and clear(io.joints(), T_next) < margin:
            stop = "table"
            break
        smp = io.move_path([T_next], speed)
        T_cmd = T_next
        T_m, q = io.flange(), io.joints()
        F = D.tail_median(smp, smp["raw"]) if len(smp["t"]) else np.full(6, np.nan)
        F = F if F is not None else np.full(6, np.nan)
        lag = lag_of(T_cmd, T_m, T_base_bel, T_fh)
        if lag0 is None:
            lag0, F0 = lag, F
        dl, dF = lag - lag0, float(np.linalg.norm((F - F0)[:3]))
        steps.append({"k": k, "T_cmd": T_cmd, "T_meas": T_m, "q": q, "F": F, "F_start": F_start, "lag": dl, "dF": dF})
        if guard.joints(q):
            stop = "joint"
            break
        if dF > ABORT_N:
            stop = "abort force"
            break
        if np.linalg.norm(dl[:3]) > LAG_MM or np.linalg.norm(dl[3:]) > LAG_DEG or dF > force_n:
            stop = "contact"
            break
    back = [s["T_cmd"] for s in steps[::-1][1:]] + [T_start]
    io.move_path(back, speed)  # retrace the (free) commands
    return steps, stop


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", choices=["threaded", "outside"], required=True)
    p.add_argument("--flange-to-hook", type=float, nargs=6, required=True, help="KUKA mm, deg")
    p.add_argument("--success-flange", type=float, nargs=6, required=True, help="KUKA mm, deg (the taught pose)")
    p.add_argument("--eval-set", type=Path, default=D.BULK.parent / "bench_nominal" / "eval_set_T20z_500.npz")
    p.add_argument("--cases", type=D.parse_cases, default=D.parse_cases("0-5"), help="outside set: starts")
    p.add_argument("--impedance", default="HOOK_LOW")
    p.add_argument("--speed", type=float, default=0.1)
    p.add_argument("--table-mm", type=float, default=33.0)
    p.add_argument("--table-margin", type=float, default=30.0)
    p.add_argument("--arm-points", type=Path, default=D.ARM_POINTS)
    p.add_argument("--max-probes", type=int, help="stop after this many (a short trial)")
    p.add_argument("--force-n", type=float, default=FORCE_N, help="contact at this force change (N); large: lag only")
    p.add_argument("--fake", action="store_true", help="rehearse the protocol offline (kuka_hook_deploy.FakeSunrise)")
    p.add_argument("--system-ip", default="192.168.10.150")
    p.add_argument("--robot-ip", default="192.168.10.122")
    p.add_argument("--port", type=int, default=30015)
    p.add_argument("--yes", action="store_true")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--live-view", default="127.0.0.1:6009",
                   help="stream the arm to kuka_hook_newton_view.py at HOST:PORT (off: don't)")
    p.add_argument("--sim", action="store_true", help="kuka_hook_sim's iiwa (mujoco_env) instead of the robot")
    p.add_argument("--sim-mount-error", type=float, nargs=6, default=[0.0] * 6,
                   help="sim: the true mount is the given one times this (mm, rotation vector deg, hook frame)")
    p.add_argument("--sim-seat-error", type=float, nargs=6, default=[0.0] * 6,
                   help="sim: the true eyelet is the taught hook pose times this (mm, deg, eyelet frame)")
    args = p.parse_args()

    T_fh = D.kuka_tf(np.asarray(args.flange_to_hook[:3]) * 1e-3, args.flange_to_hook[3:])
    T_succ = D.kuka_tf(np.asarray(args.success_flange[:3]) * 1e-3, args.success_flange[3:])
    T_bel = T_succ @ T_fh  # the eyelet as the taught pose and the mount put it
    out_dir = args.out_dir or OUT / f"{args.set}_{'sim_' if args.sim else ''}{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "session.log", "a")
    import kuka_hook_live
    live = None if args.sim else kuka_hook_live.from_address(args.live_view)

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
        if live is not None and msg.strip():
            live.say(msg.strip().splitlines()[-1])

    def ask(prompt):
        return args.yes or input(f"{prompt} [y/N] ").strip().lower() == "y"

    meta = {"set": args.set, "flange_to_hook": args.flange_to_hook, "success_flange": args.success_flange,
            "impedance": args.impedance, "step_mm": STEP_MM, "step_deg": STEP_DEG, "step_outside_mm": STEP_OUTSIDE_MM,
            "lag_mm": LAG_MM, "lag_deg": LAG_DEG, "force_n": args.force_n, "sim": args.sim, "fake": args.fake}
    if args.sim:
        import kuka_hook_sim as K
        T_fh_true = T_fh @ se3(args.sim_mount_error)
        T_e_true = T_succ @ T_fh_true @ se3(args.sim_seat_error)
        cell = D.cell_def(Namespace(cell="hook_v6", flange_to_hook=kuka_pose(T_fh_true), success_flange=None,
                                    gripper_box=None))
        cell["base_to_eyelet"] = kuka_pose(T_e_true)
        kc = K.KukaCell(impedance=args.impedance, cell=cell)
        io = D.SimIO(kc, chunk_s=0.3, settle_s=0.3)
        meta.update(true_flange_to_hook=kuka_pose(T_fh_true), true_eyelet=kuka_pose(T_e_true),
                    sim_mount_error=args.sim_mount_error, sim_seat_error=args.sim_seat_error)
        log(f"SIM: true mount {np.round(kuka_pose(T_fh_true), 2)}, true eyelet {np.round(kuka_pose(T_e_true), 2)}")
        kc.reset(np.array([0, 0, -CENTRE_DROP_MM]), np.array([1.0, 0, 0, 0]), np.zeros(6))  # in the loop, off the bar
    else:
        if args.fake:
            args.system_ip = args.robot_ip = "127.0.0.1"
            T0 = T_succ.copy()
            if args.set == "outside":
                T0[2, 3] += 0.15
            D.FakeSunrise(args.port, T0)
            log("FAKE SUNRISE: a kinematic stand-in on 127.0.0.1, nothing moves and nothing touches")
        sys.path.insert(0, str(D.SUNRISE_REPO))
        from kuka_sunrise.kuka_motion import KukaRobot
        from kuka_sunrise.common import SunriseImpedanceValues
        log(f"waiting for the robot at {args.system_ip}:{args.port} (start ROS2ClientV2 on the pendant)")
        robot = KukaRobot()
        robot.configure({"system_IP": args.system_ip, "robot_IP": args.robot_ip, "port": args.port})
        io = D.SunriseIO(robot, args.speed, live)
        if live is not None:
            live.belief(T_bel)
            io.joints()  # the seed for solving flange poses
        robot.set_control_mode_sunrise("CART_IMP", impedance_setting=getattr(SunriseImpedanceValues, args.impedance))
    guard = D.Guard(np.array([[-1e9, 1e9]] * 3), io.q_lo, io.q_hi)
    clear = D.Clearance(args.arm_points if not args.sim else D.arm_points(kc.m), T_fh, args.table_mm)
    rows, probes = [], []
    try:
        T0, q0 = io.flange(), io.joints()
        log(f"start: hook in bel {np.round(bel_pose(T0, T_bel, T_fh), 1)} (mm, deg); arm {clear(q0):.0f} mm above "
            f"the table")
        plan = []  # (start flange pose, d, r, steps, label)
        if args.set == "threaded":
            dp = np.linalg.norm((T0[:3, 3] - T_succ[:3, 3]) * 1e3)
            da = np.degrees(Rotation.from_matrix(T0[:3, :3] @ T_succ[:3, :3].T).magnitude())
            if dp > START_TOL[0] or da > START_TOL[1]:
                log(f"the robot is {dp:.1f} mm, {da:.1f} deg from the taught success pose (limit {START_TOL}): "
                    "put the hook in the loop at the seated pose first; stopping")
                return
            if not ask(f"the hook is threaded and seated ({dp:.1f} mm, {da:.1f} deg from the taught pose)? probe "
                       "from inside the loop"):
                return
            C0 = T_bel @ se3([0, 0, -CENTRE_DROP_MM, 0, 0, 0]) @ D.inv_tf(T_fh)
            centres = [C0] + [hook_move(C0, T_bel, T_fh, np.zeros(3), (0, 0, s * YAW_DEG)) for s in (1, -1)]
            for c, C in enumerate(centres):
                for d, r in cube_directions():
                    n = int(round((REACH_MM / STEP_MM) if d.any() else (REACH_DEG / STEP_DEG)))
                    plan.append((C, d, r, n, STEP_MM if d.any() else STEP_DEG, f"centre {c}"))
        else:
            h = bel_pose(T0, T_bel, T_fh)
            if h[2] < 30.0 and np.hypot(h[0], h[1]) < 40.0:  # its first move is LIFT_MM straight up
                log("the hook is near the loop (bel z < 30 mm): take it out and clear above the eyelet first; stopping")
                return
            z = np.load(args.eval_set)
            for i in args.cases:
                H0 = D.make_tf(Rotation.from_quat(z["quat"][i], scalar_first=True).as_matrix(), z["pos"][i] * 1e-3)
                S = T_bel @ H0 @ D.inv_tf(T_fh)
                to_bar = np.array([0.0, 0.0, 2.5]) - H0[:3, 3] * 1e3
                dist = np.linalg.norm(to_bar)
                a = to_bar / dist
                e1 = np.cross(a, [0, 1.0, 0]) if abs(a[1]) < 0.9 else np.cross(a, [1.0, 0, 0])
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(a, e1)
                cone = [a] + [np.cos(np.radians(20)) * a + np.sin(np.radians(20)) * (np.cos(t) * e1 + np.sin(t) * e2)
                              for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)] + [np.array([0, 0, -1.0])]
                for d in cone:
                    plan.append((S, d / np.linalg.norm(d), np.zeros(3), int((dist + 8) / STEP_OUTSIDE_MM),
                                 STEP_OUTSIDE_MM, f"case {i}"))
        if args.max_probes:
            plan = plan[:args.max_probes]
        log(f"{len(plan)} probes ({args.set}), {sum(n for *_, n, _, _ in plan)} steps at most; contact at lag "
            f"{LAG_MM} mm / {LAG_DEG} deg or {args.force_n} N")
        if not ask("run them?"):
            return
        start, T_lift = None, None
        for j, (S, d, r, n, step, label) in enumerate(plan):
            if args.set == "outside" and S is not start:  # a new start: up from the last, over the new one, down
                if T_lift is not None:
                    io.move_to(T_lift, args.speed)
                T_lift = S.copy()
                T_lift[2, 3] += D.LIFT_MM * 1e-3
                io.move_to(T_lift, args.speed)
                start = S
            t0 = time.time()
            steps, stop = run_probe(io, S, d, r, n, step, T_bel, T_fh, guard,
                                    clear if args.set == "outside" else None, args.table_margin, args.force_n,
                                    args.speed, log)
            last = steps[-1] if steps else None
            log(f"probe {j:3d} {label:9s} {'move' if d.any() else 'turn'} {np.round(d if d.any() else r, 2)}: "
                f"{stop:11s} after {len(steps):2d} steps"
                + (f", lag {np.round(last['lag'], 1)}, dF {last['dF']:.1f} N" if last else "")
                + f" ({time.time() - t0:.1f} s)")
            probes.append({"probe": j, "label": label, "d": d.tolist(), "r": r.tolist(), "stop": stop,
                           "start": S.tolist(), "n": len(steps)})
            for s in steps:
                rows.append({"probe": j, "k": s["k"], "contact": stop == "contact" and s is last, "T_cmd": s["T_cmd"],
                             "T_meas": s["T_meas"], "q": s["q"], "F": s["F"], "F_start": s["F_start"], "lag": s["lag"],
                             "dF": s["dF"]})
            if stop == "abort force":
                log("force abort: stopping the set")
                break
        if T_lift is not None:
            io.move_to(T_lift, args.speed)
    finally:
        if rows:
            np.savez(out_dir / "probes.npz", meta=json.dumps(meta), probes=json.dumps(probes),
                     **{k: np.array([r[k] for r in rows]) for k in rows[0]})
            n_c = sum(r["contact"] for r in rows)
            log(f"wrote {out_dir / 'probes.npz'}: {len(rows)} steps, {n_c} contacts in {len(probes)} probes")
        if not args.sim:
            io.close()
        logf.close()


if __name__ == "__main__":
    main()

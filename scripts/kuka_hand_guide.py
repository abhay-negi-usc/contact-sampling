#!/usr/bin/env python3
"""Hand-guide the iiwa through ROS2ClientV2: hold it where it is under soft Cartesian impedance and let the set point
follow the hand, so it can be pushed into place instead of jogged.

Sunrise holds the last motion's set point compliantly between commands. This loop reads the flange pose (--rate Hz)
and, once the hand has pushed the arm more than --deadband from the set point, drags the set point (a short LIN) to
within the deadband of the arm. Let go and the arm stays, springing back by at most the deadband. Pushing takes
stiffness x deadband (defaults: 400 N/m x 5 mm = 2 N; 25 N m/rad x 3 deg = 1.3 N m).

Sunrise's model leaves a force on this arm at rest (~4 N sideways, 0.4-1.4 N m), so a soft set point sits offset from
the arm (~10 mm at 400 N/m). The offset is measured stiffly first (HIGH) and scaled, so going soft does not lurch,
then measured soft and taken off every reading: without that the set point would chase the arm and it would walk off
by itself. The offset changes over large moves; if the arm starts creeping on its own, take your hands off and press
z (re-measure). The offset's change must stay below the deadband, hence the defaults.

Guards: the set point is not dragged with a joint within 2 deg of its limit, the arm (and the hook, with
--flange-to-hook) within --table-margin of the table, or beyond --max-travel from the start; there it acts as a wall
and the arm springs back when let go.

Keys, then Enter: Enter alone records the pose (printed, appended to --out), z re-measures the offset (hands off),
q quits (or Ctrl+C). Quitting closes the connection; the app ends and the arm brakes where it is.

    python scripts/kuka_hand_guide.py [--flange-to-hook ... --success-flange ...]   (sunrise_wrapper env)
    hook_rl/deploy/hardware_v7.sh guide                                                (this cell's mount and seat)
"""

import argparse
import json
import select
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import kuka_hook_deploy as D
from kuka_hook_probe import bel_pose, kuka_pose

STIFF = (3000.0, 200.0)  # SunriseImpedanceValues.HIGH: N/m, N m/rad
SETTLE_S = 1.5
MAX_REST_OFFSET = (40.0, 12.0)  # mm, deg: a soft offset beyond this means the load data or the robot is off


def offset(T_set, T_arm):
    """Where the arm rests relative to its set point: (translation m, rotation vector rad), base axes."""
    return T_arm[:3, 3] - T_set[:3, 3], Rotation.from_matrix(T_arm[:3, :3] @ T_set[:3, :3].T).as_rotvec()


def set_point_for(T_arm, off):
    """The set point the arm rests at T_arm from."""
    dp, dr = off
    return D.make_tf(Rotation.from_rotvec(dr).as_matrix().T @ T_arm[:3, :3], T_arm[:3, 3] - dp)


def drag(T_set, T_want, db_mm, db_deg, rotate):
    """T_set moved toward T_want until within the deadband of it; None if it already is."""
    e = (T_want[:3, 3] - T_set[:3, 3]) * 1e3
    r = np.degrees(Rotation.from_matrix(T_want[:3, :3] @ T_set[:3, :3].T).as_rotvec())
    ne, nr = np.linalg.norm(e), np.linalg.norm(r)
    move_p, move_r = ne > db_mm, rotate and nr > db_deg
    if not (move_p or move_r):
        return None
    p = T_set[:3, 3] + (e * (1 - db_mm / ne) * 1e-3 if move_p else 0.0)
    R = T_set[:3, :3]
    if move_r:
        R = Rotation.from_rotvec(np.deg2rad(r * (1 - db_deg / nr))).as_matrix() @ R
    return D.make_tf(R, p)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stiffness", type=float, nargs=2, default=[400.0, 25.0], help="N/m, N m/rad")
    p.add_argument("--deadband", type=float, nargs=2, default=[5.0, 3.0], help="mm, deg")
    p.add_argument("--hold-rotation", action="store_true", help="keep the start orientation (stiff): position only")
    p.add_argument("--speed", type=float, default=0.2, help="joint relative velocity of the set-point moves")
    p.add_argument("--rate", type=float, default=20.0, help="Hz")
    p.add_argument("--max-travel", type=float, default=300.0, help="mm from the start")
    p.add_argument("--table-mm", type=float, default=33.0)
    p.add_argument("--table-margin", type=float, default=30.0)
    p.add_argument("--arm-points", type=Path, default=D.ARM_POINTS)
    p.add_argument("--flange-to-hook", type=float, nargs=6, help="KUKA mm, deg: the hook counts for the table")
    p.add_argument("--success-flange", type=float, nargs=6,
                   help="KUKA mm, deg (the taught pose; with --flange-to-hook): also show the hook in the eyelet frame")
    p.add_argument("--out", type=Path, default=D.BULK.parent / "guide" / "poses.jsonl", help="recorded poses")
    p.add_argument("--fake", action="store_true", help="rehearse the protocol offline (kuka_hook_deploy.FakeSunrise)")
    p.add_argument("--system-ip", default="192.168.10.150")
    p.add_argument("--robot-ip", default="192.168.10.122")
    p.add_argument("--port", type=int, default=30015)
    p.add_argument("--yes", action="store_true")
    p.add_argument("--live-view", default="127.0.0.1:6009",
                   help="stream the arm to kuka_hook_newton_view.py at HOST:PORT (off: don't)")
    args = p.parse_args()

    T_fh = T_bel = None
    if args.flange_to_hook:
        T_fh = D.kuka_tf(np.asarray(args.flange_to_hook[:3]) * 1e-3, args.flange_to_hook[3:])
        if args.success_flange:
            T_bel = D.kuka_tf(np.asarray(args.success_flange[:3]) * 1e-3, args.success_flange[3:]) @ T_fh
    clear = D.Clearance(args.arm_points, np.eye(4) if T_fh is None else T_fh, args.table_mm)
    if T_fh is None:
        clear.hook_f = np.zeros((1, 3))  # no hook given: the flange only (link 7 covers it)
    near = args.success_flange

    if args.fake:
        args.system_ip = args.robot_ip = "127.0.0.1"
        T_f0 = D.kuka_tf(np.asarray(near[:3]) * 1e-3, near[3:]) if near else D.iiwa14_fk(
            np.deg2rad([0.0, 30.0, 0.0, -60.0, 0.0, 60.0, 0.0]))
        D.FakeSunrise(args.port, T_f0, offset_mm=(1.0, -2.0, 0.5))  # every motion ends this far off, like the robot
        print("FAKE SUNRISE: a kinematic stand-in on 127.0.0.1, nothing moves and no hand pushes")
    sys.path.insert(0, str(D.SUNRISE_REPO))
    from kuka_sunrise.kuka_motion import KukaRobot
    print(f"waiting for the robot at {args.system_ip}:{args.port} (start ROS2ClientV2 on the pendant)", flush=True)
    robot = KukaRobot()
    robot.configure({"system_IP": args.system_ip, "robot_IP": args.robot_ip, "port": args.port})
    import kuka_hook_live
    live = kuka_hook_live.from_address(args.live_view)
    io = D.SunriseIO(robot, args.speed, live)
    if live is not None:
        live.say("hand guiding")
    guard = D.Guard(np.array([[-1e9, 1e9]] * 3), io.q_lo, io.q_hi)
    kt, kr = args.stiffness[0], STIFF[1] if args.hold_rotation else args.stiffness[1]
    db_mm, db_deg = args.deadband

    def fmt(T):
        s = "flange " + " ".join(f"{v:.2f}" for v in kuka_pose(T, near))
        if T_bel is not None:
            s += " | hook in eyelet " + " ".join(f"{v:+.1f}" for v in bel_pose(T, T_bel, T_fh))
        return s

    def settle_offset(T_set):
        time.sleep(SETTLE_S)
        off = offset(T_set, io.flange())
        return off, np.linalg.norm(off[0]) * 1e3, np.degrees(np.linalg.norm(off[1]))

    try:
        T0, q0 = io.flange(), io.joints()
        print(f"start: {fmt(T0)}; arm {clear(q0):.0f} mm above the table")
        if not (args.yes or input(f"go compliant here ({kt:.0f} N/m, {kr:.0f} N m/rad)? the arm settles up to a few "
                                  "mm: keep the hook out of contact [y/N] ").strip().lower() == "y"):
            return
        # stiff first: the model's rest offset, scaled to the soft stiffness, places the soft set point
        robot.set_control_mode_sunrise("CART_IMP", impedance_setting=np.array([[STIFF[0]] * 3 + [STIFF[1]] * 3]))
        io.move_to(T0, args.speed)
        off, mm, deg = settle_offset(T0)
        pred = (off[0] * STIFF[0] / kt, off[1] * STIFF[1] / kr)
        mm_p, deg_p = np.linalg.norm(pred[0]) * 1e3, np.degrees(np.linalg.norm(pred[1]))
        print(f"stiff: the arm rests {mm:.1f} mm, {deg:.2f} deg off its set point; soft: {mm_p:.1f} mm, {deg_p:.1f} deg "
              "expected")
        if mm_p > MAX_REST_OFFSET[0] or deg_p > MAX_REST_OFFSET[1]:
            print(f"more than {MAX_REST_OFFSET} mm, deg: check the load data (or raise --stiffness); stopping")
            return
        T_set = set_point_for(io.flange(), pred)
        robot.set_control_mode_sunrise("CART_IMP", impedance_setting=np.array([[kt] * 3 + [kr] * 3]))
        io.move_to(T_set, args.speed)
        off, mm, deg = settle_offset(T_set)
        T_start = T_set
        print(f"soft: the arm rests {mm:.1f} mm, {deg:.1f} deg off its set point; taken off every reading")
        print(f"guide it (push > {db_mm:g} mm{'' if args.hold_rotation else f' / {db_deg:g} deg'}); "
              "Enter records, z + Enter re-measures the offset (hands off), q + Enter quits")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        wall, last_show = None, 0.0
        while True:
            t_loop = time.time()
            T = io.flange()
            N = drag(T_set, set_point_for(T, off), db_mm, db_deg, not args.hold_rotation)
            if N is not None:
                q = io.joints()
                c_now, c_new = clear(q), clear(q, N)
                travel = np.linalg.norm(N[:3, 3] - T_start[:3, 3]) * 1e3
                why = (guard.joints(q)
                       or (c_new < args.table_margin and c_new < c_now and f"table {c_new:.0f} mm")
                       or (travel > args.max_travel and travel > np.linalg.norm(T_set[:3, 3] - T_start[:3, 3]) * 1e3
                           and f"{travel:.0f} mm from the start"))
                if why:
                    if why != wall:
                        print(f"\nwall: {why} (the set point stays; let go and the arm springs back)")
                    wall = why
                else:
                    io.move_to(N, args.speed)
                    T_set, wall = N, None
            if select.select([sys.stdin], [], [], 0)[0]:
                key = sys.stdin.readline().strip().lower()
                if key == "q":
                    break
                if key == "z":
                    off, mm, deg = settle_offset(T_set)
                    print(f"\nre-measured: the arm rests {mm:.1f} mm, {deg:.1f} deg off its set point")
                else:
                    T, q = io.flange(), io.joints()
                    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "flange": kuka_pose(T, near),
                           "joints_deg": np.degrees(q).tolist(), "table_mm": clear(q)}
                    if T_bel is not None:
                        rec["hook_in_eyelet"] = bel_pose(T, T_bel, T_fh).tolist()
                    with open(args.out, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"\nrecorded: {fmt(T)}\n  as --success-flange: "
                          + " ".join(f"{v:.2f}" for v in rec["flange"]) + f"  (appended to {args.out})")
            if time.time() - last_show > 0.5:
                gap = offset(T_set, set_point_for(T, off))
                print(f"\r{fmt(T)} | set point {np.linalg.norm(gap[0]) * 1e3:4.1f} mm, "
                      f"{np.degrees(np.linalg.norm(gap[1])):4.1f} deg behind   ", end="", flush=True)
                last_show = time.time()
            time.sleep(max(0.0, 1.0 / args.rate - (time.time() - t_loop)))
    except KeyboardInterrupt:
        pass
    finally:
        print()
        try:
            print(f"final: {fmt(io.flange())}")
        except Exception:
            pass
        io.close()


if __name__ == "__main__":
    main()

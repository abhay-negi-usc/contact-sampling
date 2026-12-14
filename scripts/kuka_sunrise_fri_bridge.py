#!/usr/bin/env python3
"""Run sunrise-wrapper's paper pipeline (complex_assembly_motion) over LBRServer / FRI instead of ROS2ClientV2 (2026-12-11).

This bridge stands in for the ROS2ClientV2 pendant app: it connects to the wrapper's TCP server (kuka_sunrise, port 30015)
and answers its messages exactly as the app does (the protocol of kuka_hook_deploy.FakeSunrise), but every motion runs
on the real arm through kuka_hook_fri.FriIO (pyFRI, LBRServer on the smartPAD), with the campaign's guards:
  - the table check on every path (the arm and the hook vs the breadboard, --collision-mm) and the force / torque guard
    that brakes the arm mid-motion (--force-limit / --torque-limit);
  - observations recorded during each motion at 10 ms: the measured flange pose and the wrench from KUKA's external joint
    torques in the flange frame (the hook's weight subtracted by FriIO), as rows (t ms, x y z m, A B C rad, F N, M N m),
    the format ROS2ClientV2 returns;
  - execute_cartesian_spline / move_lin / move_ptp: the flange poses followed by FriIO.follow_poses / move_to; speed from
    the wrapper's relative joint velocity (change_joint_rel_vel: rel x --mm-s-per-rel mm/s, rel x --deg-s-per-rel deg/s);
  - set_impedance_values / change_ctrl_mode: logged only; FRI cannot change LBRServer's Cartesian impedance (pendant setting);
  - move_to_joint_pose: refused (the v7 runs never jump to joints; reset_to_initial_joints_* off).
Nothing in sunrise-wrapper or the other contact-sampling scripts is changed.

Usage (two terminals, or the launcher sim_local/v7_deploy/deploy/paper_fri.sh):
  1. smartPAD: LBRServer (client IP 192.168.10.150, port 30200, POSITION, CARTESIAN_IMPEDANCE); NOT ROS2ClientV2
  2. ~/abhay_ws/sim_local/v7_deploy/envs/hook_fri/bin/python kuka_sunrise_fri_bridge.py
  3. the wrapper:  python -m experiments.complex_assembly_motion --geometry hook_v7_simrep_pc_fri
The bridge first connects to the controller over FRI, then to the wrapper's server (retrying until it listens).
"""
import argparse
import json
import socket
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

import kuka_hook_deploy as D
import kuka_hook_fri as F

def relay(live, port, log):
    """Forward the wrapper's live-view datagrams (live_view_bridge in relay mode: live_view_arm false) into this bridge's
    LiveView: the believed eyelet, the trial's estimates, the tally and the status line; their q is ignored (the arm
    comes from FRI, every 10 ms)."""
    sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sk.bind(("127.0.0.1", port))
    log(f"[bridge] relaying the wrapper's estimates from udp://127.0.0.1:{port} to the viewer")
    last_text, last_est, last_tally = None, None, None
    last_trial = None
    while True:
        try:
            msg = json.loads(sk.recv(65536))
        except (ValueError, OSError):
            continue
        if not isinstance(msg, dict):
            continue
        bel = msg.get("bel")
        live.belief(None if bel is None else np.asarray(bel, dtype=float).reshape(4, 4))
        est = msg.get("est")
        if isinstance(est, dict) and est.get("id") != last_est:
            last_est = est.get("id")
            live.estimates(est.get("title", ""), est.get("rows", []))
        if isinstance(msg.get("tally"), dict) and msg["tally"] != last_tally:
            last_tally = msg["tally"]
            live.tally(last_tally)
        if isinstance(msg.get("trial"), dict) and msg["trial"] != last_trial and hasattr(live, "trial"):
            last_trial = msg["trial"]                    # the viewer's trial timer (2026-12-13)
            live.trial(last_trial)
        if msg.get("text") and msg["text"] != last_text:
            last_text = msg["text"]
            live.say(last_text)


V7_MOUNT = (-21.32, -18.91, 112.24, 0.0, 180.0, 0.0)   # flange -> hook, KUKA mm, deg (2026-12-10 calibration)


class FriSunriseBridge(D.FakeSunrise):
    """FakeSunrise's protocol, FriIO's arm."""

    def __init__(self, io, host, port, mm_s_per_rel, deg_s_per_rel, log):
        # no FakeSunrise.__init__ (it starts a kinematic robot thread); only what its protocol methods use
        self.io, self.host, self.port, self.log = io, host, port, log
        self.mm_per_rel, self.deg_per_rel = mm_s_per_rel, deg_s_per_rel
        self.rel_vel = 0.4
        self.obs, self.sock = [], socket.socket()

    def send_array(self, a):
        """As FakeSunrise.send_array, but an EMPTY array follows ROS2ClientV2's protocol (sunrise_interface.receive_array):
        rows "0", wait for "s", then the column count and nothing else (no data block, no ack)."""
        a = np.atleast_2d(a)
        if a.size == 0:
            self.send("0")
            self.recv()
            self.send(str(a.shape[1] if a.ndim == 2 else 0))
            return
        super().send_array(a)

    # ---- motion over FRI
    def _rows(self, smp):
        t, T, raw = smp["t"], smp["T"], smp["raw"]
        if not len(t):
            return []
        t0 = time.time() * 1e3
        return [np.concatenate([[t0 + 1e3 * (ti - t[0])], self.wire(Ti), wi]) for ti, Ti, wi in zip(t, T, raw)]

    def _speeds(self):
        return max(5.0, self.rel_vel * self.mm_per_rel), max(5.0, self.rel_vel * self.deg_per_rel)

    def move(self, poses):
        """A spline / line through flange poses (x y z m, A B C rad), recorded."""
        T = [D.kuka_tf(p[:3], np.degrees(p[3:])) for p in np.atleast_2d(poses)]
        mm_s, deg_s = self._speeds()
        self.obs = []
        try:
            smp = self.io.follow_poses(T, mm_s=mm_s, deg_s=deg_s, label="spline")
        except (D.RobotFault, D.TableCollision) as e:      # guard tripped or the path refused: stop, keep what was recorded
            self.log(f"[bridge] motion stopped: {e}")
            smp = getattr(self.io, "last_trip", None) or {"t": np.zeros(0), "T": np.zeros((0, 4, 4)), "raw": np.zeros((0, 6))}
        self.obs = self._rows(smp)

    def run(self):
        for k in range(1200):                              # the wrapper may still be starting: retry for ~2 min
            try:
                self.sock.connect((self.host, self.port))
                break
            except OSError:
                if k % 50 == 0:
                    self.log(f"[bridge] waiting for the wrapper's server at {self.host}:{self.port}")
                time.sleep(0.1)
        else:
            raise SystemExit("[bridge] the wrapper's server never came up")
        self.log("[bridge] connected to the wrapper (as ROS2ClientV2 would)")
        self.recv()  # "Okay"
        self.send("Establish_Communication")
        while True:
            try:
                cmd = self.recv()
            except (ConnectionError, OSError):
                self.log("[bridge] the wrapper closed the connection")
                return
            if cmd == "close_connection":
                return
            if cmd == "change_joint_rel_vel":
                self.send("s"); self.rel_vel = float(self.recv()); self.send("Done")
                self.log(f"[bridge] speed: rel {self.rel_vel} -> {self._speeds()[0]:.0f} mm/s, {self._speeds()[1]:.0f} deg/s")
            elif cmd in ("change_ctrl_mode", "change_obs_time"):
                self.send("s"); v = self.recv(); self.send("Done")
                if cmd == "change_ctrl_mode":
                    self.log(f"[bridge] control mode request '{v}' ignored (LBRServer's mode is set on the smartPAD)")
            elif cmd == "set_impedance_values":
                a = self.get_array(); self.send("Done")
                self.log(f"[bridge] impedance request {np.round(a.reshape(-1)[:6], 1).tolist()} ignored "
                         "(FRI cannot change LBRServer's Cartesian impedance)")
            elif cmd == "get_fk":
                self.send_array(self.wire(self.io.flange())); self.send("Done")
            elif cmd == "send_joint_pos":
                self.send_array(self.io.joints()); self.send("Done")
            elif cmd == "move_to_joint_pose":
                self.get_array()
                raise SystemExit("[bridge] move_to_joint_pose is not supported over FRI here (set reset_to_initial_joints_* off)")
            elif cmd in ("move_lin", "move_ptp"):
                self.move(self.get_array()); self.send("Done")
            elif cmd == "execute_cartesian_spline":
                poses = self.get_array(); self.send("Done")
                choice = self.recv()                       # partial-insertion check: off in the v7 geometries
                if "do_not" not in choice:
                    raise SystemExit("[bridge] check_partial_insertion is not supported over FRI here")
                self.move(poses); self.send("Done")
            elif cmd == "recv_obs":
                self.send_array(np.array(self.obs).reshape(-1, 13)); self.send("Done")
            else:
                self.log(f"[bridge] unknown command '{cmd}': stopping")
                return


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    F.add_fri_args(p)
    p.add_argument("--wrapper-host", default="192.168.10.150", help="the wrapper's server (kuka_sunrise system_IP)")
    p.add_argument("--wrapper-port", type=int, default=30015)
    p.add_argument("--mm-s-per-rel", type=float, default=100.0, help="mm/s per unit of relative joint velocity (0.4 -> 40)")
    p.add_argument("--deg-s-per-rel", type=float, default=75.0)
    p.add_argument("--force-limit", type=float, default=60.0)
    p.add_argument("--torque-limit", type=float, default=6.0)
    p.add_argument("--table-mm", type=float, default=33.0)
    p.add_argument("--collision-mm", type=float, default=10.0)
    p.add_argument("--flange-to-hook", type=float, nargs=6, default=list(V7_MOUNT))
    p.add_argument("--arm-points", default=str(D.ARM_POINTS))
    p.add_argument("--live-view", default="127.0.0.1:6009", help="stream the arm in real time to the viewer (off: don't)")
    p.add_argument("--relay-port", type=int, default=6010, help="the wrapper's estimates arrive here (0: no relay)")
    p.add_argument("--fake-q0-deg", type=float, nargs=7, default=[-17.7, 74.6, 21.0, -80.1, -99.3, 108.0, -12.5],
                   help="--fake-fri only: the simulated arm's start joints (default the cell's start pose)")
    a = p.parse_args()
    log = lambda s: print(s, flush=True)  # noqa: E731
    import kuka_hook_live
    live = kuka_hook_live.from_address(a.live_view)
    if live is not None:
        live.say("paper pipeline over LBRServer (FRI bridge)")
        if a.relay_port:
            threading.Thread(target=relay, args=(live, a.relay_port, log), name="relay", daemon=True).start()
    io = F.open_fri(a, live, log, a.force_limit, a.torque_limit, q0=np.deg2rad(a.fake_q0_deg) if a.fake_fri else None)
    T_fh = D.kuka_tf(np.asarray(a.flange_to_hook[:3]) * 1e-3, a.flange_to_hook[3:])
    io.clear = D.Clearance(a.arm_points, T_fh, a.table_mm)
    io.collide_mm = a.collision_mm if a.collision_mm >= 0 else None
    log(f"[bridge] FRI up; table guard {io.collide_mm} mm, force / torque guard {a.force_limit} N / {a.torque_limit} N m")
    try:
        FriSunriseBridge(io, a.wrapper_host, a.wrapper_port, a.mm_s_per_rel, a.deg_s_per_rel, log).run()
    finally:
        io.close()


if __name__ == "__main__":
    main()

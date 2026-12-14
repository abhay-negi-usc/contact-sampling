#!/usr/bin/env python3
"""CODA on the CLIP over LBRServer / FRI instead of ROS2ClientV2 (2026-12-13).

kuka_sunrise_fri_bridge.py (the hook's ROS2ClientV2 stand-in, unchanged) for the clip mounted directly on the flange
(clip_v8), with what differs from ROS2ClientV2 reproduced or compensated:

  WRENCH. ROS2ClientV2 logs getExternalForceTorque(flange) with Sunrise's model of its attached tool ("peg", BNC
  load data) removed; over FRI the wrench comes from KUKA's external joint torques, pinv(J^T) tau_ext, also force and
  moment about the flange in the flange frame (kuka_hook_fri), but with LBRServer's load model and the iiwa's
  ~3-4 N rest offset in it. Both offsets depend on the tool's orientation. Each path's free-space offset is modelled
  as W_off = [g_f, 1] @ B (B 4 x 6, g_f the unit gravity direction in the flange frame):
    - B_ros: fitted on the ROS2ClientV2 clip runs' free-space rows (CAD separation > 1 mm, 1,048 rows, 2026-12-12:
      sim_local/clip_fri/payload_clip_v8_ros2.npz; |F| ~1.6 N there);
    - B_fri: fitted here, live: the constant from a still sample at the start (if the clip is clear of the rail),
      then refit on every motion's free-space samples (the clip more than --free-mm above the seat in the hole frame),
      ridge on the gravity part as B_ros.
  The wrapper gets W_fri - [g_f, 1] @ B_fri + [g_f, 1] @ B_ros (--wrench-target ros2, default): in free space what
  ROS2ClientV2 reads, in contact the contact wrench on top of it. --wrench-target contact sends the offset-free
  contact wrench instead. FriIO's own hook-weight subtraction is off (it is the hook's 0.193 kg, not the clip's).
  Every motion's raw FRI wrench, the wrench sent and the models are saved (--log-dir) for later analysis.

  SPEED. The wrapper's relative joint velocity maps to Cartesian speed here; the hook's scale (100 mm/s, 75 deg/s per
  unit) would run the clip's rotation-heavy chunks ~2x faster than ROS2ClientV2 did. Default 36 mm/s and 26 deg/s per
  unit: fitted to the ROS2ClientV2 clip chunks' durations at 0.7 and 1.0 (14 chunks, log-RMSE 0.33).

  JOINT RESETS. The clip runs move to robot.initial_joint_positions before every trial (move_to_joint_pose); the hook
  bridge refuses that. Here it is a joint-space move (half-cosine profile, at most rel x 40 deg/s of the largest joint,
  checked against the joint limits, singularities and the table first).

  TABLE / GUARDS. Table check on the ARM only (links and flange; the clip works next to the rail on the breadboard,
  where a tool check would refuse the final approach) at --collision-mm. Force / torque guard 70 N / 7 N m by default
  (the ROS2ClientV2 clip runs peaked at 63 N / 6.7 N m), relative to each move's start.

  TRACKING BIAS (2026-12-13, --track-bias, default OFF since 09:05: the gap between set point and measured pose is not
  a constant -- (1.2, 2.3, -1.0) mm at the pre-assembly pose, (3.2, 0.3, -4.8) at the lift, (-1.1..-1.9, -0.2, -0.7..0)
  at the path start, up to 3 deg -- so one value applied everywhere made the start pose worse. track.csv and moves/
  (the timed commanded path and the measured samples of every long move) are logged for a path-dependent correction).
  Original note: Under LBRServer's Cartesian impedance the arm rests off its set
  point in free space: measured - commanded = (-2.0, +0.1, +0.4) mm in the base frame, ~0.6 deg, repeatable to 0.3 mm
  (clip runs of 2026-12-13; the tool's load data in Sunrise is not this mount's, 6.6 N at rest / 2000 N/m). ROS2ClientV2
  tracked the same paths to ~1 mm, and the pipeline plans in measured poses and expects the arm to go where it sends
  it: 1.7 mm short in the hole's x, the clip misses the hook on every attempt of the nominal path (0 of 63). The bias
  (set point - measured: a translation in the base frame and a rotation of the flange) is measured before a Cartesian
  move whenever the arm is at rest with the clip more than --free-mm above the seat, bounded (6 mm, 2.5 deg), and
  added to every Cartesian target. A measured pose sent back as a target therefore maps to the set point of now.

  TRACKING SERVO (2026-12-13 09:15; auto/bridge_opts.json {"servo": "on", "ki": 3.0, "max_deg": 0.3}, default off).
  Time-aligned logs (moves/): under LBRServer's spring the measured arm trails its set point by a friction band, 2-3 mm
  and 1-2 deg along the clip path even at 14 mm/s (repeatable to ~0.5 mm), 5 mm / 8 deg at 36 mm/s: at the hook the
  clip is 2-3 mm short and low, and the nominal path never seats (0 of 80 attempts in the true frame). While a
  Cartesian move streams, a slow integral of the flange's tracking error (nominal pose of now - measured pose; base
  frame) is added to the set point through the Jacobian, capped at max_mm / max_rot_deg (3 mm / 0.8 deg): in free space
  the measured pose follows the path; in contact the extra push is bounded by the cap (6 N / 2.8 N m on LBRServer's
  spring), the guards unchanged. (A first version on the JOINT error was wrong: see _servo_wrap.)

  NOT COMPENSATED: the IMPEDANCE. FRI cannot set LBRServer's Cartesian impedance; the wrapper's CLIP_MEDIUM request
  (3000 N/m, 25 / 100 / 50 N m/rad, about ROS2ClientV2's BNC tool frame) is logged and ignored. LBRServer runs the
  spring it was started with (KUKA's default 2000 N/m, 200 N m/rad about the flange, unless that app sets another):
  with it the clip yields differently in contact, and the same rotation into a contact makes several times the torque.

Usage (or the launcher sim_local/v7_deploy/deploy/coda_clip_fri.sh, which runs both):
  1. smartPAD: LBRServer (client IP 192.168.10.150, port 30200, POSITION, CARTESIAN_IMPEDANCE); NOT ROS2ClientV2
  2. ~/abhay_ws/sim_local/v7_deploy/envs/hook_fri/bin/python kuka_sunrise_fri_bridge_clip.py
  3. the wrapper: python -m experiments.complex_assembly_motion --geometry clip_v8_coda_2x_fri
"""
import argparse
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import kuka_hook_deploy as D
import kuka_hook_fri as F
import kuka_sunrise_fri_bridge as B

CLIP_MOUNT = (1.11, -0.12, 24.25, 0.0, 0.0, 180.0)                  # flange -> clip (mm, deg): CAD nominal, confirmed
CLIP_SEAT = (668.121, -134.524, 87.847, 181.014, 0.978, 179.109)     # flange at the seat: clip_v8 fit 20261212_231649
ROS2_MODEL = "/home/rp/abhay_ws/sim_local/clip_fri/payload_clip_v8_ros2.npz"
RESET_Q0_DEG = [6.55, 60.85, -29.26, -81.06, 37.21, 47.13, -36.67]   # the clip configs' robot.initial_joint_positions


def kuka(pose_mm_deg):
    return D.kuka_tf(np.asarray(pose_mm_deg[:3], float) * 1e-3, pose_mm_deg[3:])


class WrenchMap:
    """FRI wrench -> the ROS2ClientV2 reading (or the contact wrench); see the module docstring, WRENCH."""

    def __init__(self, B_ros, T_fc, T_bf_seat, free_mm, target, log, ridge=1.0, keep=20000):
        self.B_ros, self.target, self.log, self.ridge, self.keep = B_ros, target, log, float(ridge), int(keep)
        self.T_fc = T_fc
        self.T_hb = np.linalg.inv(T_bf_seat @ T_fc)          # base -> hole: the clip frame is the hole frame when seated
        self.free_mm = float(free_mm)
        self.B_fri, self.X, self.W, self.n_new = None, np.zeros((0, 4)), np.zeros((0, 6)), 0

    @staticmethod
    def features(T_bf):
        g = np.einsum("nji,j->ni", T_bf[:, :3, :3], np.array([0.0, 0.0, -1.0]))
        return np.c_[g, np.ones(len(g))]

    def height_mm(self, T_bf):
        return 1e3 * (self.T_hb @ T_bf @ self.T_fc)[:, 2, 3]

    def _fit(self):
        A = self.X.T @ self.X + self.ridge * np.diag([1.0, 1.0, 1.0, 0.0])
        self.B_fri = np.linalg.solve(A, self.X.T @ self.W)

    def tare(self, T_bf, raw):
        """The constant term from a still sample, if the clip is clear of the rail."""
        T_bf, raw = np.asarray(T_bf).reshape(-1, 4, 4), np.asarray(raw).reshape(-1, 6)
        if not len(raw):
            return
        h = float(np.median(self.height_mm(T_bf)))
        if h < self.free_mm:
            self.log(f"[wrench] the clip is {h:.0f} mm above the seat (< {self.free_mm:.0f}): no start tare; the FRI "
                     "offset is fitted on the first free-space motion")
            return
        self.add(T_bf, raw, refit=True)
        self.log(f"[wrench] start tare at {h:.0f} mm above the seat: FRI |F| {np.linalg.norm(raw[:, :3], axis=1).mean():.2f} N "
                 f"at rest; constant {np.round(self.B_fri[3], 2).tolist()}")

    def add(self, T_bf, raw, refit=True):
        free = self.height_mm(T_bf) > self.free_mm
        if free.any():
            self.X = np.r_[self.X, self.features(T_bf[free])][-self.keep:]
            self.W = np.r_[self.W, raw[free]][-self.keep:]
            self.n_new += int(free.sum())
        if refit and len(self.X) and (self.B_fri is None or self.n_new >= 50):
            self._fit()
            self.n_new = 0
        return int(free.sum())

    def apply(self, T_bf, raw):
        T_bf, raw = np.asarray(T_bf).reshape(-1, 4, 4), np.asarray(raw, float).reshape(-1, 6)
        n_free = self.add(T_bf, raw)
        X = self.features(T_bf)
        out = raw.copy()
        if self.B_fri is not None:
            out -= X @ self.B_fri
        if self.target == "ros2":
            out += X @ self.B_ros
        return out, n_free

    def state(self):
        return {"B_fri": None if self.B_fri is None else self.B_fri.tolist(), "B_ros": self.B_ros.tolist(),
                "n_free_rows": int(len(self.X)), "target": self.target, "free_mm": self.free_mm}


class ClipFriBridge(B.FriSunriseBridge):
    """The hook bridge's protocol and FRI motions, with the clip's wrench map, joint resets and logs."""

    def __init__(self, io, host, port, mm_s_per_rel, deg_s_per_rel, log, wmap, log_dir, max_joint_deg_s=40.0,
                 track_bias=True, bias_max_mm=6.0, bias_max_deg=2.5):
        super().__init__(io, host, port, mm_s_per_rel, deg_s_per_rel, log)
        self.wmap, self.log_dir, self.max_joint_deg_s = wmap, Path(log_dir), float(max_joint_deg_s)
        self.rec = {"t": [], "T": [], "raw": [], "sent": [], "move": []}
        self.n_moves = 0
        self.track_bias, self.bias_max_mm, self.bias_max_deg = bool(track_bias), float(bias_max_mm), float(bias_max_deg)
        self.bias_t, self.bias_rv, self.n_bias = np.zeros(3), np.zeros(3), 0     # m (base frame), rotation vector (rad)
        self.free_mm_s, self.free_deg_s = 0.0, 0.0                                # faster free-space moves (0 = off)
        self.servo, self.servo_ki = False, 3.0                                    # tracking servo (module docstring)
        self.servo_max_m, self.servo_max_rot, self.servo_hold = 3.0e-3, np.deg2rad(0.8), 0.4

    # ---- tracking servo
    def _servo_wrap(self, sample, st):
        """sample(t) -> joints with the correction of the Cartesian tracking error (2026-12-13 09:30; the first version
        integrated the JOINT error: wrong, under Cartesian impedance the joints rest off their set points in the arm's
        null space while the flange is where it should be -- every joint sat at its cap and the flange error stayed).
        c = integral of (nominal flange pose of now - measured flange pose): translation (m) and rotation vector (rad)
        in the base frame, capped at servo_max_mm / servo_max_rot; joints += damped pinv(J) c, each capped at 1 deg."""
        arm, model = self.io.arm, self.io.model
        jac = getattr(model, "jacobian", None)
        lead = float(getattr(arm, "line_lookahead", 0.0) or 0.0)
        lam2 = 0.02 ** 2

        def corrected(t_for):
            q_nom = np.asarray(sample(t_for), dtype=float)
            now = time.monotonic()
            dt = 0.0 if st["t"] is None else min(now - st["t"], 0.05)
            st["t"] = now
            t_now = 0.5 * t_for if t_for < 2.0 * lead else t_for - lead     # the stream runs `lead` ahead of the clock
            try:
                T_n = np.asarray(model.fk(np.asarray(sample(t_now), dtype=float)), dtype=float)
                T_m = np.asarray(model.fk(np.asarray(arm._state().q, dtype=float)), dtype=float)
                e = np.r_[T_n[:3, 3] - T_m[:3, 3], Rotation.from_matrix(T_n[:3, :3] @ T_m[:3, :3].T).as_rotvec()]
                c = st["c"] + self.servo_ki * dt * e
                nt, nr = np.linalg.norm(c[:3]), np.linalg.norm(c[3:])
                if nt > self.servo_max_m:
                    c[:3] *= self.servo_max_m / nt
                if nr > self.servo_max_rot:
                    c[3:] *= self.servo_max_rot / nr
                J = np.asarray(jac(q_nom), dtype=float)
                d = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), c)
                m = float(np.abs(d).max())
                if m > np.deg2rad(1.0):
                    d *= np.deg2rad(1.0) / m
                st["c"], st["d"] = c, d
                st["max_mm"] = max(st["max_mm"], 1e3 * float(np.linalg.norm(c[:3])))
                st["max_deg"] = max(st["max_deg"], float(np.degrees(np.linalg.norm(c[3:]))))
                st["max"] = max(st["max"], float(np.abs(d).max()))
            except Exception as ex:                                       # no state / kinematics: keep the correction
                st["err"] = repr(ex)
            return q_nom + st["d"]
        return corrected

    # ---- tracking bias (see the module docstring)
    def _update_bias(self):
        """Set point - measured pose, taken at rest in free space (the clip more than free_mm above the seat)."""
        if not self.track_bias:
            return
        try:
            T_m = np.asarray(self.io.flange(), dtype=float)
            T_c = np.asarray(self.io.model.fk(self.io.joints_cmd()), dtype=float)
        except Exception as e:  # no state yet: keep the bias as it is
            self.log(f"[bias] not measured ({e!r})")
            return
        if float(self.wmap.height_mm(T_m[None])[0]) <= self.wmap.free_mm:
            return
        t = T_c[:3, 3] - T_m[:3, 3]
        rv = Rotation.from_matrix(T_c[:3, :3] @ T_m[:3, :3].T).as_rotvec()
        if np.linalg.norm(t) * 1e3 > self.bias_max_mm or np.degrees(np.linalg.norm(rv)) > self.bias_max_deg:
            self.log(f"[bias] {np.round(t * 1e3, 2).tolist()} mm / {np.round(np.degrees(rv), 2).tolist()} deg is beyond "
                     f"{self.bias_max_mm} mm / {self.bias_max_deg} deg: not taken (arm not at rest, or in contact?)")
            return
        w = 1.0 if self.n_bias == 0 else 0.5                 # the first measurement as it is, then a running mean
        self.bias_t, self.bias_rv = (1 - w) * self.bias_t + w * t, (1 - w) * self.bias_rv + w * rv
        self.n_bias += 1
        if self.n_bias <= 3 or self.n_bias % 20 == 0:
            self.log(f"[bias] set point - measured at rest in free space (#{self.n_bias}): "
                     f"{np.round(self.bias_t * 1e3, 2).tolist()} mm (base), {np.round(np.degrees(self.bias_rv), 2).tolist()} deg")

    def _biased(self, T):
        if not self.track_bias or self.n_bias == 0:
            return T
        out = np.array(T, dtype=float)
        out[:3, 3] += self.bias_t
        out[:3, :3] = Rotation.from_rotvec(self.bias_rv).as_matrix() @ out[:3, :3]
        return out

    def move(self, poses):
        """The hook bridge's move, with the tracking bias added to every target."""
        T = [D.kuka_tf(p[:3], np.degrees(p[3:])) for p in np.atleast_2d(poses)]
        T_des_last = np.array(T[-1], dtype=float)
        self._update_bias()
        T = [self._biased(Ti) for Ti in T]
        T_sent = T
        mm_s, deg_s = self._speeds()
        # free-space moves faster (2026-12-13, user: resets are the bottleneck; auto/bridge_opts.json free_mm_s / free_deg_s):
        # a move whose start and every target keep the clip more than free_mm above the seat runs at least this fast
        if self.free_mm_s:
            try:
                h = self.wmap.height_mm(np.array([np.asarray(self.io.flange(), dtype=float)] + [np.asarray(Ti, dtype=float) for Ti in T]))
                if float(h.min()) > self.wmap.free_mm:
                    mm_s, deg_s = max(mm_s, self.free_mm_s), max(deg_s, self.free_deg_s)
                    self.n_fast = getattr(self, "n_fast", 0) + 1
            except Exception as e:
                self.log(f"[bridge] free-space speed not applied ({e!r})")
        self.obs = []
        cap, orig_follow = {}, self.io.follow

        def _follow(flange_path, times, label="path"):     # keep the timed path follow_poses streams
            cap["path"], cap["times"] = np.array(flange_path), np.array(times)
            return orig_follow(flange_path, times, label)
        self.io.follow = _follow
        arm, sv = self.io.arm, {"d": np.zeros(7), "c": np.zeros(6), "t": None, "max": 0.0, "max_mm": 0.0, "max_deg": 0.0}
        orig_stream = arm._stream_timed
        if self.servo:
            def _stream_timed(sample, duration, epoch, label):          # the correction, and a short hold to settle on it
                return orig_stream(self._servo_wrap(sample, sv), float(duration) + self.servo_hold, epoch, label)
            arm._stream_timed = _stream_timed
        try:
            smp = self.io.follow_poses(T, mm_s=mm_s, deg_s=deg_s, label="spline")
        except (D.RobotFault, D.TableCollision) as e:      # guard tripped or the path refused: stop, keep what was recorded
            self.log(f"[bridge] motion stopped: {e}")
            smp = getattr(self.io, "last_trip", None) or {"t": np.zeros(0), "T": np.zeros((0, 4, 4)), "raw": np.zeros((0, 6))}
        finally:
            self.io.follow = orig_follow
            if self.servo:
                arm._stream_timed = orig_stream
                try:
                    with open(self.log_dir / "servo.csv", "a") as f:
                        f.write(",".join(f"{v:.4f}" for v in np.r_[time.time(), len(T), np.degrees(sv["max"]), sv["max_mm"], sv["max_deg"],
                                                                     1e3 * sv["c"][:3], np.degrees(sv["c"][3:])]) + "\n")
                except Exception:
                    pass
                if "err" in sv:
                    self.log(f"[servo] state not read during a move: {sv['err']}")
        try:
            if len(T) >= 20 and "path" in cap and len(smp["t"]):
                (self.log_dir / "moves").mkdir(parents=True, exist_ok=True)
                self._n_cap = getattr(self, "_n_cap", 0) + 1
                np.savez_compressed(self.log_dir / "moves" / f"move_{self._n_cap:05d}.npz", wall=time.time(),
                                    cmd=cap["path"], cmd_t=cap["times"], meas=np.asarray(smp["T"]),
                                    meas_t=np.asarray(smp["t"]) - float(np.asarray(smp["t"])[0]), raw=np.asarray(smp["raw"]),
                                    targets=np.array(T))
        except Exception as e:
            self.log(f"[track] move not saved ({e!r})")
        self.obs = self._rows(smp)
        self._track_log(T_sent[-1], T_des_last)

    def _track_log(self, T_sent_last, T_des_last):
        """One row per Cartesian move in track.csv: time, move, clip height above the seat (mm), then x y z (mm, base)
        of the last target as requested, as sent (with the bias), of the set point (FK of the commanded joints) and of
        the measured flange after the move settled, and the set point - measured rotation vector (deg)."""
        try:
            T_c = np.asarray(self.io.model.fk(self.io.joints_cmd()), dtype=float)
            T_m = np.asarray(self.io.flange(), dtype=float)
            rv = np.degrees(Rotation.from_matrix(T_c[:3, :3] @ T_m[:3, :3].T).as_rotvec())
            row = np.r_[time.time(), self.n_moves, float(self.wmap.height_mm(T_m[None])[0]), T_des_last[:3, 3] * 1e3,
                        T_sent_last[:3, 3] * 1e3, T_c[:3, 3] * 1e3, T_m[:3, 3] * 1e3, rv]
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_dir / "track.csv", "a") as f:
                f.write(",".join(f"{v:.4f}" for v in row) + "\n")
        except Exception as e:
            self.log(f"[track] not logged ({e!r})")

    # ---- the wrench
    def _rows(self, smp):
        if len(smp["t"]):
            sent, n_free = self.wmap.apply(smp["T"], smp["raw"])
            self.n_moves += 1
            for k, v in (("t", smp["t"]), ("T", smp["T"]), ("raw", smp["raw"]), ("sent", sent)):
                self.rec[k].append(np.asarray(v))
            self.rec["move"].append(np.full(len(sent), self.n_moves))
            if self.n_moves % 20 == 0:
                self.save()
            smp = dict(smp, raw=sent)
        return super()._rows(smp)

    def save(self):
        if not self.rec["t"]:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.log_dir / "wrench_log.npz", **{k: np.concatenate(v) for k, v in self.rec.items()})
        (self.log_dir / "wrench_model.json").write_text(json.dumps(self.wmap.state(), indent=1))

    # ---- joint resets (move_to_joint_pose)
    def move_joints(self, q_target):
        q_t = np.asarray(q_target, dtype=float).reshape(-1)[:7]
        self.obs = []
        s = self.io.arm._commanding("joint move")
        if s is None:
            raise D.RobotFault("joint move: the arm cannot be commanded (FRI session? see the [fri] lines)")
        q0 = np.asarray(s.q_cmd, dtype=float)
        dq = q_t - q0
        big = float(np.degrees(np.abs(dq).max()))
        if big < 0.05:
            return
        vel = min(self.max_joint_deg_s, max(5.0, self.rel_vel * self.max_joint_deg_s))
        dur = max(1.0, np.pi / 2 * big / vel)                # half-cosine: peak speed pi/2 x the mean
        n = max(2, int(np.ceil(big / 0.5)), int(np.ceil(dur / self.io.dt)))
        tt = np.linspace(0.0, dur, n + 1)[1:]
        u = 0.5 - 0.5 * np.cos(np.pi * tt / dur)
        q_path = [q0] + [q0 + x * dq for x in u]
        self.log(f"[bridge] joint move: largest joint {big:.1f} deg in {dur:.1f} s")
        try:
            ok, _ = self.io._stream(q_path, tt, int(s.epoch), "joint move")
            if not ok:
                self.log(f"[bridge] joint move stopped by the guard: {self.io.tripped}")
        except (D.RobotFault, D.TableCollision, D.SingularityAhead) as e:
            self.log(f"[bridge] joint move REFUSED, the arm stays where it is: {e}")
        time.sleep(self.io.settle_s)

    def run(self):
        """The hook bridge's message loop, plus move_to_joint_pose."""
        for k in range(1200):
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
        self.recv()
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
                q = self.get_array()
                self.move_joints(q)
                self.send("Done")
            elif cmd in ("move_lin", "move_ptp"):
                self.move(self.get_array()); self.send("Done")
            elif cmd == "execute_cartesian_spline":
                poses = self.get_array(); self.send("Done")
                choice = self.recv()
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
    p.add_argument("--mm-s-per-rel", type=float, default=36.0, help="mm/s per unit of relative joint velocity")
    p.add_argument("--deg-s-per-rel", type=float, default=26.0, help="deg/s per unit of relative joint velocity")
    p.add_argument("--max-joint-deg-s", type=float, default=40.0, help="joint resets: largest joint at rel 1.0")
    p.add_argument("--force-limit", type=float, default=70.0)
    p.add_argument("--torque-limit", type=float, default=7.0)
    p.add_argument("--table-mm", type=float, default=33.0)
    p.add_argument("--collision-mm", type=float, default=10.0, help="the arm's links / flange vs the table")
    p.add_argument("--flange-to-clip", type=float, nargs=6, default=list(CLIP_MOUNT))
    p.add_argument("--success-flange", type=float, nargs=6, default=list(CLIP_SEAT))
    p.add_argument("--ros2-model", default=ROS2_MODEL, help="B_ros: the ROS2ClientV2 path's free-space offset model")
    p.add_argument("--wrench-target", choices=["ros2", "contact"], default="ros2")
    p.add_argument("--free-mm", type=float, default=18.0, help="the clip this far above the seat = free space")
    p.add_argument("--track-bias", choices=["on", "off"], default=os.environ.get("CLIP_FRI_TRACK_BIAS", "off"),
                   help="add the free-space tracking bias (set point - measured at rest) to Cartesian targets")
    p.add_argument("--arm-points", default=str(D.ARM_POINTS))
    p.add_argument("--log-dir", default=f"/home/rp/abhay_ws/sim_local/clip_fri/runs/{time.strftime('%Y%m%d_%H%M%S')}")
    p.add_argument("--live-view", default="127.0.0.1:6009", help="stream the arm to the viewer (off: don't)")
    p.add_argument("--relay-port", type=int, default=6010, help="the wrapper's estimates arrive here (0: no relay)")
    p.add_argument("--fake-q0-deg", type=float, nargs=7, default=RESET_Q0_DEG)
    a = p.parse_args()
    a.payload_in_sunrise = True          # no hook-weight subtraction: the offsets are modelled here (WrenchMap)
    log = lambda s: print(s, flush=True)  # noqa: E731
    import kuka_hook_live
    live = kuka_hook_live.from_address(a.live_view)
    if live is not None:
        live.say("CODA clip over LBRServer (FRI bridge)")
        if a.relay_port:
            threading.Thread(target=B.relay, args=(live, a.relay_port, log), name="relay", daemon=True).start()
    io = F.open_fri(a, live, log, a.force_limit, a.torque_limit, q0=np.deg2rad(a.fake_q0_deg) if a.fake_fri else None)
    log("[bridge] clip: FriIO's hook-weight subtraction is OFF; the wrench offsets are modelled by the bridge instead")
    T_fc, T_seat = kuka(a.flange_to_clip), kuka(a.success_flange)
    io.clear = D.Clearance(a.arm_points, T_fc, a.table_mm)
    io.clear.hook_f = np.zeros((1, 3))   # the arm and the flange only (see TABLE / GUARDS)
    io.collide_mm = a.collision_mm if a.collision_mm >= 0 else None
    B_ros = np.load(a.ros2_model)["B"]
    wmap = WrenchMap(B_ros, T_fc, T_seat, a.free_mm, a.wrench_target, log)
    st = io.sample_static()
    wmap.tare(st["T"], st["raw"])
    log(f"[bridge] FRI up; clip mount {a.flange_to_clip}, seat {a.success_flange}; table guard (arm only) "
        f"{io.collide_mm} mm; force / torque guard {a.force_limit} N / {a.torque_limit} N m; speed per rel "
        f"{a.mm_s_per_rel} mm/s, {a.deg_s_per_rel} deg/s; wrench target {a.wrench_target}; logs {a.log_dir}")
    br = ClipFriBridge(io, a.wrapper_host, a.wrapper_port, a.mm_s_per_rel, a.deg_s_per_rel, log, wmap, a.log_dir,
                       a.max_joint_deg_s, track_bias=a.track_bias == "on")
    log(f"[bridge] tracking bias compensation {a.track_bias}")
    opts_file = Path("/home/rp/abhay_ws/sim_local/clip_fri/auto/bridge_opts.json")
    if opts_file.exists() and not a.fake_fri or os.environ.get("CLIP_FRI_SERVO_TEST"):
        try:
            o = json.loads(opts_file.read_text()) if opts_file.exists() else {"servo": "on"}
            br.servo = str(o.get("servo", "off")) == "on"
            br.servo_ki, br.servo_hold = float(o.get("ki", 3.0)), float(o.get("hold_s", 0.4))
            br.servo_max_m, br.servo_max_rot = 1e-3 * float(o.get("max_mm", 3.0)), np.deg2rad(float(o.get("max_rot_deg", 0.8)))
            br.free_mm_s, br.free_deg_s = float(o.get("free_mm_s", 0.0)), float(o.get("free_deg_s", 0.0))
            if os.environ.get("CLIP_FRI_SERVO_TEST"):          # rehearsals on the fake controller
                br.servo = True
            if getattr(io.model, "jacobian", None) is None:
                br.servo = False
                log("[bridge] the arm model has no jacobian: tracking servo off")
        except Exception as e:
            log(f"[bridge] {opts_file} not read ({e!r}): tracking servo off")
    log(f"[bridge] free-space moves at >= {br.free_mm_s:g} mm/s, {br.free_deg_s:g} deg/s (0 = as commanded)")
    log(f"[bridge] tracking servo {'on' if br.servo else 'off'} (Cartesian; ki {br.servo_ki} /s, cap {1e3 * br.servo_max_m:.1f} mm / "
        f"{np.degrees(br.servo_max_rot):.2f} deg, hold {br.servo_hold} s)")
    try:
        br.run()
    finally:
        br.save()
        io.close()


if __name__ == "__main__":
    main()

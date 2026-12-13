#!/usr/bin/env python3
"""Run a hook/eyelet assembly policy (train_hook_rl.py, declared completion) on a KUKA LBR iiwa 14 through Sunrise
(sunrise-wrapper-abhay's kuka_sunrise), or on kuka_hook_sim.py's simulated iiwa through the same loop.

Frames (4x4, metres): base (the robot's), flange (Sunrise's), hook (this repo's hook frame: origin the inside of the
crook, shaft along +z; the hardware's "peg", assembly_config.json pose_flange_to_peg) and eyelet (this repo's; the
hardware's "hole"). The assembled hook pose is the eyelet frame itself, so the true eyelet is
base_to_flange_success * flange_to_peg. bel is the believed eyelet: the true one moved by the belief error (the
true eyelet's pose in bel: x, y, z mm, rotation vector deg, as training's goal_error).

The policy's task frame is bel; it never sees the base frame:
  observation (STOP_ACTOR_DIM = 21): the hook's pose in bel, position / 50 mm and the first two columns of its
    rotation matrix; the contact wrench on the hook, in the hook frame with torque about the hook's origin
    (hook_rl_env.wrench_features); the last motion action.
  action (7, in [-1, 1]): a delta pose times max_delta (x, y, z mm; rotation vector x, y, z deg) along bel's axes,
    turning about the hook's origin (the crook), applied to the hook's measured pose; the seventh value > 0
    declares the hook assembled, which ends the episode with the robot holding still.
Translation and rotation axes are bel's, not the hook's: the attached part only supplies the point turned about
and the frame of the wrench.

Wrench: Sunrise's getExternalForceTorque(flange) (joint-torque estimate, flange frame, torque about the flange
origin), recorded every 10 ms while a motion runs. WrenchModel takes away a bias and an unmodelled load (mass and
centre, from free-space readings at several orientations: --calibrate) and a tare at each start, multiplies by
the sign convention (+1: the reading is the force the environment exerts on the robot, which is the policy's
force on the hook), and moves it to the hook's origin, hook frame. The policy is trained for gain +-15%, offset
+-0.3 N and noise up to 1 N, and the contact forces it makes are ~1-2 N: the load model is not optional on
hardware. The reading after a chunk is the median of its last TAIL_S of samples.

Execution: an action becomes one chunk, N_WAYPOINTS flange poses along the hook's straight-line, slerp-in-rotation
move about the crook, sent as one Sunrise spline (blocking) in Cartesian impedance; the next observation comes
after it ends, quasi-statically, as kuka_hook_sim found necessary. Guards stop the episode (the robot then holds
its last set point, compliant): a joint within --joint-margin of its limit, a target leaving the training bounds
(in bel), a chunk whose contact force or torque (50 ms running median) exceeds the limits (FORCE_LIMIT_N comment:
beyond them it is the gripper or arm, not modelled in training, touching the fixture).

Pull test (after a declared done): the hook is pulled PULL_MM along base +z (the eyelet stands upright in both
cells) and back; caught under the loop's top wire it moves less than PULL_CAUGHT of that, and the wire pushes
it down (a negative base-z force; a positive one with the hook caught means the wrench sign is flipped).

    export (mujoco_env): checkpoint -> numpy policy file (torch-free; the robot env has no torch) + parity check
        conda run -n mujoco_env python scripts/kuka_hook_deploy.py export CKPT --out POLICY.npz
    sim (mujoco_env): this loop on kuka_hook_sim's iiwa, the eval set's cases, Sunrise's sensing modelled (SimIO)
        conda run -n mujoco_env python scripts/kuka_hook_deploy.py sim POLICY.npz --eval-set SET.npz \\
            --cases 0-99 --out-dir OUT [--compare KUKA_SIM_RUN/episodes.csv]
    robot (sunrise_wrapper env, the ROS2ClientV2 app started on the pendant; it connects to this PC):
        /home/rp/miniconda3/envs/sunrise_wrapper/bin/python scripts/kuka_hook_deploy.py robot POLICY.npz \\
            --assembly hook_v6 [--check-only] [--calibrate] [--axes-test] [--step] [--episodes N] [--error ...]
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SUNRISE_REPO = Path("/home/rp/abhay_ws/sunrise-wrapper-abhay")
# HOOK_DEPLOY_DIR: a local copy of the deploy folder (2026-12-08: the external drive has unreadable sectors)
BULK = Path(__import__("os").environ.get("HOOK_DEPLOY_DIR", "/media/rp/Elements1/abhay_ws/contact-sampling/hook_rl/deploy"))
N_WAYPOINTS = 5
TAIL_S = 0.05  # s of samples at a chunk's end whose median is the observed wrench
GRAVITY = np.array([0.0, 0.0, -9.81])  # base frame (the iiwa stands on the table)
IIWA14_LIMITS_DEG = np.array([170.0, 120.0, 170.0, 120.0, 170.0, 120.0, 175.0])
JOINT_MARGIN_DEG = 2.0  # stop just before Sunrise's own limit stop; a wider margin cost far more episodes in sim
# On the hook, about its origin, after a GUARD_WINDOW running median. Simulated (swing cell, LOW): hook-eyelet
# contact alone peaks below 7.7 N and 0.24 N m; the gripper touching the fixture reaches 25 N, 5.8 N m.
FORCE_LIMIT_N, TORQUE_LIMIT_NM = 15.0, 1.0
GUARD_WINDOW = 5  # samples (50 ms)
# N, N m: a start residual above this is contact or a stale load model, not drift (--tare-max). The 2026-10-29
# iiwa reads 1-6 N, 0.4-1.4 N m at rest in free space with correct load data, which no load model fits.
TARE_MAX = (2.0, 0.3)
PULL_MM, PULL_CAUGHT = 8.0, 0.4
# The hook at the start must sit within this of where it was sent: each policy step restarts its target from the
# measured pose, so a static tracking offset (e.g. Sunrise's tool load data off: 0.7 kg at LOW, 210 N/m, held the
# hook 33 mm high on 2026-10-29) is added again on every step and the robot creeps away by itself.
START_TOL = (5.0, 3.0)  # mm, deg
LIFT_MM = 100.0  # free-space station above the start (bel z) for --calibrate and --axes-test
# About the hook's origin, along bel's axes: tilts only (a turn about the vertical leaves gravity's direction in the
# flange frame unchanged, so it adds nothing to the load fit), up to 30 deg: on the 2026-10-29 mount 45 deg about y
# took the A6 housing to 34 mm above the robot's base plane (sim), and a setup run with it hit something.
CALIB_ROTVECS_DEG = [(0, 0, 0), (30, 0, 0), (-30, 0, 0), (0, 30, 0), (0, -30, 0), (30, 30, 0), (-30, 30, 0),
                     (30, -30, 0), (-30, -30, 0)]
SAMPLE_DT = 0.01  # Sunrise's recording period
# A table round the eyelet (--table-mm, its height in the base frame; 33 mm on 2026-10-29, the eyelet's stem 10 mm
# into it) is in neither training nor kuka_hook_sim's cell. The policy pitches the hook past horizontal on its first
# steps (76 -> 97 deg on the robot), which put the A6 housing on it. --table-mode keeps the arm TABLE_MARGIN_MM above
# it by changing each chunk's action (table_limit), or stops the episode.
TABLE_MARGIN_MM = 15.0
# TABLE BARRIER (2026-12-12, opt-in: kuka_hook_campaign --table-barrier; None keeps table_limit as above). At the range
# bounds (paper corners) the policy pitched the hook to ~90 deg and down on its first steps; table_limit only kept each
# chunk no lower than the arm already was, while every chunk ended a few mm LOWER than planned (impedance under contact),
# so the clearance ratcheted 57 -> 31 -> 23 -> 16 -> 11 -> 7 mm and the 10 mm hard check skipped the trial. The barrier:
#   recover  below the margin, a chunk must climb this share of the way back to it (not just hold),
#   ema      the planned-vs-realized shortfall (mm), learned per episode as an EMA, is added to that floor,
#   lift     an action that cannot meet the floor is replaced by a straight lift (base +z), and
#   hard_mm  the hard limit (the IO's collision check) the lift is used to stay above.
TABLE_BARRIER = None
ARM_POINTS = BULK / "arm_points.npz"  # the iiwa's link shapes for Clearance (`arm-points`, mujoco_env)


# ---------------------------------------------------------------- frames
def make_tf(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def inv_tf(T):
    return make_tf(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


def kuka_tf(xyz_m, abc_deg):
    """A KUKA pose (x, y, z m; A, B, C deg = Rz(A) Ry(B) Rx(C)) as a 4x4."""
    return make_tf(Rotation.from_euler("ZYX", abc_deg, degrees=True).as_matrix(), np.asarray(xyz_m, dtype=float))


def error_tf(err):
    """T_bel_true of a belief error: the true eyelet in the believed frame (mm, rotation vector deg)."""
    return make_tf(Rotation.from_rotvec(np.deg2rad(err[3:])).as_matrix(), np.asarray(err[:3], dtype=float) * 1e-3)


def pose_tf(pos_mm, rotvec_deg):
    return make_tf(Rotation.from_rotvec(np.deg2rad(rotvec_deg)).as_matrix(), np.asarray(pos_mm, dtype=float) * 1e-3)


def interp_tf(T0, T1, u):
    """Straight line in position, slerp in rotation."""
    rv = Rotation.from_matrix(T1[:3, :3] @ T0[:3, :3].T).as_rotvec()
    return make_tf(Rotation.from_rotvec(u * rv).as_matrix() @ T0[:3, :3], (1 - u) * T0[:3, 3] + u * T1[:3, 3])


def twist(T0, T1):
    return np.concatenate([T1[:3, 3] - T0[:3, 3], Rotation.from_matrix(T1[:3, :3] @ T0[:3, :3].T).as_rotvec()])


def pose_mm_deg(T):
    """(position mm, rotation vector deg) of a 4x4."""
    return T[:3, 3] * 1e3, np.degrees(Rotation.from_matrix(T[:3, :3]).as_rotvec())


def action_path(T_bf, T_base_bel, T_fh, a6, max_delta, n=N_WAYPOINTS):
    """Flange poses (n, 4, 4) moving the hook by action a6 (6, in [-1, 1]) from its measured pose: the delta
    (times max_delta) along bel's axes, turning about the hook's origin; n evenly spaced waypoints, the last the
    target (hook_rl_env.HookAssemblyBatch.step's rule, in the robot's base frame)."""
    d = np.clip(a6, -1, 1) * max_delta
    T_bh = T_bf @ T_fh
    R_bel = T_base_bel[:3, :3]
    dp, rv = R_bel @ d[:3] * 1e-3, R_bel @ np.deg2rad(d[3:])
    T_hf = inv_tf(T_fh)
    return np.array([make_tf(Rotation.from_rotvec(s * rv).as_matrix() @ T_bh[:3, :3], T_bh[:3, 3] + s * dp) @ T_hf
                     for s in np.arange(1, n + 1) / n])


MATCH_K = (1000.0, 25.0)  # N/m, N m/rad: the impedance the policy was trained on (HOOK_LOW, the Newton cell's spring)


def clip_norm(v, n):
    m = float(np.linalg.norm(v))
    return v * (n / m) if m > n else v


class ModelMatch:
    """Makes the robot's impedance settle as the training spring did, from outside the controller.

    In the simulator a chunk's flange settles at its target plus the contact wrench over the spring: p = p_cmd + F/k,
    R = exp(M/k_rot) R_cmd (F, M about the flange). The robot's settles there plus an offset its wrench estimate does
    not see (load-data and model errors, friction; 2026-11-03 under LBRServer: 3-5 mm and ~0.7 deg in free space,
    where the simulator has 0.07 mm). The policy, trained without it, then sees every step land millimetres from
    where its action put it. So each chunk's targets go out shifted by a correction c (a translation and a rotation
    about the flange, base frame), and after the chunk has settled c moves by `gain` times what is left between the
    settled flange and that spring law (tared wrench), at most `step` per chunk and `limit` in all. At its fixed
    point the robot settles as the simulator's spring would; its own impedance still carries the contact in between.

    Gain: with the robot at stiffness K_r a change of c moves the settled pose by K_r/k of it in contact, all of it in
    free space, so it converges for gain K_r/k < 2: fine near the training stiffness, not in position control
    (~200 kN/m there), hence the freeze above `freeze` (N, N m) and no matching in POSITION mode.

    approach(): the same at the start pose before the episode, where the hook is in free space and the whole miss is
    the offset: re-sent shifted by the whole miss until it lands within tolerance, so the start check passes and the
    episode's first chunk goes out with c already learnt."""

    def __init__(self, k=MATCH_K[0], k_rot=MATCH_K[1], gain=0.5, step=(3.0, 1.0), limit=(10.0, 4.0),
                 freeze=(15.0, 1.5)):
        self.k, self.k_rot, self.gain = k, k_rot, gain
        self.step, self.limit, self.freeze = step, limit, freeze
        self.c = np.zeros(6)  # mm (base), deg (rotation vector, base)

    def apply(self, path):
        """The chunk's flange poses (n, 4, 4) as sent: shifted by c."""
        R = Rotation.from_rotvec(np.deg2rad(self.c[3:])).as_matrix()
        return np.array([make_tf(R @ T[:3, :3], T[:3, 3] + self.c[:3] * 1e-3) for T in path])

    def update(self, T_cmd, T_meas, w_hook, T_fh):
        """After a chunk: T_cmd its target as the policy set it (not shifted), T_meas the settled flange, w_hook the
        tared contact wrench (hook frame, about its origin). Returns (residual mm, deg; frozen)."""
        T_bh = T_meas @ T_fh
        F = T_bh[:3, :3] @ w_hook[:3]
        M = T_bh[:3, :3] @ w_hook[3:] + np.cross(T_bh[:3, 3] - T_meas[:3, 3], F)  # about the flange
        r_p = (T_cmd[:3, 3] - T_meas[:3, 3]) * 1e3 + F / self.k * 1e3
        R_des = Rotation.from_rotvec(M / self.k_rot).as_matrix() @ T_cmd[:3, :3]
        r_r = np.degrees(Rotation.from_matrix(R_des @ T_meas[:3, :3].T).as_rotvec())
        frozen = bool(np.linalg.norm(F) > self.freeze[0] or np.linalg.norm(M) > self.freeze[1])
        if not frozen:
            self.c[:3] = clip_norm(self.c[:3] + clip_norm(self.gain * r_p, self.step[0]), self.limit[0])
            self.c[3:] = clip_norm(self.c[3:] + clip_norm(self.gain * r_r, self.step[1]), self.limit[1])
        return np.concatenate([r_p, r_r]), frozen

    def approach(self, io, T, speed=None, tol=(0.5, 0.2), resends=3):
        """The flange (just sent to T unshifted, in free space) re-sent to T shifted by its whole miss until within tol
        (mm, deg) or `resends` times, c (restarted at zero) within `limit`. Returns each landing's miss
        [(mm, deg), ...], the last the final."""
        self.c[:] = 0.0
        misses = []
        for k in range(resends + 1):
            T_meas = io.flange()
            dp = (T[:3, 3] - T_meas[:3, 3]) * 1e3
            dr = np.degrees(Rotation.from_matrix(T[:3, :3] @ T_meas[:3, :3].T).as_rotvec())
            misses.append((float(np.linalg.norm(dp)), float(np.linalg.norm(dr))))
            if (misses[-1][0] <= tol[0] and misses[-1][1] <= tol[1]) or k == resends:
                break
            self.c[:3] = clip_norm(self.c[:3] + dp, self.limit[0])
            self.c[3:] = clip_norm(self.c[3:] + dr, self.limit[1])
            io.move_to(self.apply([T])[0], speed)
        return misses


def corr_array(steps):
    """The steps' ModelMatch corrections (n, 6; NaN where none was applied), for the episode files."""
    return np.array([s.get("corr", np.full(6, np.nan)) for s in steps]).reshape(-1, 6)


def model_match(args, log=print):
    """A ModelMatch for an episode if --model-match, else None; never against a stiff POSITION-mode controller."""
    if not getattr(args, "model_match", False):
        return None
    if getattr(args, "backend", "fri") == "fri" and getattr(args, "control_mode", "") == "POSITION":
        log("--model-match off: LBRServer in POSITION mode is far stiffer than the spring it would match")
        return None
    return ModelMatch()


def hook_wrench_from_flange(w, T_fh):
    """Wrenches (..., 6) in the flange frame with torque about the flange origin -> hook frame, about its origin."""
    R, p = T_fh[:3, :3], T_fh[:3, 3]
    f = w[..., :3]
    tau = w[..., 3:] - np.cross(p, f)  # tau_B = tau_A + (r_A - r_B) x f, r_A = 0, r_B = p
    return np.concatenate([f @ R, tau @ R], axis=-1)


def linking(a, loop):
    """Gauss linking integral of open polylines a (..., n, 3) with the closed loop (m, 3): hook_linking.linking,
    copied because that module needs trimesh and numba, which the robot's env lacks."""
    b = np.vstack([loop, loop[:1]])
    p1, p2 = a[..., :-1, None, :], a[..., 1:, None, :]
    p3, p4 = b[:-1], b[1:]
    r13, r14, r23, r24 = p3 - p1, p4 - p1, p3 - p2, p4 - p2

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

    n1, n2, n3, n4 = unit(np.cross(r13, r14)), unit(np.cross(r14, r24)), unit(np.cross(r24, r23)), unit(np.cross(r23, r13))
    omega = sum(np.arcsin(np.clip(np.sum(x * y, -1), -1, 1)) for x, y in ((n1, n2), (n2, n3), (n3, n4), (n4, n1)))
    sign = np.sign(np.sum(np.cross(p4 - p3, p2 - p1) * r13, -1))
    return (omega * sign).sum((-1, -2)) / (4 * np.pi)


# ---------------------------------------------------------------- policy
class Policy:
    """The exported actor (export): numpy only. Also carries the training settings the loop needs."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.path = str(path)
        self.mean, self.var, self.clip = z["norm_mean"], z["norm_var"], float(z["norm_clip"])
        self.layers = [(z[f"W{k}"], z[f"b{k}"]) for k in range(int(z["n_layers"]))]
        self.max_delta = z["max_delta"]
        self.wrench_obs, self.wrench_scale, self.unit_floor = str(z["wrench_obs"]), z["wrench_obs_scale"], z["wrench_unit_floor"]
        self.bounds_mm = z["bounds_mm"]
        self.start_pos_mm, self.start_quat = z["start_pos_mm"], z["start_quat_wxyz"]
        self.ref_pos_mm, self.ref_quat = z["ref_pos_mm"], z["ref_quat_wxyz"]  # the reference assembly path, eyelet frame
        self.nominal_perturb, self.goal_error = z["nominal_perturb"], z["goal_error"]
        self.seat_mm, self.success_link = float(z["seat_mm"]), float(z["success_link"])
        self.link_hook, self.link_loop = z["link_hook"], z["link_loop"]
        self.checkpoint, self.trained = str(z["checkpoint"]), json.loads(str(z["env_json"]))

    def wrench_features(self, w):
        if self.wrench_obs == "absolute":
            return w / self.wrench_scale
        f, t = w[:3], w[3:]
        return np.concatenate([f / max(np.linalg.norm(f), self.unit_floor[0]),
                               t / max(np.linalg.norm(t), self.unit_floor[1])])

    def features(self, T_bel_hook, w_hook, prev_action):
        return np.concatenate([T_bel_hook[:3, 3] * 1e3 / 50.0, T_bel_hook[:3, :2].T.reshape(6),
                               self.wrench_features(w_hook), prev_action])

    def act(self, x):
        h = np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip)
        for k, (W, b) in enumerate(self.layers):
            h = W @ h + b
            if k < len(self.layers) - 1:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0.0)))  # ELU
        return h

    def judge(self, T_true_hook):
        """Against the true eyelet: (seated, origin offset mm, rotation offset deg, linking number)."""
        p, R = T_true_hook[:3, 3] * 1e3, T_true_hook[:3, :3]
        link = float(linking((self.link_hook @ R.T + p)[None], self.link_loop)[0])
        seat = float(np.linalg.norm(p))
        return (seat < self.seat_mm and link > self.success_link, seat,
                float(np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec()))), link)


# ---------------------------------------------------------------- wrench
class WrenchModel:
    """Sunrise's flange-frame reading -> contact wrench on the robot (flange frame):
        sign * (reading - b - [mu g_F; pi x g_F] - tare),
    g_F gravity in the flange frame; b (6) a bias, mu an unmodelled load mass (kg; negative if Sunrise's load
    data overstate it), pi = mu c its first moment (c its centre, flange frame), all fitted by least squares from
    free-space readings (fit); tare a per-episode residual at the start."""

    def __init__(self, theta=None, sign=1.0):
        self.theta = np.zeros(10) if theta is None else np.asarray(theta, dtype=float)  # b_f, mu, b_tau, pi
        self.sign, self.tare, self.info = float(sign), np.zeros(6), {}
        # GRAVITY CORRECTION of the hook wrench (2026-12-09; fit_hook_gcorr.py): under impedance control the iiwa's
        # free-space reading drifts with orientation after the tare (~3.4 N median, p99 7 N on the v7 hook: 21 % of
        # the >= 6 N "contacts" of the Dec-9 runs were the hook in free space). Hook frame, relative to the tare pose:
        #   w_hook -= [g_h - g_h0, 1] @ gcorr,   g_h the unit gravity direction in the hook frame (g_h0 at the tare).
        self.gcorr, self.g0_F = None, None

    @staticmethod
    def gravity_dir_flange(R_bf):
        """Unit gravity direction (base -z) in the flange frame: (n, 3) for R_bf (n, 3, 3)."""
        return -np.asarray(R_bf)[..., 2, :]

    def hook_correction(self, R_bf, T_fh):
        """The gravity correction (n, 6) to subtract from hook-frame wrenches at flange orientations R_bf."""
        if self.gcorr is None:
            return 0.0
        if self.g0_F is None:                     # before the first tare: uncorrected (never stop the robot over it)
            if not self.info.get("_gcorr_warned"):
                print("WARNING: wrench gravity correction skipped: no tare pose yet", flush=True)
                self.info["_gcorr_warned"] = True
            return 0.0
        dg = (self.gravity_dir_flange(R_bf) - self.g0_F) @ T_fh[:3, :3]     # R_fh^T (g_F - g_F0), row vectors
        return np.c_[dg, np.ones(len(dg))] @ self.gcorr

    def load_gcorr(self, path):
        d = json.loads(Path(path).read_text())
        self.gcorr = np.asarray(d["A"], dtype=float).reshape(4, 6)
        self.info["gcorr"] = {k: d.get(k) for k in ("source", "fitted", "test_false_contacts", "test_free_F_median")}
        return d

    @staticmethod
    def design(R_bf):
        g = np.einsum("nji,j->ni", R_bf, GRAVITY)  # R^T g
        A = np.zeros((len(g), 6, 10))
        A[:, :3, :3] = np.eye(3)
        A[:, :3, 3] = g
        A[:, 3:, 4:7] = np.eye(3)
        A[:, 3:, 7:] = -np.array([[[0, -z, y], [z, 0, -x], [-y, x, 0]] for x, y, z in g])  # pi x g = -[g]x pi
        return A

    def predict(self, R_bf):
        return self.design(R_bf) @ self.theta

    def fit(self, R_bf, raw):
        """Least squares over readings raw (n, 6) at flange orientations R_bf (n, 3, 3); residual rms (N, N m)."""
        A = self.design(R_bf)
        self.theta = np.linalg.lstsq(A.reshape(-1, 10), raw.reshape(-1), rcond=None)[0]
        res = raw - A @ self.theta
        mu = self.theta[3]
        self.info = {"bias": self.theta[[0, 1, 2, 4, 5, 6]].tolist(), "load_kg": float(mu),
                     "load_centre_mm": (self.theta[7:] / mu * 1e3).tolist() if abs(mu) > 1e-3 else None,
                     "residual_rms": [float(np.sqrt((res[:, :3] ** 2).mean())), float(np.sqrt((res[:, 3:] ** 2).mean()))],
                     "orientations": len(raw)}
        return self.info["residual_rms"]

    def contact(self, raw, R_bf):
        return self.sign * (raw - self.predict(R_bf) - self.tare)

    def save(self, path):
        Path(path).write_text(json.dumps({"theta": self.theta.tolist(), "sign": self.sign, **self.info}, indent=2))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        wm = cls(d["theta"], d.get("sign", 1.0))
        wm.info = {k: v for k, v in d.items() if k not in ("theta", "sign")}
        return wm


def hook_wrenches(samples, wm, T_fh):
    """Contact wrenches on the hook (n, 6; hook frame, about its origin) of a chunk's samples."""
    if not len(samples["t"]):
        return np.zeros((0, 6))
    w = hook_wrench_from_flange(wm.contact(samples["raw"], samples["T"][:, :3, :3]), T_fh)
    return w - wm.hook_correction(samples["T"][:, :3, :3], T_fh) if wm.gcorr is not None else w


def tail_median(samples, w):
    if not len(w):
        return None
    return np.median(w[samples["t"] >= samples["t"][-1] - TAIL_S + 1e-9], axis=0)


def filtered_peaks(w, window=GUARD_WINDOW):
    """Largest force and torque (N, N m) of wrenches (n, 6) after a running median over window samples: impacts
    while the arm moves spike for a sample or two (and the iiwa's estimate is noisy in motion); pushing lasts."""
    if not len(w):
        return 0.0, 0.0
    out = []
    for x in (np.linalg.norm(w[:, :3], axis=1), np.linalg.norm(w[:, 3:], axis=1)):
        out.append(float(np.median(np.lib.stride_tricks.sliding_window_view(x, window), axis=1).max()
                         if len(x) >= window else np.median(x)))
    return tuple(out)


# ---------------------------------------------------------------- robot interfaces
class RobotFault(RuntimeError):
    pass


class SingularityAhead(RobotFault):
    """A planned path would bring the arm near a singularity (kuka_hook_fri SING_DEG): refused before it moves."""


class TableCollision(RobotFault):
    """A commanded path that would bring the arm (any link or the hook) within the collision limit of the table the
    eyelet stands on, refused before anything moves. run_episode ends the episode with 'skipped: ...'."""


class SunriseIO:
    """KukaRobot (sunrise-wrapper-abhay) with matrices in and out. Samples: t (n,) s, T (n, 4, 4) flange poses,
    raw (n, 6) flange-frame wrench readings, recorded by ROS2ClientV2 while a spline runs. live: a
    kuka_hook_live.LiveView that every reading is also streamed to (kuka_hook_newton_view.py), or None."""

    def __init__(self, robot, speed, live=None):
        from kuka_sunrise.kuka_motion import to_matrix
        from kuka_sunrise.common import SunriseMessages
        self.robot, self.speed, self.to_matrix, self.msg = robot, speed, to_matrix, SunriseMessages
        self.q_lo, self.q_hi = -np.deg2rad(IIWA14_LIMITS_DEG), np.deg2rad(IIWA14_LIMITS_DEG)
        self.speed_sent, self.live = None, live

    def flange(self):
        # dims=6: get_flange_pose(dims=7) hands Sunrise's radians to a converter that expects degrees
        T = self.to_matrix(self.robot.get_flange_pose(dims=6, degrees=True), degrees=True)[0]
        if self.live is not None:
            self.live.flange(T)
        return T

    def joints(self):
        q = np.asarray(self.robot.get_joint_positions(), dtype=float).reshape(-1)[:7]
        if self.live is not None:
            self.live.joints(q)
        return q

    def set_speed(self, speed):
        if speed != self.speed_sent:
            si = self.robot.sunrise_interface
            si.send_string(self.msg.change_joint_rel_vel)
            si.receive_string()
            si.send_string(str(speed))
            si.receive_string()
            self.speed_sent = speed

    def move_path(self, path, speed=None):
        self.set_speed(speed or self.speed)
        q = np.array([np.concatenate([T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()]) for T in path])  # xyzw
        self.robot.execute_cartesian_trajectory(q, moving_frame="flange", reference_frame="base")
        self.T_cmd = np.array(path[-1])
        pose, raw, t = self.robot.sunrise_interface.receive_observations_sunrise_raw()  # mm, deg (A, B, C)
        T = np.array([kuka_tf(p[:3] * 1e-3, p[3:]) for p in pose]).reshape(-1, 4, 4)
        t = np.asarray(t, dtype=float) * 1e-3
        if self.live is not None:
            self.live.path(t, T)
        return {"t": t, "T": T, "raw": np.asarray(raw, dtype=float).reshape(-1, 6)}

    def move_to(self, T_bf, speed):
        """LIN to a flange pose (approach and stations; not policy chunks)."""
        self.set_speed(speed)
        self.robot.move_cartesian(T_bf, interpolation="LIN")
        self.robot.reset_trajectory_continuity()
        self.T_cmd = np.array(T_bf)

    def sample_static(self):
        """Readings at the current pose: Sunrise records only while moving, so dither 0.5 mm up and back to the
        last commanded pose (not the measured one: under a static tracking offset that would move the set point)."""
        T = self.T_cmd if getattr(self, "T_cmd", None) is not None else self.flange()
        up = T.copy()
        up[2, 3] += 5e-4
        return self.move_path([up, T], speed=0.05)

    def close(self):
        self.robot.sunrise_interface.send_string(self.msg.close_connection)
        self.robot.sunrise_interface.close()


class SimIO:
    """kuka_hook_sim.KukaCell behind SunriseIO's interface. A chunk streams its flange waypoints, at the cell's
    impedance tool centre point, with a minimum-jerk profile over chunk_s, then holds settle_s (Sunrise's motion
    end, the client's 0.2 s and the round trips); samples every SAMPLE_DT while the chunk runs, not while it
    holds, as ROS2ClientV2 records. The reading: sign * (true contact wrench on the robot at the flange, as the
    iiwa estimates it from joint torques) + an unmodelled load (mass kg, centre mm in the flange frame) + bias +
    white noise. ref: the wrench kuka_hook_sim's own policy interface computes (hook frame), for the parity check."""

    def __init__(self, cell, chunk_s=0.6, settle_s=0.4, sign=1.0, load=(0.0, 0.0, 0.0, 0.0), bias=np.zeros(6),
                 noise=(0.0, 0.0), seed=0):
        import mujoco
        self.mujoco, self.cell = mujoco, cell
        self.chunk_ticks, self.settle_ticks = round(chunk_s / 1e-3), round(settle_s / 1e-3)
        self.sign, self.bias = sign, np.asarray(bias, dtype=float)
        self.load_kg, self.load_c = load[0], np.asarray(load[1:], dtype=float) * 1e-3
        self.noise = np.repeat(np.asarray(noise, dtype=float), 3)
        self.rng = np.random.default_rng(seed)
        self.T_flange_tcp = cell.T_flange_hook @ cell.T_hook_tcp
        self.q_lo, self.q_hi = cell.q_lo, cell.q_hi
        self.t, self.gripper_contact = 0.0, False  # gripper_contact: sim-only diagnosis, set by reading()
        self.clear, self.min_table_mm = None, np.inf  # a Clearance: the arm's lowest clearance, every SAMPLE_DT

    def flange(self):
        return self.cell.flange_tf()

    def joints(self):
        return self.cell.d.qpos.copy()

    def reading(self):
        cell = self.cell
        T = cell.flange_tf()
        w, _ = cell.contact_wrench_flange()  # base frame, torque about the flange
        R = T[:3, :3]
        g = R.T @ GRAVITY * self.load_kg
        raw = (self.sign * np.concatenate([R.T @ w[:3], R.T @ w[3:]]) + np.concatenate([g, np.cross(self.load_c, g)])
               + self.bias + self.rng.normal(0.0, 1.0, 6) * self.noise)
        self.gripper_contact |= any(cell.m.geom(g).name.startswith("gripper") for k in range(cell.d.ncon)
                                    for g in (cell.d.contact[k].geom1, cell.d.contact[k].geom2))
        return T, raw, cell.hook_wrench()[0]

    def tick(self, T_d, v_d, out):
        self.cell.sim_step(T_d, v_d)
        self.t += 1e-3
        margin = np.minimum(self.cell.d.qpos - self.q_lo, self.q_hi - self.cell.d.qpos)
        if margin.min() < np.deg2rad(1.0):  # kuka_hook_sim's LIMIT_FAULT: Sunrise stops the robot
            raise RobotFault(f"joint limit A{int(np.argmin(margin)) + 1}")
        if round(self.t / 1e-3) % round(SAMPLE_DT / 1e-3):
            return
        if self.clear is not None:
            self.min_table_mm = min(self.min_table_mm, self.clear(self.cell.d.qpos[:7]))
        if out is not None:
            T, raw, ref = self.reading()
            out["t"].append(self.t), out["T"].append(T), out["raw"].append(raw), out["ref"].append(ref)

    @staticmethod
    def pack(out):
        return {"t": np.array(out["t"]).reshape(-1), "T": np.array(out["T"]).reshape(-1, 4, 4),
                "raw": np.array(out["raw"]).reshape(-1, 6), "ref": np.array(out["ref"]).reshape(-1, 6)}

    def move_path(self, path, speed=None):
        pts = [self.cell.site_tf(self.cell.tcp)] + [T @ self.T_flange_tcp for T in path]
        out = {"t": [], "T": [], "raw": [], "ref": []}
        T_prev = pts[0]
        for k in range(1, self.chunk_ticks + 1):
            tau = k / self.chunk_ticks
            s = tau ** 3 * (10 - 15 * tau + 6 * tau ** 2) * (len(pts) - 1)
            i = min(int(s), len(pts) - 2)
            T_d = interp_tf(pts[i], pts[i + 1], s - i)
            self.tick(T_d, twist(T_prev, T_d) / 1e-3, out)
            T_prev = T_d
        for _ in range(self.settle_ticks):
            self.tick(T_prev, np.zeros(6), None)
        return self.pack(out)

    def move_to(self, T_bf, speed=None):
        """Placed by inverse kinematics (free-space stations only), then settled."""
        cell, m = self.cell, self.mujoco
        q = cell.ik(T_bf, cell.d.qpos.copy())
        cell.d.qpos[:], cell.d.qvel[:] = q, 0.0
        m.mj_forward(cell.m, cell.d)
        cell.q_post = q.copy()
        T = cell.site_tf(cell.tcp)
        for _ in range(200):
            self.tick(T, np.zeros(6), None)

    def sample_static(self):
        T = self.cell.site_tf(self.cell.tcp)
        out = {"t": [], "T": [], "raw": [], "ref": []}
        for _ in range(300):
            self.tick(T, np.zeros(6), out)
        return self.pack(out)


def iiwa14_fk(q):
    """Flange pose of an iiwa 14 at joint angles q (rad): A1, A3, A5, A7 about z, A2, A4, A6 about y, links 0.36,
    0.42, 0.40, 0.126 m; for FakeSunrise only (not Sunrise's model, signs not checked against it)."""
    rz = lambda a: make_tf(Rotation.from_euler("z", a).as_matrix(), np.zeros(3))  # noqa: E731
    ry = lambda a: make_tf(Rotation.from_euler("y", a).as_matrix(), np.zeros(3))  # noqa: E731
    tz = lambda d: make_tf(np.eye(3), [0.0, 0.0, d])  # noqa: E731
    return (rz(q[0]) @ tz(0.36) @ ry(q[1]) @ rz(q[2]) @ tz(0.42) @ ry(-q[3]) @ rz(q[4]) @ tz(0.40) @ ry(q[5])
            @ rz(q[6]) @ tz(0.126))


class FakeSunrise:
    """Stands in for the ROS2ClientV2 app (robot --fake-sunrise): connects to the wrapper's server and answers its
    messages as KukaRobot expects them (the protocol as read from sunrise_interface.py's side), on a kinematic
    robot: a motion puts the flange at its last pose and records 10 ms samples along the way: noise plus, if
    load_error (kg, centre mm in the flange frame) or bias (6) are given, the reading an unmodelled load gives.
    Joint moves (move_to_joint_pose) use iiwa14_fk when started from joints q0. For rehearsing flows and wire
    formats, not physics."""

    def __init__(self, port, T_flange=None, noise=(0.05, 0.002), offset_mm=(0.0, 0.0, 0.0), q0=None,
                 load_error=(0.0, 0.0, 0.0, 0.0), bias=np.zeros(6)):
        import socket
        import threading
        self.q = np.deg2rad([0.0, 30.0, 0.0, -60.0, 0.0, 60.0, 0.0]) if q0 is None else np.asarray(q0, dtype=float)
        self.fk = q0 is not None
        self.port, self.noise = port, np.repeat(noise, 3)
        self.T = iiwa14_fk(self.q) if self.fk else T_flange.copy()
        self.offset = np.asarray(offset_mm, dtype=float) * 1e-3  # every motion ends this far off (base frame)
        self.load_kg, self.load_c = load_error[0], np.asarray(load_error[1:], dtype=float) * 1e-3
        self.bias = np.asarray(bias, dtype=float)
        self.rng, self.obs, self.sock = np.random.default_rng(0), [], socket.socket()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def send(self, s):
        self.sock.sendall((s + "\r\n").encode())

    def recv(self):
        data = b""
        while not data.endswith(b"\n"):
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError
            data += chunk
        return data.decode().strip()

    def get_array(self):
        self.send("s")
        rows = int(self.recv())
        out = []
        for _ in range(rows):
            self.send("s")
            out.append([float(v) for v in self.recv().split(",")])
        return np.array(out)

    def send_array(self, a):
        a = np.atleast_2d(a)
        self.send(str(len(a)))
        if self.recv() != "s" or not a.size:
            return
        self.send(str(a.shape[1]))
        self.recv()
        self.sock.sendall(("\r\n".join(f"{v:.9g}" for v in a.reshape(-1)) + "\r\neof\r\n").encode())
        self.recv()

    @staticmethod
    def wire(T):  # x, y, z m; A, B, C rad
        return np.concatenate([T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_euler("ZYX")])

    def move(self, poses):
        pts, self.obs = [self.T] + [kuka_tf(p[:3], np.degrees(p[3:])) for p in poses], []
        for i in range(len(pts) - 1):
            for u in np.linspace(0, 1, 20)[1:]:
                T = interp_tf(pts[i], pts[i + 1], u)
                g = T[:3, :3].T @ GRAVITY * self.load_kg
                w = np.concatenate([g, np.cross(self.load_c, g)]) + self.bias + self.rng.normal(0, 1, 6) * self.noise
                self.obs.append(np.concatenate([[time.time() * 1e3 + len(self.obs) * 10], self.wire(T), w]))
        self.T = pts[-1].copy()
        self.T[:3, 3] += self.offset

    def run(self):
        for _ in range(100):
            try:
                self.sock.connect(("127.0.0.1", self.port))
                break
            except OSError:
                time.sleep(0.1)
        self.recv()  # "Okay"
        self.send("Establish_Communication")
        while True:
            try:
                cmd = self.recv()
            except (ConnectionError, OSError):
                return
            if cmd == "close_connection":
                return
            if cmd in ("change_ctrl_mode", "change_joint_rel_vel", "change_obs_time"):
                self.send("s")
                self.recv()
                self.send("Done")
            elif cmd == "set_impedance_values":
                self.get_array()
                self.send("Done")
            elif cmd == "get_fk":
                self.send_array(self.wire(self.T))
                self.send("Done")
            elif cmd == "send_joint_pos":
                self.send_array(self.q)
                self.send("Done")
            elif cmd == "move_to_joint_pose":
                self.q = self.get_array()[0]
                if self.fk:
                    self.T = iiwa14_fk(self.q)
                self.send("Done")
            elif cmd in ("move_lin", "move_ptp"):
                self.move(self.get_array())
                self.send("Done")
            elif cmd == "execute_cartesian_spline":
                poses = self.get_array()
                self.send("Done")
                self.recv()  # partial-insertion choice
                self.move(poses)
                self.send("Done")
            elif cmd == "recv_obs":
                self.send_array(np.array(self.obs).reshape(-1, 13))
                self.send("Done")


# ---------------------------------------------------------------- the loop
class Guard:
    def __init__(self, bounds_mm, q_lo, q_hi, joint_margin_deg=JOINT_MARGIN_DEG, force_n=FORCE_LIMIT_N,
                 torque_nm=TORQUE_LIMIT_NM):
        self.bounds, self.q_lo, self.q_hi = bounds_mm, q_lo, q_hi
        self.margin, self.force, self.torque = np.deg2rad(joint_margin_deg), force_n, torque_nm

    def joints(self, q):
        margin = np.minimum(q - self.q_lo, self.q_hi - q)
        return f"guard: joint A{int(np.argmin(margin)) + 1} near its limit" if margin.min() < self.margin else None

    def target(self, T_bel_hook):
        p = T_bel_hook[:3, 3] * 1e3
        return "guard: target out of bounds" if np.any((p < self.bounds[:, 0]) | (p > self.bounds[:, 1])) else None

    def wrench(self, w_hook):
        f, t = filtered_peaks(w_hook)
        if f > self.force:
            return f"guard: force {f:.1f} N"
        return f"guard: torque {t:.2f} N m" if t > self.torque else None


def arm_points(m):
    """The iiwa's shape for Clearance from kuka_hook_sim's model (Menagerie's visual meshes): per link, the convex
    hull of its meshes in the link frame and the link's fixed placement on its parent (every joint turns about the
    link's z); the flange in link7; the hook's mesh in the hook frame."""
    import mujoco
    from scipy.spatial import ConvexHull
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    def mesh_points(body, name=None):
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != body or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or (name and m.geom(g).name != name):
                continue
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            pts.append(v @ Rotation.from_quat(m.geom_quat[g], scalar_first=True).as_matrix().T + m.geom_pos[g])
        pts = np.concatenate(pts)
        return pts[ConvexHull(pts).vertices]

    def placement(pos, quat):
        return make_tf(Rotation.from_quat(quat, scalar_first=True).as_matrix(), pos)

    root = m.body_parentid[m.body("link1").id]
    out = {"T_base_root": make_tf(d.xmat[root].reshape(3, 3), d.xpos[root]),
           "T_link7_flange": placement(m.site("flange").pos, m.site("flange").quat),
           "hook": mesh_points(m.body("hook").id, "hook")}
    for k in range(1, 8):
        b = m.body(f"link{k}")
        out[f"T{k}"], out[f"p{k}"] = placement(b.pos, b.quat), mesh_points(b.id)
    return out


class Clearance:
    """Height (mm) of the arm's lowest point above the table at base z = table_mm, from arm_points (a dict, or the
    npz `arm-points` writes). At joints q: every link and the hook, exact. A planned flange pose T_bf: links 5-7 and
    the hook carried rigidly with the flange from where q has them (A6 and A7 taken unchanged over a chunk)."""

    def __init__(self, points, T_fh, table_mm):
        z = dict(np.load(points)) if isinstance(points, (str, Path)) else points
        self.T_root, self.T7f = z["T_base_root"], z["T_link7_flange"]
        self.T, self.p = [z[f"T{k}"] for k in range(1, 8)], [z[f"p{k}"] for k in range(1, 8)]
        self.hook_f = z["hook"] @ T_fh[:3, :3].T + T_fh[:3, 3]  # flange frame
        self.table = table_mm * 1e-3

    def links(self, q):
        Ts, T = [], self.T_root
        for k in range(7):
            T = T @ self.T[k] @ make_tf(Rotation.from_euler("z", q[k]).as_matrix(), np.zeros(3))
            Ts.append(T)
        return Ts, T @ self.T7f

    def __call__(self, q, T_bf=None):
        Ts, T_f = self.links(q)
        if T_bf is None:
            pairs = list(zip(Ts, self.p)) + [(T_f, self.hook_f)]
        else:
            M = T_bf @ inv_tf(T_f)
            pairs = [(M @ Ts[k], self.p[k]) for k in (4, 5, 6)] + [(T_bf, self.hook_f)]
        return 1e3 * (min(float((p @ T[2, :3] + T[2, 3]).min()) for T, p in pairs) - self.table)


def sent_joints(io, q0, poses, match=None):
    """The joints the robot will run through flange poses `poses` from joints q0 (table_limit's FIX A): the poses as
    SENT (ModelMatch's shift), solved by the IO's ArmPlanner (the arm angle it steers, timed over the chunk) or else
    its IK from q0; None when the IO has neither or a pose has no IK (table_limit then falls back to its
    approximation, and the move itself reports the missing IK as before)."""
    sent = np.asarray(poses) if match is None else match.apply(np.asarray(poses))
    n, cs = len(sent), float(getattr(io, "chunk_s", 0.6))
    pl = getattr(io, "planner", None)
    if pl is not None:
        qs = pl.path(np.asarray(q0, dtype=float), list(sent), [cs * (k + 1) / n for k in range(n)])
    elif callable(getattr(io, "ik", None)):
        qs, qq = [], np.asarray(q0, dtype=float)
        for T in sent:
            qq = io.ik(T, qq)
            qs.append(qq)
            if qq is None:
                break
    else:
        return None
    return None if not qs or any(x is None for x in qs) else qs


def table_limit(clear, q, T_bf, T_base_bel, T_fh, a6, max_delta, margin_mm, project=False, iters=6, joints=None,
                floor_mm=None, bias_mm=0.0):
    """The action changed as little as needed for its chunk to keep the arm margin_mm above the table (no lower than
    it is now, if it already is lower). project: take away the part of the action that lowers the arm (minimum-norm
    steps along the clearance's gradient over the action); otherwise, or if that fails, shorten the rotation, by
    bisection, then the translation. (action, changed, the chunk's lowest clearance mm).

    joints (q, flange poses) -> the joint configurations the robot will actually run through those poses (the chunk
    as SENT: ModelMatch's shift applied, solved by the IO's ArmPlanner), or None: every decision is then made on the
    WHOLE ARM's clearance at those joints (FIX A, 2026-12-10). Without it, the clearance of each pose is approximated by
    the current joints with only the wrist links moved rigidly to it; on 2026-12-10 that predicted 3-7 mm too high on
    limited chunks (trial 4: 30 -> 25.1, 25 -> 17.6, 18 -> 14.4, 15 -> 12.2 mm) and the arm walked into the table.
    The cheap approximation still gives the projection's search direction.
    floor_mm / bias_mm (TABLE_BARRIER): the floor to keep in place of min(margin, now), plus the shortfall the chunks
    have shown (planned clearance minus realized)."""
    floor = (min(margin_mm, clear(q, T_bf)) if floor_mm is None else floor_mm) + bias_mm

    def low_fast(a):
        return min(clear(q, T) for T in action_path(T_bf, T_base_bel, T_fh, a, max_delta))

    def low(a):
        if joints is not None:
            qs = joints(q, action_path(T_bf, T_base_bel, T_fh, a, max_delta))
            if qs is not None:
                return min(clear(x) for x in qs)
        return low_fast(a)

    c = low(a6)
    if c >= floor:
        return a6, False, c
    if project:
        a = a6.copy()
        for _ in range(iters):
            h = np.where(a > 0, -0.05, 0.05)  # probe inwards: action_path clips at +-1
            cf = low_fast(a)  # the direction from the cheap model, every decision from the exact one
            g = np.array([(low_fast(a + h[i] * e) - cf) / h[i] for i, e in enumerate(np.eye(6))])
            if g @ g < 1e-6:
                break
            a = np.clip(a + (floor - c + 0.5) * g / (g @ g), -1, 1)
            c = low(a)
            if c >= floor:
                return a, True, c

    def search(f):
        lo, hi = 0.0, 1.0
        for _ in range(iters):
            lo, hi = ((lo + hi) / 2, hi) if f((lo + hi) / 2) >= floor else (lo, (lo + hi) / 2)
        return lo

    def scaled(sr, st):
        return np.concatenate([a6[:3] * st, a6[3:] * sr])

    sr, st = 0.0, 1.0
    if low(scaled(0.0, 1.0)) >= floor:
        sr = search(lambda v: low(scaled(v, 1.0)))
    else:
        st = search(lambda v: low(scaled(0.0, v)))
    return scaled(sr, st), True, low(scaled(sr, st))


def table_escape(clear, q, T_bf, T_base_bel, T_fh, max_delta, joints=None, h=0.3):
    """TABLE_BARRIER's fallback (2026-12-12 21:40, replaces the straight lift as the first choice): the action that raises
    the arm's predicted lowest point the most, judged on the joints the robot will run (joints: sent_joints, the
    ArmPlanner's elbow included) -- at hook pitches near 90 deg the low point is the wrist / elbow, which a straight
    lift does not raise (robot corners 6 and 28: lifted 6 mm a step while the clearance fell 29 -> 17 and 18 -> 11 mm).
    Candidates: the clearance's gradient over the 6-D action (finite differences, +-h), full and half step, the straight
    lift, and the lift plus the gradient's rotation; outside-the-envelope ones only if nothing else is left.
    Returns (action, its predicted lowest clearance mm)."""
    def low(a):
        pth = action_path(T_bf, T_base_bel, T_fh, a, max_delta)
        qs = joints(q, pth) if joints is not None else None
        return min(clear(x) for x in qs) if qs is not None else min(clear(q, T) for T in pth)

    T_bel_base = inv_tf(T_base_bel)
    c0 = low(np.zeros(6))
    g = np.array([(low(h * e) - low(-h * e)) / (2 * h) for e in np.eye(6)])
    lift = table_lift(T_bf, T_base_bel, max_delta)
    cands = [lift]
    if np.abs(g).max() > 1e-6:
        gd = g / np.abs(g).max()
        cands += [gd, 0.5 * gd, np.clip(np.r_[lift[:3], gd[3:]], -1, 1)]
    scored = []
    for a in cands:
        out = envelope_breach(T_bel_base @ action_path(T_bf, T_base_bel, T_fh, a, max_delta)[-1] @ T_fh) is not None
        scored.append((out, -low(a), tuple(a)))
    scored.sort()
    out, neg, a = scored[0]
    return np.array(a), -neg if -neg > c0 else c0


def table_lift(T_bf, T_base_bel, max_delta):
    """TABLE_BARRIER's fallback: the action (6, in [-1, 1]) that moves the hook straight up (base +z) as far as one step
    allows, without turning it."""
    up = inv_tf(T_base_bel)[:3, :3] @ np.array([0.0, 0.0, 1.0])  # base +z in the believed eyelet frame
    d = up / np.asarray(max_delta[:3], float)
    return np.r_[d / np.abs(d).max(), np.zeros(3)]


CABLE_IIWA14 = Path("/home/rp/abhay_ws/cable-assembly/cable_assembly/robot/kinematics/iiwa14.py")
PLAN_MARGIN_DEG = (30.0, 30.0, 30.0, 10.0, 30.0, 15.0, 45.0)  # ArmPlanner: the joint-limit margins it keeps (A1-A7)


def iiwa14_kinematics():
    """cable-assembly's analytic iiwa14 kinematics (numpy only; its tool0 is our flange), loaded by path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("cable_assembly_iiwa14", CABLE_IIWA14)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class ArmPlanner:
    """Joints for a flange path that use the iiwa's redundancy, the arm angle psi (the elbow's swing about the
    shoulder-wrist line), to keep the arm away from its joint limits, the wrist singularity (A6 = 0) and the table.
    cable-assembly's ik instead holds psi where it is, so a hook that keeps turning drives A7 into its limit or the
    wrist through A6 = 0 (a branch flip): 8 of the 2026-11-03 campaign failures, one of which made Sunrise end the FRI
    session. At their last poses another psi left A7 20-144 deg inside its limit (2.6 in the dropped one) and |A6|
    22-94 deg instead of 12-20 (A4's margin, 8-16 deg there, is the pose's: psi does not change it).

    The cost is zero while every joint is margin_deg inside its limit (per joint), |A6| > wrist_deg and the arm table_mm
    above the table, so in the usual episode psi stays put (cable-assembly's behaviour); below them it grows
    quadratically. The defaults sit just under what all 131 assembled real trials reached (joint margins A1-A7 151, 41,
    153, 9, 41, 17, 51 deg; |A6| 16 deg; table 28 mm): with 30 deg and 50 mm, psi swung 10-23 deg in every one of them,
    with no table gain. A4's margin is the pose's, which psi does not change. The wrist's 20 (not 15) keeps the two
    fastest runaways off A6 = 0; it touches the few successes that pass 16-20 deg.
    Every `every` poses (a window): if the window's end costs anything at the current psi, `grid` steps across
    +-s (s = psi_deg_s x the window's time) are scored at the window's middle and end, and the cheapest is ramped
    over the window (a strictly lower cost only; a grid, not a +-s gradient step, which stalled where A7 and A6 pull
    psi opposite ways and left two runaway trials in a branch flip). Each pose's joints: the solution at that psi
    nearest the last joints; none inside the limits: cable-assembly's ik, psi searched outward (the caller's jump
    check judges it)."""

    def __init__(self, clear=None, margin_deg=PLAN_MARGIN_DEG, wrist_deg=20.0, table_mm=25.0, psi_deg_s=30.0, every=20,
                 grid=9, active=True):
        self.K = iiwa14_kinematics()
        self.lim = np.deg2rad(IIWA14_LIMITS_DEG)
        self.limits = np.stack([-self.lim, self.lim], axis=1)
        self.clear, self.table_mm = clear, table_mm
        self.margin, self.wrist = np.deg2rad(np.broadcast_to(margin_deg, 7)), np.deg2rad(wrist_deg)
        self.rate, self.every, self.grid = np.deg2rad(psi_deg_s), every, grid
        self.active = active  # False: psi held (what cable-assembly's ik does), for comparisons

    def cost(self, q):
        c = float(np.sum(np.maximum(0.0, 1.0 - (self.lim - np.abs(q)) / self.margin) ** 2))
        c += max(0.0, 1.0 - abs(q[5]) / self.wrist) ** 2
        if self.clear is not None and self.table_mm:
            c += max(0.0, 1.0 - self.clear(q) / self.table_mm) ** 2
        return c

    def solve(self, T, psi, q_near):
        """The solution at arm angle psi nearest q_near (largest joint change) inside the limits, or None."""
        best, best_d = None, np.inf
        for q in self.K.ik_all(T, psi, q_near):
            if self.K.within(q, self.limits):
                d = float(np.abs(q - q_near).max())
                if d < best_d:
                    best, best_d = q, d
        return best

    def step(self, q, psi, poses, times, k):
        """psi's increment per pose over the window from pose k: 0 unless a grid psi there costs strictly less."""
        if not self.active:
            return 0.0
        n = len(poses)
        j = min(k + self.every, n) - 1
        m = (k + j) // 2

        def window_cost(p):
            qm = self.solve(poses[m], psi + (p - psi) * (m - k + 1) / (j - k + 1), q)
            qj = None if qm is None else self.solve(poses[j], p, qm)
            return None if qj is None else self.cost(qm) + self.cost(qj)

        c0 = window_cost(psi)
        if c0 is not None and c0 == 0.0:
            return 0.0
        s = self.rate * (times[j] - (times[k - 1] if k else 0.0))
        best = (np.inf if c0 is None else c0, psi)
        for p in psi + np.linspace(-s, s, self.grid):
            c = window_cost(p)
            if c is not None and c < best[0] - 1e-9:
                best = (c, p)
        return (best[1] - psi) / (j - k + 1)

    def path(self, q0, poses, times):
        """Joints for each flange pose in `poses` (times: s from q0's moment to each); None where there is no IK."""
        q = np.asarray(q0, dtype=float)
        psi = self.K.arm_angle(q)
        out, inc, n = [], 0.0, len(poses)
        for k, T in enumerate(poses):
            q_new = None
            if psi is not None:
                if k % self.every == 0:
                    inc = self.step(q, psi, poses, times, k)
                psi += inc
                q_new = self.solve(T, psi, q)
            if q_new is None:  # the arm straight (psi undefined), or nothing at this psi
                q_new = self.K.ik(T, q, self.limits)
                if q_new is None:
                    return out + [None] * (n - k)
                psi = self.K.arm_angle(q_new)
            out.append(q_new)
            q = q_new
        return out

    def headroom(self, q):
        """The arm's worst margin as a fraction of the band the cost starts in (< 1: inside it): each joint's distance
        to its limit over margin_deg, |A6| over wrist_deg, the table clearance over table_mm."""
        m = min(float(np.min((self.lim - np.abs(q)) / self.margin)), abs(float(q[5])) / self.wrist)
        if self.clear is not None and self.table_mm:
            m = min(m, self.clear(q) / self.table_mm)
        return m

    def self_motions(self, q0, T, step_deg=2.0, max_jump_deg=5.0):
        """Every arm angle reachable from q0 by turning the elbow alone, the flange held at T (its self-motion), each
        way until the joint limits or a jump between neighbours (a branch change): [(psi, q, path from q0 to q)]."""
        psi0 = self.K.arm_angle(np.asarray(q0, dtype=float))
        out = [(psi0, np.asarray(q0, dtype=float), [])]
        if psi0 is None:
            return out
        for sgn in (1.0, -1.0):
            q, path = np.asarray(q0, dtype=float), []
            for k in range(1, int(180.0 / step_deg)):
                psi = psi0 + sgn * np.deg2rad(step_deg) * k
                qn = self.solve(T, psi, q)
                if qn is None or np.abs(qn - q).max() > np.deg2rad(max_jump_deg):
                    break
                q, path = qn, path + [qn]
                out.append((psi, q, list(path)))
        return out

    def best_start(self, q0, T, ahead):
        """The self-motion of q0 at flange pose T whose joints keep the most margin there and along the flange poses
        `ahead` (the path expected next) with the arm angle held, as the approach lines hold it:
        (margin, psi, joint path from q0, margin at q0's own arm angle)."""
        best, own = None, None
        for psi, q, path in self.self_motions(q0, T):
            m, qq = self.headroom(q), q
            for Ta in ahead:
                qq = None if psi is None else self.solve(Ta, psi, qq)
                if qq is None:
                    m = -np.inf
                    break
                m = min(m, self.headroom(qq))
            if not path:
                own = m
            if best is None or m > best[0] + 1e-9:
                best = (m, psi, path)
        return best[0], best[1], best[2], own


def reconfigure(io, planner, T, ahead, log=print, deg_s=20.0):
    """Turn the elbow alone, the flange held at T (the free-space station above the start), to the arm angle that
    keeps the most joint and wrist margin over the path ahead (ArmPlanner.best_start); io.self_motion runs it. The
    arm angle each trial inherits is whatever the last reset left; the approach lines hold it (2026-11-04, +-15 mm in
    y: every start at A3 ~ -35 deg, and 8 / 9 trials then flipped the wrist through A6 ~ 0 or A7 into its limit)."""
    q0 = io.joints()
    m, psi, path, own = planner.best_start(q0, T, ahead)
    if not path:
        log(f"arm: elbow kept (margin {own:.2f} over the path ahead, the best of its self-motion)")
        return
    turn = np.degrees(planner.K.arm_angle(path[-1]) - planner.K.arm_angle(q0))
    log(f"arm: elbow turned {(turn + 180) % 360 - 180:+.0f} deg in place for margin {m:.2f} (was {own:.2f}) over the "
        f"path ahead; A1..A7 {np.round(np.degrees(path[-1])).astype(int).tolist()} deg")
    try:
        io.self_motion(np.array(path), deg_s)
    except RobotFault as e:  # refused before moving (limits, table, a jump): the trial goes on with the elbow as it is
        if hasattr(io, "commanding") and not io.commanding():
            raise
        log(f"arm: the self-motion was refused ({e}); the elbow stays")


def path_ahead(pol, T_base_bel, T_fh, T_from, T_start, n_line=5, every=10):
    """The flange poses the arm is expected to pass next: the approach line T_from -> T_start, then the policy's
    reference path (the hook's, in bel) from its point nearest the start on, every `every` waypoints."""
    line = [interp_tf(T_from, T_start, u) for u in np.linspace(0.0, 1.0, n_line)[1:]]
    H = [make_tf(Rotation.from_quat(q, scalar_first=True).as_matrix(), np.asarray(p) * 1e-3)
         for p, q in zip(pol.ref_pos_mm, pol.ref_quat)]
    p0 = (inv_tf(T_base_bel) @ T_start @ T_fh)[:3, 3] * 1e3
    i0 = int(np.argmin(np.linalg.norm(pol.ref_pos_mm - p0, axis=1)))
    T_hf = inv_tf(T_fh)
    return line + [T_base_bel @ H[i] @ T_hf for i in list(range(i0, len(H), every)) + [len(H) - 1]]


def tare(io, wm, limit=TARE_MAX):
    """Re-zero the reading at the start pose: ((residual force N, torque N m), accepted, its samples). Refused when
    the residual is above limit (contact at the start, or a stale load model) or there are no samples."""
    smp = io.sample_static()
    if not len(smp["t"]):
        return None, False, smp
    res = np.median(smp["raw"] - wm.predict(smp["T"][:, :3, :3]), axis=0)
    size = (float(np.linalg.norm(res[:3])), float(np.linalg.norm(res[3:])))
    if size[0] > limit[0] or size[1] > limit[1]:
        return size, False, smp
    wm.tare = res
    g = wm.gravity_dir_flange(smp["T"][:, :3, :3]).mean(0)
    wm.g0_F = g / np.linalg.norm(g)                       # the tare pose's gravity direction (gravity correction)
    return size, True, smp


# THE POLICY'S TRAINING ENVELOPE (set by a caller, e.g. kuka_hook_campaign --policy-envelope): {"lo", "hi", "margin"}
# per axis (x, y, z mm, rotation vector deg) of the hook in the belief frame, from the policy's own sim rollouts. A
# step whose target leaves lo - margin .. hi + margin is not run; the last action is undone instead (the arm back to
# where that step started) and the policy acts again; ENVELOPE_UNDO_MAX in a row (3 clean steps reset the count) end
# the episode ("guard: outside the policy's training envelope"). 2026-12-09: a robot trial rolled the hook to -42 deg
# (sim: -23 .. 14) and wound A4 to its limit.
ENVELOPE = None
ENVELOPE_UNDO_MAX = 3


def load_envelope(path):
    import json as _json
    d = _json.loads(Path(path).read_text())
    lo, hi, m = (np.asarray(d[k], float) for k in ("lo", "hi", "margin"))
    return {"lo": lo - m, "hi": hi + m, "axes": d.get("axes", ["x", "y", "z", "rx", "ry", "rz"]), "path": str(path)}


def envelope_breach(T_bel_hook):
    """The first axis of the hook pose (belief frame) outside ENVELOPE, as text, or None."""
    if ENVELOPE is None:
        return None
    v = np.r_[T_bel_hook[:3, 3] * 1e3, Rotation.from_matrix(T_bel_hook[:3, :3]).as_rotvec(degrees=True)]
    bad = np.flatnonzero((v < ENVELOPE["lo"]) | (v > ENVELOPE["hi"]))
    if not len(bad):
        return None
    i = int(bad[0])
    return f"{ENVELOPE['axes'][i]} {v[i]:.1f} (allowed {ENVELOPE['lo'][i]:.1f} .. {ENVELOPE['hi'][i]:.1f})"


def run_episode(pol, io, T_fh, T_base_bel, wm, guard, max_steps, first_samples, confirm=None, log=None,
                table=None, match=None, update=None, deadline=None, clock=time.time):
    """The policy loop (module docstring). table: (Clearance, "clamp" | "stop", margin mm), TABLE_MARGIN_MM comment.
    match: a ModelMatch, its correction on every chunk sent (recorded per step as "corr"), or None.
    update: called before every step but the first with (step, the chunk samples so far); a pose it returns becomes
    the belief from that step on (kuka_hook_smc's re-estimates). Each step records its belief ("T_base_bel").
    deadline: no step starts once clock() passes it (end "timeout": the trial's time limit).
    Returns (end reason, per-step records, all chunk samples)."""
    T_bel_base = inv_tf(T_base_bel)
    w = tail_median(first_samples, hook_wrenches(first_samples, wm, T_fh))
    w_hook = np.zeros(6) if w is None else w
    prev, steps, chunks, end = np.zeros(6), [], [], "max steps"
    env_undos = env_clean = 0  # the training-envelope guard's undos in a row / clean steps since the last
    tb_bias, tb_end = 0.0, None  # TABLE_BARRIER: the learned shortfall (mm), the last chunk's planned end clearance
    for k in range(max_steps):
        if deadline is not None and clock() >= deadline:
            end = "timeout"
            break
        if update is not None and k:
            T_new = update(k, chunks)
            if T_new is not None:
                T_base_bel, T_bel_base = T_new, inv_tf(T_new)
        T_bf, q = io.flange(), io.joints()
        T_bel_hook = T_bel_base @ T_bf @ T_fh
        x = pol.features(T_bel_hook, w_hook, prev)
        a = pol.act(x)
        rec = {"step": k, "T_bf": T_bf, "q": q, "x": x, "action": a, "w_hook": w_hook.copy(), "wall": time.time(),
               "T_base_bel": T_base_bel}
        steps.append(rec)
        reason = guard.joints(q)
        if reason:
            end = reason
            break
        if a[6] > 0:
            end = "declared done"
            break
        a6 = np.clip(a[:6], -1, 1)
        if table is not None and TABLE_BARRIER is not None:
            clear, mode, margin = table
            a_policy = a6
            jf = lambda q0, poses: sent_joints(io, q0, poses, match)  # noqa: E731
            now = clear(q)
            if tb_end is not None:  # the last chunk's planned end clearance against where the arm really is
                tb_bias = max(0.0, (1 - TABLE_BARRIER["ema"]) * tb_bias + TABLE_BARRIER["ema"] * (tb_end - now))
            floor_b = margin if now >= margin else now + TABLE_BARRIER["recover"] * (margin - now)
            a6, changed, low = table_limit(clear, q, T_bf, T_base_bel, T_fh, a6, pol.max_delta, margin, mode == "project",
                                           joints=jf, floor_mm=floor_b, bias_mm=tb_bias)
            lifted = False
            if TABLE_BARRIER["lift"] and (low - tb_bias < floor_b or low - tb_bias < TABLE_BARRIER["hard_mm"] + 2.0):
                if TABLE_BARRIER.get("escape", True):
                    a6, _ = table_escape(clear, q, T_bf, T_base_bel, T_fh, pol.max_delta, joints=jf)
                else:
                    a6 = table_lift(T_bf, T_base_bel, pol.max_delta)
                changed, lifted = True, True
            pth = action_path(T_bf, T_base_bel, T_fh, a6, pol.max_delta)
            qs = jf(q, pth)
            low = min(clear(x) for x in qs) if qs is not None else min(clear(q, T) for T in pth)
            tb_end = clear(qs[-1]) if qs is not None else clear(q, pth[-1])
            rec.update(table_mm=low, table_changed=changed, table_floor=floor_b, table_bias=tb_bias, table_lift=lifted)
            if mode == "stop" and changed:
                end = f"guard: table clearance {low:.0f} mm"
                break
        elif table is not None:
            clear, mode, margin = table
            a_policy = a6
            a6, changed, low = table_limit(clear, q, T_bf, T_base_bel, T_fh, a6, pol.max_delta, margin, mode == "project",
                                           joints=lambda q0, poses: sent_joints(io, q0, poses, match))
            rec.update(table_mm=low, table_changed=changed)
            if mode == "stop" and changed:
                end = f"guard: table clearance {low:.0f} mm"
                break
        path = action_path(T_bf, T_base_bel, T_fh, a6, pol.max_delta)
        reason = guard.target(T_bel_base @ path[-1] @ T_fh)
        if reason:
            end = reason
            break
        breach = envelope_breach(T_bel_base @ path[-1] @ T_fh)
        if breach is not None:  # outside the states the policy was trained in: undo the last action instead
            env_undos += 1
            env_clean = 0
            rec["envelope"] = breach
            if log:
                log(f"step {k:3d}  ENVELOPE: the action would take the hook to {breach}: refused; undoing the last "
                    f"action ({env_undos} / {ENVELOPE_UNDO_MAX})")
            back = next((s_["T_bf"] for s_ in steps[-2::-1] if "n_samples" in s_), None)
            if env_undos > ENVELOPE_UNDO_MAX or back is None:
                end = f"guard: outside the policy's training envelope ({breach})"
                break
            try:
                smp = io.move_path([back])
            except RobotFault as e:
                end = f"robot fault: {e}"
                break
            wh = hook_wrenches(smp, wm, T_fh)
            chunks.append({**smp, "w_hook": wh, "step": np.full(len(smp["t"]), k)})
            rec.update(n_samples=len(wh), undo=True)
            w = tail_median(smp, wh)
            if w is not None:
                w_hook = w
            prev = np.zeros(6)
            continue
        env_clean += 1
        if env_clean >= 3:
            env_undos = 0
        if confirm is not None and not confirm(k, a6 * pol.max_delta, T_bel_hook, w_hook):
            end = "operator abort"
            break
        if match is not None:
            rec["corr"] = match.c.copy()
        try:
            smp = io.move_path(path if match is None else match.apply(path))
        except TableCollision as e:
            end = f"skipped: {e}"
            break
        except RobotFault as e:
            end = f"robot fault: {e}"
            break
        wh = hook_wrenches(smp, wm, T_fh)
        chunks.append({**smp, "w_hook": wh, "step": np.full(len(smp["t"]), k)})
        rec.update(n_samples=len(wh), peak_force_raw=float(np.linalg.norm(wh[:, :3], axis=1).max()) if len(wh) else 0.0,
                   chunk_s=float(np.ptp(smp["t"])) if len(wh) else 0.0)
        rec["peak_force"], rec["peak_torque"] = filtered_peaks(wh)
        if log:
            p, r = pose_mm_deg(T_bel_hook)
            log(f"step {k:3d}  hook in bel {np.round(p, 1)} mm {np.round(r, 1)} deg  |F| {np.linalg.norm(w_hook[:3]):.2f} N"
                f"  action {np.round(a6 * pol.max_delta, 1)}  done {a[6]:+.2f}"
                + (f"  table {rec['table_mm']:.0f} mm" + (f" (limited; policy {np.round(a_policy * pol.max_delta, 1)})"
                                                            if rec["table_changed"] else "") if "table_mm" in rec else "")
                + (f"  corr {np.round(match.c[:3], 1)} mm {np.round(match.c[3:], 2)} deg" if match is not None else ""))
        reason = guard.wrench(wh)
        if reason:
            end = reason
            break
        w = tail_median(smp, wh)
        if w is not None:
            w_hook = w
        if match is not None and w is not None:
            rec["match_residual"], rec["match_frozen"] = match.update(path[-1], io.flange(), w, T_fh)
        prev = a6
    return end, steps, chunks


def pull_test(io, wm, T_fh):
    """PULL_MM up along base z and back (module docstring): (caught, moved mm, base-z force on the hook N)."""
    T0 = io.flange()
    up = T0.copy()
    up[2, 3] += PULL_MM * 1e-3
    smp = io.move_path([up])
    T1 = io.flange()
    w = tail_median(smp, hook_wrenches(smp, wm, T_fh))
    fz = float(((T1 @ T_fh)[:3, :3] @ w[:3])[2]) if w is not None else float("nan")
    moved = float((T1[2, 3] - T0[2, 3]) * 1e3)
    io.move_path([T0])
    return moved < PULL_CAUGHT * PULL_MM, moved, fz


def stations(T_base_bel, T_bel_hook0, T_fh, rotvecs_deg, lift_mm=LIFT_MM):
    """Flange poses with the hook lift_mm above its start (bel z), turned about its origin by each rotation
    vector (bel's axes)."""
    T_bh = T_base_bel @ T_bel_hook0
    R_bel = T_base_bel[:3, :3]
    p = T_bh[:3, 3] + R_bel[:, 2] * lift_mm * 1e-3
    return [make_tf(Rotation.from_rotvec(R_bel @ np.deg2rad(rv)).as_matrix() @ T_bh[:3, :3], p) @ inv_tf(T_fh)
            for rv in rotvecs_deg]


def calibrate(io, wm, T_list, speed, log=print):
    """Fit the load model from free-space readings at the given flange poses (unreachable ones skipped)."""
    R, raw = [], []
    for k, T in enumerate(T_list):
        try:
            io.move_to(T, speed)
        except RuntimeError as e:
            log(f"  station {k}: skipped ({e})")
            continue
        smp = io.sample_static()
        if len(smp["t"]):
            R.append(io.flange()[:3, :3]), raw.append(np.median(smp["raw"], axis=0))
            log(f"  station {k}: reading {np.round(raw[-1], 3)}")
    if len(raw) < 4:
        raise RuntimeError(f"only {len(raw)} calibration stations reached")
    rms = wm.fit(np.array(R), np.array(raw))
    log(f"  load model: {json.dumps(wm.info)}  (residual rms {rms[0]:.3f} N, {rms[1]:.4f} N m)")
    return wm


def axes_test(io, pol, T_fh, T_base_bel, frac=0.5, log=print):
    """Each action dimension +frac then -frac in free space: the hook's measured motion in bel against the
    command. Rotations should leave the crook (the hook's origin) in place; watch it on the robot."""
    T_bel_base = inv_tf(T_base_bel)
    rows = []
    for i, name in enumerate("x y z rx ry rz".split()):
        for s in (frac, -frac):
            a = np.zeros(6)
            a[i] = s
            T0 = io.flange()
            io.move_path(action_path(T0, T_base_bel, T_fh, a, pol.max_delta))
            H0, H1 = T_bel_base @ T0 @ T_fh, T_bel_base @ io.flange() @ T_fh
            got = np.concatenate([(H1[:3, 3] - H0[:3, 3]) * 1e3,
                                  np.degrees(Rotation.from_matrix(H1[:3, :3] @ H0[:3, :3].T).as_rotvec())])
            rows.append((name, s * pol.max_delta[i], got))
            log(f"  {name} {s * pol.max_delta[i]:+5.1f}: moved {np.round(got[:3], 2)} mm, {np.round(got[3:], 2)} deg"
                f" (bel axes){'   crook drift %.2f mm' % np.linalg.norm(got[:3]) if i >= 3 else ''}")
    return rows


def offset_diagnosis(io, robot, presets, T_bf, T_fh, T_true, speed, log=print):
    """Commanded vs measured flange pose at rest in free space, per control setting: an offset from a force the
    controller does not model (gravity compensation off: the tool's load data) falls as stiffness rises and is
    gone in position control; one from the command and the report using different frames (a tool frame moved
    instead of the flange, another base) is the same in every setting."""
    rows = []
    for name in ("LOW", "HOOK_LOW", "HIGH", "POS"):
        if name == "POS":
            robot.set_control_mode_sunrise("POS")
        else:
            robot.set_control_mode_sunrise("CART_IMP", impedance_setting=getattr(presets, name))
        io.move_to(T_bf, speed)
        time.sleep(1.0)
        T = io.flange()
        dp = (T[:3, 3] - T_bf[:3, 3]) * 1e3  # flange, base frame
        dr = np.degrees(Rotation.from_matrix(T[:3, :3] @ T_bf[:3, :3].T).as_rotvec())
        crook = (inv_tf(T_true) @ T @ T_fh)[:3, 3] - (inv_tf(T_true) @ T_bf @ T_fh)[:3, 3]
        rows.append((name, np.linalg.norm(dp)))
        log(f"  {name:8s}: flange off by {np.round(dp, 1)} mm (base; |{np.linalg.norm(dp):.1f}| mm, "
            f"{np.round(T_bf[:3, :3].T @ dp, 1)} in the flange frame), turned {np.round(dr, 2)} deg; "
            f"crook off by {np.round(crook * 1e3, 1)} mm (eyelet frame)")
    k = dict(rows)
    log("  -> " + ("falls with stiffness, ~0 in position control: an unmodelled force (the tool's load data)"
                   if k["POS"] < 0.2 * k["LOW"] else
                   "about the same in every setting: the command and the report use different frames"
                   if k["POS"] > 0.7 * k["LOW"] else "mixed: some of each"))
    return rows


# ---------------------------------------------------------------- export
def cmd_export(args):
    import torch
    import hook_rl_env as E
    from eval_hook_rl import load_policy
    from hook_eyelet_model import ASSET_DIR, load_trajectory
    ac, env = load_policy(args.checkpoint)
    if ac.actor_dim != E.STOP_ACTOR_DIM or ac.log_std.shape[0] != 7:
        raise SystemExit(f"{args.checkpoint}: not a declared-completion policy (actor_dim {ac.actor_dim})")
    lin = [m for m in ac.actor if isinstance(m, torch.nn.Linear)]
    _, pos, quat = load_trajectory(ASSET_DIR / E.GUIDE_CSVS[0])
    geo = E.Geometry()
    out = {"norm_mean": ac.norm.mean[:ac.actor_dim].numpy().astype(np.float64),
           "norm_var": ac.norm.var[:ac.actor_dim].numpy().astype(np.float64), "norm_clip": ac.norm.clip,
           "n_layers": len(lin), "max_delta": np.asarray(env.get("max_delta", E.MAX_DELTA), dtype=float),
           "wrench_obs": env.get("wrench_obs", "absolute"), "wrench_obs_scale": E.WRENCH_OBS_SCALE,
           "wrench_unit_floor": np.array(E.WRENCH_UNIT_FLOOR), "bounds_mm": E.BOUNDS_MM,
           "start_pos_mm": pos[0] * 1e3, "start_quat_wxyz": quat[0], "nominal_perturb": E.NOMINAL_PERTURB,
           "ref_pos_mm": pos * 1e3, "ref_quat_wxyz": quat,
           "goal_error": np.asarray(env.get("goal_error", np.zeros(6)), dtype=float), "seat_mm": E.SEAT_MM,
           "success_link": E.SUCCESS_LINK, "link_hook": geo.link_hook, "link_loop": geo.link_loop,
           "checkpoint": str(Path(args.checkpoint).resolve()), "env_json": json.dumps(env, default=str)}
    for k, m in enumerate(lin):
        out[f"W{k}"], out[f"b{k}"] = m.weight.detach().double().numpy(), m.bias.detach().double().numpy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    pol = Policy(args.out)  # parity with the torch actor on plausible observations
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.uniform(-2, 2, (2000, 3)), rng.uniform(-1, 1, (2000, 6)), rng.normal(0, 1, (2000, 6)),
                        rng.uniform(-1, 1, (2000, 6))], axis=1)
    full = np.zeros((len(x), ac.norm.mean.shape[0]), np.float32)
    full[:, :ac.actor_dim] = x
    with torch.no_grad():
        ref = ac.mean(ac.norm(torch.as_tensor(full))).numpy()
    err = np.abs(np.array([pol.act(v) for v in x]) - ref).max()
    print(f"wrote {args.out}; numpy vs torch actor, 2000 observations: max |diff| {err:.2e}")
    if err > 1e-4:
        raise SystemExit("parity check failed")


def cmd_arm_points(args):
    import kuka_hook_sim as K
    m = K.build_kuka_model(K.CELLS["swing"])[0]  # the links and the hook's mesh are the same in every cell
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arm_points(m))
    print(f"wrote {args.out}")


# ---------------------------------------------------------------- sim
def parse_cases(text):
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def sim_worker(job):
    policy_path, cases, ids, kw = job
    import kuka_hook_sim as K
    from eval_hook_rl import outcome
    pol = Policy(policy_path)
    if kw["no_limit_avoidance"]:  # Sunrise's Cartesian motions keep the elbow angle; nothing steers off joint limits
        K.LIMIT_K = 0.0
    cell = K.KukaCell(impedance=kw["impedance"], tcp=kw["tcp"], cell=kw["cell_def"])
    if kw["start_seed"] == "continuation":  # starts' IK seeded where the arm gets following the reference path back
        q = cell.q_ref.copy()  # from the assembled pose, as Sunrise's motions keep the arm's configuration
        for p, qu in list(zip(pol.ref_pos_mm, pol.ref_quat))[::-1][::3]:  # from the assembled end
            q = cell._ik(cell.T_base_eyelet @ make_tf(Rotation.from_quat(qu, scalar_first=True).as_matrix(), p * 1e-3)
                         @ cell.T_hook_flange, q, 300)[0]
        cell.q_ref = q
    io = SimIO(cell, kw["chunk_s"], kw["settle_s"], sign=kw["sensor_sign"], load=kw["sensor_load"],
               bias=kw["sensor_bias"], noise=kw["sensor_noise"], seed=ids[0] if ids else 0)
    guard = Guard(pol.bounds_mm, io.q_lo, io.q_hi, kw["joint_margin"], kw["force_limit"], kw["torque_limit"])
    table = None
    if kw["table_mm"] is not None:  # not in the model: measured, and avoided with --table-mode
        io.clear = Clearance(arm_points(cell.m), cell.T_flange_hook, kw["table_mm"])
        if kw["table_mode"] != "none":
            table = (io.clear, kw["table_mode"], kw["table_margin"])
    wm, calibrated, out = WrenchModel(sign=kw["assume_sign"]), not kw["calibrate"], []
    clean_sensor = (kw["sensor_sign"] == kw["assume_sign"] and not np.any(kw["sensor_load"])
                    and not np.any(kw["sensor_bias"]) and not np.any(kw["sensor_noise"]))
    for i, (pos, quat, err) in zip(ids, cases):
        rec = {"case": int(i)}
        try:
            cell.reset(pos, quat, err)
        except K.StartInCollision as e:
            out.append({**rec, "outcome": f"start in collision: {e}", "success": False})
            continue
        except RuntimeError as e:
            out.append({**rec, "outcome": f"no IK: {e}", "success": False})
            continue
        T_fh, T_true = cell.T_flange_hook, cell.T_base_eyelet
        T_base_bel = T_true @ inv_tf(error_tf(err))
        T_bel_hook0 = make_tf(Rotation.from_quat(quat, scalar_first=True).as_matrix(), np.asarray(pos) * 1e-3)
        if not calibrated:
            calibrate(io, wm, stations(T_base_bel, T_bel_hook0, T_fh, CALIB_ROTVECS_DEG), None, log=lambda s: None)
            rec["calib"] = json.dumps(wm.info)
            calibrated = True
            cell.reset(pos, quat, err)
        try:
            size, ok, smp0 = tare(io, wm)
        except RobotFault as e:
            out.append({**rec, "outcome": f"robot fault at the start: {e}", "success": False})
            continue
        x0 = pol.features(inv_tf(T_base_bel) @ io.flange() @ T_fh, np.zeros(6), np.zeros(6))
        rec["parity_bel"] = float(np.abs(T_base_bel - cell.T_bel).max())
        rec["parity_obs_pose"] = float(np.abs(x0[:9] - cell.observe(pol.mean.shape[0])[0][:9]).max())
        if not ok:
            out.append({**rec, "outcome": "tare refused", "success": False})
            continue
        t0, io.gripper_contact = io.t, False
        if io.clear is not None:
            io.min_table_mm = rec["start_table_mm"] = io.clear(io.joints()[:7])
            if table is not None and rec["start_table_mm"] < kw["table_margin"]:  # the robot command skips these
                out.append({**rec, "outcome": "start too close to the table", "success": False})
                continue
        obs_steps, obs_chunks = [], []
        if kw.get("observe"):  # the robot's closed-loop protocol (kuka_hook_smc, campaign-paper): the open-loop
            import types        # observation first, then the policy from where it ends (no retrace) in a belief
            import kuka_hook_smc as S  # whose x, y an estimate has corrected (N(0, obs_est_sd) mm left; z and rotation
            E = types.SimpleNamespace(T_bel=T_base_bel, now=lambda *a, **k: None, settled=lambda: False)  # as before)
            rng = np.random.default_rng([int(i), 7])
            oend, obs_steps, obs_chunks = S.observe(pol, io, T_fh, E, kw["obs_cfg"], rng, guard, wm,
                                                    budget=kw["obs_budget"])
            e2 = np.asarray(err, float).copy()
            e2[:2] = rng.normal(0.0, kw["obs_est_sd"], 2)
            T_base_bel = T_true @ inv_tf(error_tf(e2))
            back = [r_["T_bf"] for r_ in obs_steps[::-1] if "n_samples" in r_]  # retraced to the start, as the robot
            if back:
                seq = [io.flange()] + back
                back = [seq[j] for j in S.simplify_path(seq, T_fh, (2.0, 3.0), (15.0, 12.0))[1:]]
                rend, rrecs, rch = S.retrace(io, T_fh, back, guard, wm, None, None, len(obs_steps))
                obs_steps, obs_chunks = obs_steps + rrecs, obs_chunks + rch
            if obs_chunks:
                smp0 = {k: v for k, v in obs_chunks[-1].items() if k in ("t", "T", "raw")}
            rec["observe_end"], rec["observe_steps"] = oend, len(obs_steps)
        end, steps, chunks = run_episode(pol, io, T_fh, T_base_bel, wm, guard, kw["max_steps"], smp0, table=table)
        if obs_chunks:
            n0 = len(obs_steps)
            for c in chunks:
                c["step"] = c["step"] + n0
            chunks = [{k: c[k] for k in ("t", "T", "raw", "w_hook", "step")} for c in obs_chunks] + \
                [{k: c[k] for k in ("t", "T", "raw", "w_hook", "step") if k in c} for c in chunks]
        seated, link, kp, seat, out_b = cell.judge()
        stopped = end == "declared done"
        rec.update(end=end, steps=sum("n_samples" in s for s in steps), stopped=stopped, seated=seated,
                   out=out_b, final_link=link, final_kp_mm=kp, final_seat_mm=seat, robot_time_s=io.t - t0,
                   success=bool(stopped and seated), pull_ok=None, tare_n=size[0], gripper_contact=io.gripper_contact,
                   **{f"peak_{k}": max([s.get(f"peak_{k}", 0.0) for s in steps] + [0.0])
                      for k in ("force", "torque", "force_raw")})
        if io.clear is not None:
            rec.update(min_table_mm=io.min_table_mm, table_hit=bool(io.min_table_mm < 0.0),
                       table_limited=sum(s.get("table_changed", False) for s in steps))
        own = pol.judge(inv_tf(T_true) @ io.flange() @ T_fh)
        rec.update(own_seated=own[0], own_seat_mm=own[1], own_rot_deg=own[2], own_link=own[3])
        if chunks and clean_sensor and all("ref" in c for c in chunks):
            w = np.concatenate([c["w_hook"] for c in chunks])
            ref = np.concatenate([c["ref"] for c in chunks])
            rec["parity_wrench"] = float(np.abs(w - ref).max())
        if stopped:  # the physical criterion for every declaration, seated within SEAT_MM or not
            rec["pull_any_ok"], rec["pull_pos_mm"] = cell.pull_test()
            rec["pull_ok"] = rec["success"] and rec["pull_any_ok"]
        if stopped and kw["pull_test"]:
            try:
                rec["own_pull_caught"], rec["own_pull_moved_mm"], rec["own_pull_fz_n"] = pull_test(io, wm, T_fh)
            except RobotFault:
                rec["own_pull_caught"] = None
        rec["outcome"] = end if end.startswith(("guard", "robot fault", "skipped")) else outcome(rec)
        if kw.get("save_episodes"):  # the robot command's episode file (cmd_robot), plus the sim's own judgement
            np.savez(Path(kw["save_episodes"]) / f"episode_{int(i):04d}.npz",
                     **{k: np.array([st[k] for st in steps]) for k in ("T_bf", "q", "x", "action", "w_hook")
                        if steps and all(k in st for st in steps)},
                     **({f"chunk_{k}": np.concatenate([c[k] for c in chunks]) for k in ("t", "T", "raw", "w_hook", "step")}
                        if chunks else {}),
                     T_base_bel=T_base_bel, T_true=T_true, T_fh=T_fh, belief_error=np.asarray(err, float),
                     case=int(i), record=json.dumps({k: v for k, v in rec.items()}, default=str))
        out.append(rec)
    return out


def cell_def(args):
    """kuka_hook_sim cell (KUKA poses mm, deg) of --cell with the mount, success pose and gripper overridden. A new
    mount without a success pose keeps the cell's eyelet where it was; without --gripper-box, a new mount gets
    only a clamp round the top 15 mm of the shaft (the adapter between it and the flange is not modelled)."""
    import kuka_hook_sim as K
    cell = dict(K.CELLS[args.cell])
    if args.flange_to_hook:
        if not args.success_flange and "base_to_eyelet" not in cell:
            E0 = kuka_tf(np.asarray(cell["base_to_flange_assembled"][:3]) * 1e-3, cell["base_to_flange_assembled"][3:]) \
                @ kuka_tf(np.asarray(cell["flange_to_hook"][:3]) * 1e-3, cell["flange_to_hook"][3:])
            cell["base_to_eyelet"] = [*(E0[:3, 3] * 1e3), *Rotation.from_matrix(E0[:3, :3]).as_euler("ZYX", degrees=True)]
        cell["flange_to_hook"] = list(args.flange_to_hook)
        T_fh = kuka_tf(np.asarray(args.flange_to_hook[:3]) * 1e-3, args.flange_to_hook[3:])
        cell["gripper"] = [(tuple((T_fh @ [-2e-3, 0.0, 0.062, 1.0])[:3] * 1e3), (7.0, 7.0, 8.0))]
    if args.success_flange:
        cell.pop("base_to_eyelet", None)
        cell["base_to_flange_assembled"] = list(args.success_flange)
    if args.gripper_box:
        cell["gripper"] = [(tuple(b[:3]), tuple(b[3:])) for b in args.gripper_box]
    return cell


def cmd_sim(args):
    import multiprocessing as mp
    from eval_hook_rl import wilson
    z = np.load(args.eval_set)
    ids = args.cases or list(range(len(z["pos"])))
    err = np.zeros_like(z["err"]) if args.no_error else z["err"] * args.error_scale
    cases = [(z["pos"][i], z["quat"][i], err[i]) for i in ids]
    kw = {k: getattr(args, k) for k in ("impedance", "tcp", "cell", "chunk_s", "settle_s", "max_steps", "sensor_sign",
                                        "assume_sign", "sensor_load", "sensor_bias", "sensor_noise", "calibrate",
                                        "joint_margin", "force_limit", "torque_limit", "pull_test",
                                        "no_limit_avoidance", "start_seed", "table_mm", "table_mode", "table_margin")}
    kw["cell_def"] = cell_def(args)
    kw["observe"] = bool(getattr(args, "observe", False))
    if kw["observe"]:  # observe()'s settings: kuka_hook_smc's defaults, as the robot's campaign-paper runs them
        import types
        import kuka_hook_smc as S
        sp = argparse.ArgumentParser()
        S.add_args(sp, contact_n=6.0, sigma=1.0, robust=4.0, axes="xyz")
        sa = sp.parse_args([])
        kw["obs_cfg"] = types.SimpleNamespace(
            traj_std=np.asarray(sa.explore_traj_std, float), traj_decay=sa.explore_traj_decay,
            traj_time_zero=sa.explore_traj_time_zero, obs_chunk=sa.obs_chunk, obs_anchor_wp=max(1, sa.obs_anchor_wp),
            obs_sub_wp=max(1, sa.obs_sub_wp), obs_max_move=sa.obs_max_move, obs_chunks=sa.obs_chunks,
            obs_sweep_y=0.0, sweep_sign=1.0, stop_n=0)
        kw["obs_budget"], kw["obs_est_sd"] = args.obs_budget, args.obs_est_sd
    kw["save_episodes"] = None
    if args.save_episodes:
        kw["save_episodes"] = str(args.out_dir / "episodes")
        (args.out_dir / "episodes").mkdir(parents=True, exist_ok=True)
    jobs = [(args.policy, cases[w::args.workers], ids[w::args.workers], kw) for w in range(args.workers)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        recs = sorted([r for part in pool.map(sim_worker, jobs) for r in part], key=lambda r: r["case"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in recs for k in r}))
        w.writeheader()
        w.writerows(recs)
    ran = [r for r in recs if "end" in r]
    n_ok = sum(bool(r.get("pull_ok")) for r in recs)
    declared = [r for r in ran if r["stopped"]]
    summary = {"policy": args.policy, "eval_set": str(args.eval_set), "settings": {k: ({kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in vars(v).items()} if hasattr(v, "__dict__") else v) for k, v in kw.items()},
               "no_error": args.no_error, "episodes": len(recs), "no_valid_start": len(recs) - len(ran),
               "assembled_and_pull_ok": n_ok / len(recs), "ci95": wilson(n_ok, len(recs)),
               "assembled_and_pull_ok_of_valid_starts": n_ok / max(len(ran), 1),
               "declared_and_pull_ok": sum(bool(r.get("pull_any_ok")) for r in recs) / len(recs),
               "declared_done": float(np.mean([r["stopped"] for r in ran])) if ran else None,
               "false_done": float(np.mean([r["stopped"] and not r["seated"] for r in ran])) if ran else None,
               "guard_or_fault_stop": float(np.mean([r["end"].startswith(("guard", "robot")) for r in ran])) if ran else None,
               "robot_time_to_success_s_p10_50_90": np.percentile([r["robot_time_s"] for r in ran if r.get("pull_ok")],
                                                                  [10, 50, 90]).round(1).tolist() if n_ok else None,
               "peak_force_n_p50_90_99": np.percentile([r["peak_force"] for r in ran], [50, 90, 99]).round(2).tolist() if ran else None,
               "peak_torque_nm_p50_90_99": np.percentile([r["peak_torque"] for r in ran], [50, 90, 99]).round(3).tolist() if ran else None,
               "gripper_contact": float(np.mean([r["gripper_contact"] for r in ran])) if ran else None,
               "table_hit": float(np.mean([r["table_hit"] for r in ran])) if ran and "table_hit" in ran[0] else None,
               "declared_and_pull_ok_no_table_hit": sum(bool(r.get("pull_any_ok")) and not r.get("table_hit", False)
                                                        for r in recs) / len(recs),
               "min_table_mm_p1_10_50": np.percentile([r["min_table_mm"] for r in ran], [1, 10, 50]).round(1).tolist()
               if ran and "min_table_mm" in ran[0] else None,
               "own_judge_agrees": float(np.mean([r["own_seated"] == r["seated"] for r in ran])) if ran else None,
               "parity_max": {k: max([r[k] for r in recs if k in r] or [float("nan")])
                              for k in ("parity_bel", "parity_obs_pose", "parity_wrench")},
               "outcomes": {o: sum(r["outcome"] == o for r in recs) for o in sorted({r["outcome"] for r in recs})}}
    if declared and args.pull_test:
        truth = [bool(r.get("pull_ok")) for r in declared]
        mine = [bool(r.get("own_pull_caught")) for r in declared]
        summary["own_pull_test"] = {"declared": len(declared), "agrees_with_sim_pull_test": float(np.mean([a == b for a, b in zip(truth, mine)])),
                                    "caught_fz_n_p10_50_90": np.percentile([r["own_pull_fz_n"] for r, c in zip(declared, mine) if c],
                                                                           [10, 50, 90]).round(2).tolist() if any(mine) else None}
    if any("calib" in r for r in recs):
        summary["calibration"] = [json.loads(r["calib"]) for r in recs if "calib" in r]
    if args.compare:
        with open(args.compare) as f:
            ref = {int(r.get("case", r.get("episode"))): r["pull_ok"] == "True" for r in csv.DictReader(f)}
        pairs = [(bool(r.get("pull_ok")), ref[r["case"]]) for r in recs if r["case"] in ref]
        summary["compare"] = {"file": str(args.compare), "reference_success": float(np.mean([b for _, b in pairs])),
                              "only_this": sum(a and not b for a, b in pairs), "only_reference": sum(b and not a for a, b in pairs)}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------- robot
def cmd_robot(args):
    sunrise = args.backend == "sunrise"
    if sunrise:
        sys.path.insert(0, str(SUNRISE_REPO))
        from kuka_sunrise.kuka_motion import KukaRobot
        from kuka_sunrise.common import SunriseImpedanceValues
    pol = Policy(args.policy)
    asm = json.loads((SUNRISE_REPO / "config" / "assembly_config.json").read_text())[args.assembly]
    p = asm["pose_flange_to_peg"][0]  # m, deg: the mount the assembly's success pose was taught with
    T_fh_asm = kuka_tf(p[:3], p[3:])
    T_fh = (kuka_tf(np.asarray(args.flange_to_hook[:3]) * 1e-3, args.flange_to_hook[3:]) if args.flange_to_hook
            else T_fh_asm)
    if args.base_to_eyelet:
        T_true = kuka_tf(np.asarray(args.base_to_eyelet[:3]) * 1e-3, args.base_to_eyelet[3:])
    elif args.success_flange:  # taught with this run's mount: the assembled hook pose is the eyelet frame
        T_true = kuka_tf(np.asarray(args.success_flange[:3]) * 1e-3, args.success_flange[3:]) @ T_fh
    else:  # the eyelet where the assembly's own mount put it (it must not have moved since)
        s = asm["pose_base_to_flange_success"][0]
        T_true = kuka_tf(s[:3], s[3:]) @ T_fh_asm
    rng = np.random.default_rng(args.seed)
    out_dir = args.out_dir or BULK / f"robot_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "session.log", "a")
    import kuka_hook_live
    live = kuka_hook_live.from_address(args.live_view)

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
        if live is not None and msg.strip():
            live.say(msg.strip().splitlines()[-1])

    def ask(prompt):
        if args.yes:
            return True
        return input(f"{prompt} [y/N] ").strip().lower() == "y"

    wm = WrenchModel.load(args.wrench_model) if args.wrench_model else WrenchModel(sign=args.wrench_sign)
    if args.wrench_model and args.wrench_sign != wm.sign:
        wm.sign = args.wrench_sign
    if getattr(args, "wrench_gcorr", None):
        wm.load_gcorr(args.wrench_gcorr)
        log(f"wrench gravity correction {args.wrench_gcorr}: {wm.info['gcorr']}")
    log(f"policy {pol.path} (from {pol.checkpoint}); trained belief error +-{pol.goal_error.tolist()}")
    log(f"T_flange_hook\n{np.round(T_fh, 4)}\nT_base_eyelet (true)\n{np.round(T_true, 4)}")
    if not args.wrench_model and not args.calibrate:
        log("WARNING: no load model (--wrench-model / --calibrate): only the start tare corrects the wrench, so a "
            "Sunrise load-data error shows up as a force that turns with the hook")
    if sunrise:
        if args.fake_sunrise:
            args.system_ip = args.robot_ip = "127.0.0.1"
            T0 = T_true @ inv_tf(T_fh)
            T0[2, 3] += 0.15
            FakeSunrise(args.port, T0, offset_mm=args.fake_offset_mm)
            log("FAKE SUNRISE: a kinematic stand-in answers on 127.0.0.1; nothing moves")
        log(f"waiting for the robot at {args.system_ip}:{args.port} (start ROS2ClientV2 on the pendant)")
        robot = KukaRobot()
        robot.configure({"system_IP": args.system_ip, "robot_IP": args.robot_ip, "port": args.port})
        io = SunriseIO(robot, args.speed, live)
    else:  # LBRServer over FRI (kuka_hook_fri): the stiffness is the app's, set on the smartPAD
        import kuka_hook_fri
        robot = None
        io = kuka_hook_fri.open_fri(args, live, log, args.force_limit, args.torque_limit,
                                    q0=np.deg2rad([-17.7, 74.6, 21.0, -80.1, -99.3, 108.0, -12.5]))
        args.approach_speed = args.approach_mm_s
    guard = Guard(pol.bounds_mm, io.q_lo, io.q_hi, args.joint_margin, args.force_limit, args.torque_limit)
    clear = Clearance(args.arm_points, T_fh, args.table_mm) if args.table_mm is not None else None
    table = (clear, args.table_mode, args.table_margin) if clear is not None and args.table_mode != "none" else None
    if args.arm_plan and not sunrise:  # FriIO plans its joints (Sunrise's lin planning is its own)
        io.planner = ArmPlanner(clear)
    try:
        if sunrise:
            robot.set_control_mode_sunrise("CART_IMP", impedance_setting=getattr(SunriseImpedanceValues, args.impedance))
        T_bf, q = io.flange(), io.joints()
        p, r = pose_mm_deg(inv_tf(T_true) @ T_bf @ T_fh)
        log(f"hook in the true eyelet frame: {np.round(p, 1)} mm, rotation vector {np.round(r, 1)} deg")
        log(f"joints {np.round(np.degrees(q), 1)} deg; margins {np.round(np.degrees(np.minimum(q - io.q_lo, io.q_hi - q)), 1)}")
        if clear is not None:
            log(f"table at base z {args.table_mm} mm: the arm is {clear(q):.0f} mm above it ({args.table_mode}, margin "
                f"{args.table_margin} mm)")
        if args.check_only:
            return
        if args.eval_set:  # the sim's cases: start (bel frame) and belief error, the error scaled
            z = np.load(args.eval_set)
            plan = [(int(i), z["pos"][i], z["quat"][i], z["err"][i] * args.error_scale) for i in (args.cases or [0])]
        else:
            plan = []
            for ep in range(args.episodes):
                err = (rng.uniform(-1, 1, 6) * args.random_error * pol.goal_error if args.random_error
                       else np.asarray(args.error, dtype=float) * args.error_scale)
                pert = (rng.uniform(-1, 1, 6) * pol.nominal_perturb if args.random_start
                        else np.asarray(args.start_perturb, dtype=float))
                quat = (Rotation.from_rotvec(np.deg2rad(pert[3:]))
                        * Rotation.from_quat(pol.start_quat, scalar_first=True)).as_quat(scalar_first=True)
                plan.append((None, pol.start_pos_mm + pert[:3], quat, err))
        for ep, (case, pos0, quat0, err) in enumerate(plan):
            T_base_bel = T_true @ inv_tf(error_tf(err))
            T_bel_hook0 = make_tf(Rotation.from_quat(quat0, scalar_first=True).as_matrix(), np.asarray(pos0) * 1e-3)
            T_start = T_base_bel @ T_bel_hook0 @ inv_tf(T_fh)
            T_lift = stations(T_base_bel, T_bel_hook0, T_fh, [(0, 0, 0)], args.lift_mm)[0]
            p0, r0 = pose_mm_deg(T_bel_hook0)
            if live is not None:
                live.belief(T_base_bel)
            log(f"\n=== episode {ep}{f' (eval case {case})' if case is not None else ''}: belief error "
                f"{np.round(err, 1)} (mm, deg); start in bel {np.round(p0, 1)} mm, {np.round(r0, 1)} deg")
            if not ask(f"move (LIN, speed {args.approach_speed}) to {args.lift_mm:.0f} mm above the start?"):
                break
            io.move_to(T_lift, args.approach_speed)
            if ep == 0 and args.calibrate:
                log("calibrating the load model (free space, the hook turned about its crook)")
                calibrate(io, wm, stations(T_base_bel, T_bel_hook0, T_fh, CALIB_ROTVECS_DEG, args.lift_mm),
                          args.approach_speed, log)
                wm.save(out_dir / "wrench_model.json")
                io.move_to(T_lift, args.approach_speed)
            if ep == 0 and args.axes_test:
                log("axes test: half-scale actions in free space; rotations must leave the crook in place")
                axes_test(io, pol, T_fh, T_base_bel, log=log)
                io.move_to(T_lift, args.approach_speed)
            if ep == 0 and args.diag_offset:
                if not sunrise:
                    log("--diag-offset switches Sunrise's impedance: --backend sunrise only")
                    break
                offset_diagnosis(io, robot, SunriseImpedanceValues, T_lift, T_fh, T_true, args.approach_speed, log)
                robot.set_control_mode_sunrise("CART_IMP", impedance_setting=getattr(SunriseImpedanceValues,
                                                                                     args.impedance))
                break
            if args.setup_only:
                break
            if table is not None and clear(io.joints(), T_start) < args.table_margin:
                log(f"the start would hold the arm {clear(io.joints(), T_start):.0f} mm above the table (margin "
                    f"{args.table_margin} mm): case skipped")
                continue
            if not ask("descend to the start pose?"):
                break
            io.move_to(T_start, args.approach_speed)
            match = model_match(args, log)
            if match is not None:
                misses = match.approach(io, T_start, args.approach_speed)
                log(f"approach: landed {misses[0][0]:.1f} mm, {misses[0][1]:.2f} deg from the start; "
                    f"{len(misses) - 1} re-send(s), now {misses[-1][0]:.1f} mm, {misses[-1][1]:.2f} deg "
                    f"(corr {np.round(match.c[:3], 1)} mm {np.round(match.c[3:], 2)} deg)")
            size, ok, smp0 = tare(io, wm, args.tare_max)
            if not ok:
                log("tare refused: " + ("no samples" if size is None else
                                        f"residual {size[0]:.2f} N, {size[1]:.3f} N m at the start, limit "
                                        f"{args.tare_max[0]} N, {args.tare_max[1]} N m (contact? stale load model?)")
                    + "; stopping")
                break
            log(f"tare: residual {size[0]:.2f} N, {size[1]:.3f} N m")
            dp, dr = pose_mm_deg(inv_tf(T_start @ T_fh) @ io.flange() @ T_fh)  # measured vs sent, hook frame
            log(f"start check: the hook sits {np.linalg.norm(dp):.1f} mm, {np.linalg.norm(dr):.1f} deg from where it "
                f"was sent ({np.round(dp, 1)} mm, hook frame)")
            if clear is not None:
                log(f"table: the arm is {clear(io.joints()):.0f} mm above it at the start")
            if (np.linalg.norm(dp) > START_TOL[0] or np.linalg.norm(dr) > START_TOL[1]) and not args.ignore_start_check:
                log(f"start check failed (limit {START_TOL[0]} mm, {START_TOL[1]} deg): a static tracking offset that "
                    "every policy step would add again (START_TOL comment); fix the tool's load data in Sunrise, or "
                    "pass --ignore-start-check; stopping")
                break
            if not ask(f"run the policy (up to {args.max_steps} steps)?"):
                break

            def confirm(k, delta, T_bel_hook, w_hook):
                return input(f"  step {k}: delta {np.round(delta, 1)} (mm, deg, bel axes); Enter to execute, q to "
                             f"stop: ").strip().lower() != "q"

            t0 = time.time()
            end, steps, chunks = run_episode(pol, io, T_fh, T_base_bel, wm, guard, args.max_steps, smp0,
                                             confirm if args.step else None, log, table, match)
            T_end = io.flange()
            seated, seat, rot, link = pol.judge(inv_tf(T_true) @ T_end @ T_fh)
            summary = {"episode": ep, "eval_case": case, "end": end, "steps": sum("n_samples" in s for s in steps),
                       "wall_s": time.time() - t0, "belief_error": np.asarray(err).tolist(),
                       "start_bel_mm_deg": [*p0.tolist(), *r0.tolist()], "seated": seated, "seat_mm": seat,
                       "rotation_deg": rot, "linking": link, "tare": size}
            if end == "declared done" and args.pull_test:
                summary["pull_caught"], summary["pull_moved_mm"], summary["pull_fz_n"] = pull_test(io, wm, T_fh)
                if summary["pull_caught"] and summary["pull_fz_n"] > 0.3:
                    log("WARNING: hook caught but the wire pushes it up: the wrench sign looks flipped (--wrench-sign)")
            log(json.dumps(summary))
            np.savez(out_dir / f"episode_{ep:03d}.npz",
                     **{k: np.array([s[k] for s in steps]) for k in ("T_bf", "q", "x", "action", "w_hook", "wall")},
                     **({f"chunk_{k}": np.concatenate([c[k] for c in chunks]) for k in ("t", "T", "raw", "w_hook", "step")}
                        if chunks else {}),
                     T_base_bel=T_base_bel, T_true=T_true, T_fh=T_fh, wrench_theta=wm.theta, tare=wm.tare,
                     corr=corr_array(steps))
            with open(out_dir / "episodes.jsonl", "a") as f:
                f.write(json.dumps(summary) + "\n")
            if ask("retrace the episode's path back to the start and lift?"):
                back = [s["T_bf"] for s in steps[::-1][::2]] + [T_start, T_lift]
                io.move_path(back, speed=args.approach_speed)
            elif not ask("reset by hand done (robot holds its pose); continue?"):
                break
    finally:
        io.close()
        logf.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ap = sub.add_parser("arm-points", help="the iiwa's link shapes for --table-mm on the robot (mujoco_env)")
    ap.add_argument("--out", type=Path, default=ARM_POINTS)
    ex = sub.add_parser("export")
    ex.add_argument("checkpoint", type=Path)
    ex.add_argument("--out", type=Path, required=True)

    def common(p):
        p.add_argument("--max-steps", type=int, default=300)
        p.add_argument("--impedance", default="LOW", help="kuka_sunrise SunriseImpedanceValues preset")
        p.add_argument("--joint-margin", type=float, default=JOINT_MARGIN_DEG, help="deg")
        p.add_argument("--force-limit", type=float, default=FORCE_LIMIT_N, help="N, on the hook")
        p.add_argument("--torque-limit", type=float, default=TORQUE_LIMIT_NM, help="N m, about the hook's origin")
        p.add_argument("--no-pull-test", dest="pull_test", action="store_false")
        p.add_argument("--table-mm", type=float, help="a table round the eyelet at this base z (TABLE_MARGIN_MM comment)")
        p.add_argument("--table-mode", choices=["none", "clamp", "project", "stop"], default="project",
                       help="with --table-mm: keep clear of it by shortening chunks (clamp) or taking away their "
                            "lowering part (project), stop the episode, or only measure (sim); table_limit")
        p.add_argument("--table-margin", type=float, default=TABLE_MARGIN_MM, help="mm")

    sm = sub.add_parser("sim")
    sm.add_argument("policy")
    sm.add_argument("--eval-set", type=Path, required=True)
    sm.add_argument("--cases", type=parse_cases)
    sm.add_argument("--no-error", action="store_true")
    sm.add_argument("--error-scale", type=float, default=1.0, help="times the eval set's belief errors")
    sm.add_argument("--out-dir", type=Path, required=True)
    sm.add_argument("--workers", type=int, default=10)
    sm.add_argument("--cell", default="swing", help="kuka_hook_sim.CELLS: swing, hook_v6 (the hardware's mount)")
    sm.add_argument("--flange-to-hook", type=float, nargs=6, help="mount override: KUKA pose mm, deg (cell_def)")
    sm.add_argument("--success-flange", type=float, nargs=6, help="flange pose with the hook assembled (cell_def)")
    sm.add_argument("--gripper-box", type=float, nargs=6, action="append", metavar=("CX", "CY", "CZ", "HX", "HY", "HZ"),
                    help="gripper collision box in the flange frame, centre and half sizes mm (repeat; cell_def)")
    sm.add_argument("--tcp", choices=["hook", "flange"], default="hook",
                    help="impedance centre: hook (a Sunrise tool frame at the crook) or flange (lbr.move)")
    sm.add_argument("--chunk-s", type=float, default=0.6)
    sm.add_argument("--settle-s", type=float, default=0.4)
    sm.add_argument("--calibrate", action="store_true", help="fit the load model before the first episode")
    sm.add_argument("--sensor-sign", type=float, default=1.0, help="the simulated Sunrise's sign convention")
    sm.add_argument("--assume-sign", type=float, default=1.0, help="the loop's WrenchModel sign")
    sm.add_argument("--sensor-load", type=float, nargs=4, default=[0.0] * 4, metavar=("KG", "CX", "CY", "CZ"),
                    help="unmodelled load: mass kg, centre mm (flange frame)")
    sm.add_argument("--sensor-bias", type=float, nargs=6, default=[0.0] * 6)
    sm.add_argument("--sensor-noise", type=float, nargs=2, default=[0.0, 0.0], metavar=("N", "NM"))
    sm.add_argument("--compare", type=Path, help="kuka_hook_sim.py eval episodes.csv of the same cases")
    sm.add_argument("--observe", action="store_true", help="the robot's protocol: kuka_hook_smc's open-loop observation "
                    "(reference path + its random smooth noise, campaign-paper's defaults) first, then the policy from "
                    "where it ends in a belief with x, y corrected to N(0, --obs-est-sd) mm")
    sm.add_argument("--obs-est-sd", type=float, default=1.5)
    sm.add_argument("--obs-budget", type=int, default=80)
    sm.add_argument("--save-episodes", action="store_true",
                    help="write OUT/episodes/episode_NNNN.npz per case (cmd_robot's format: 10 ms chunk samples, T_true)")
    sm.add_argument("--start-seed", choices=["assembled", "continuation"], default="assembled",
                    help="IK seed of the starts: the assembled configuration (kuka_hook_sim's) or the one reached by "
                         "following the reference path back from it")
    sm.add_argument("--no-limit-avoidance", action="store_true",
                    help="drop kuka_hook_sim's null-space push away from joint limits (Sunrise has none)")
    common(sm)
    sm.set_defaults(max_steps=300)

    rb = sub.add_parser("robot")
    rb.add_argument("policy")
    rb.add_argument("--assembly", default="hook_v6", help="entry of sunrise-wrapper-abhay config/assembly_config.json")
    rb.add_argument("--flange-to-hook", type=float, nargs=6, help="override: KUKA pose mm, deg")
    rb.add_argument("--success-flange", type=float, nargs=6,
                    help="flange pose (KUKA mm, deg) with the hook assembled, taught with this mount")
    rb.add_argument("--base-to-eyelet", type=float, nargs=6, help="override, true eyelet: KUKA pose mm, deg")
    rb.add_argument("--system-ip", default="192.168.10.150")
    rb.add_argument("--robot-ip", default="192.168.10.122")
    rb.add_argument("--port", type=int, default=30015)
    rb.add_argument("--speed", type=float, default=0.1, help="Sunrise joint velocity (relative) of policy chunks")
    rb.add_argument("--approach-speed", type=float, default=0.1)
    rb.add_argument("--lift-mm", type=float, default=LIFT_MM)
    rb.add_argument("--episodes", type=int, default=1)
    rb.add_argument("--error", type=float, nargs=6, default=[0.0] * 6, help="belief error: mm, rotation vector deg")
    rb.add_argument("--random-error", type=float, default=0.0, help="uniform within this fraction of the trained bounds")
    rb.add_argument("--start-perturb", type=float, nargs=6, default=[0.0] * 6, help="start offset in bel: mm, deg")
    rb.add_argument("--random-start", action="store_true", help="uniform within training's NOMINAL_PERTURB")
    rb.add_argument("--eval-set", type=Path, help="run these cases' starts and belief errors (as `sim` does)")
    rb.add_argument("--cases", type=parse_cases, help="with --eval-set, e.g. 0-9 (default 0)")
    rb.add_argument("--error-scale", type=float, default=1.0,
                    help="times the belief error (--eval-set's or --error); 0 = exact belief")
    rb.add_argument("--seed", type=int, default=0)
    rb.add_argument("--wrench-model", type=Path, help="a WrenchModel json (from --calibrate)")
    rb.add_argument("--wrench-sign", type=float, default=1.0)
    rb.add_argument("--wrench-gcorr", type=Path, default=None,
                    help="gravity correction of the hook wrench (fit_hook_gcorr.py json), applied after the start tare")
    rb.add_argument("--arm-points", type=Path, default=ARM_POINTS, help="for --table-mm (`arm-points`)")
    rb.add_argument("--tare-max", type=float, nargs=2, default=list(TARE_MAX), metavar=("N", "NM"),
                    help="refuse to start when the reading at the start (less the load model) exceeds this")
    rb.add_argument("--calibrate", action="store_true")
    rb.add_argument("--axes-test", action="store_true")
    rb.add_argument("--check-only", action="store_true", help="connect, report the state, do not move")
    rb.add_argument("--setup-only", action="store_true", help="stop after --calibrate / --axes-test")
    rb.add_argument("--diag-offset", action="store_true",
                    help="at the station above the start: commanded vs measured pose at LOW, HOOK_LOW, HIGH and in "
                         "position control (offset_diagnosis), then stop")
    rb.add_argument("--ignore-start-check", action="store_true", help="run even if the start is off (START_TOL)")
    rb.add_argument("--step", action="store_true", help="confirm every policy step")
    rb.add_argument("--yes", action="store_true", help="skip the confirmations (not --step's)")
    rb.add_argument("--fake-sunrise", action="store_true",
                    help="rehearse without the robot: a kinematic stand-in for ROS2ClientV2 on 127.0.0.1")
    rb.add_argument("--fake-offset-mm", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    help="with --fake-sunrise: every motion ends this far off (base frame), a static tracking error")
    rb.add_argument("--out-dir", type=Path)
    rb.add_argument("--live-view", default="127.0.0.1:6009",
                    help="stream the arm to kuka_hook_newton_view.py at HOST:PORT (off: don't)")
    rb.add_argument("--model-match", action="store_true", help="each chunk sent shifted so the arm settles as the training spring did (kuka_hook_deploy.ModelMatch)")
    rb.add_argument("--arm-plan", action="store_true", help="FRI: steer the arm angle off the joint limits, the wrist "
                    "singularity and the table along every streamed path (ArmPlanner); else it is held")
    rb.add_argument("--backend", choices=["fri", "sunrise"], default="fri",
                    help="fri: LBRServer over FRI (kuka_hook_fri; envs/hook_fri); sunrise: ROS2ClientV2 (sunrise_wrapper)")
    import kuka_hook_fri
    kuka_hook_fri.add_fri_args(rb)
    common(rb)
    rb.set_defaults(max_steps=150)
    args = parser.parse_args()
    {"export": cmd_export, "sim": cmd_sim, "robot": cmd_robot, "arm-points": cmd_arm_points}[args.cmd](args)


if __name__ == "__main__":
    sys.modules.setdefault("kuka_hook_deploy", sys.modules["__main__"])  # kuka_hook_fri's import: this module, so
    main()  # its RobotFault is the one run_episode catches

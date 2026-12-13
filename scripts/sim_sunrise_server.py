#!/usr/bin/env python3
"""A simulated KUKA Sunrise robot for sunrise-wrapper-abhay's experiment code: MuJoCo (kuka_hook_sim.KukaCell, the
hook_v6 cell) behind a JSON-lines pipe, plus the CAD-model SMC estimate (kuka_hook_smc.estimate_local), for
sunrise-wrapper's `simmap_study/sim_robot.py` (SimSunriseInterface), which speaks the Sunrise message protocol to the
experiment and forwards physics here. Runs in mujoco_env.

Requests (one JSON object per line on stdin; one reply per line on stdout):
  {"op": "init", "seed": s, "impedance": [6], "speed_mm_s": v, "rot_deg_s": w, "compliance": {k_t, k_r, ...}|null}
                                                     compliance: kuka_hook_sim.build_kuka_model's compliant grasp
  {"op": "impedance", "K": [6]}                      Cartesian stiffness at the tcp (N/m, N m/rad; damping ratio 0.7)
  {"op": "speed", "rel": r}                          Sunrise's relative joint velocity: speed = v * r / REF_REL
  {"op": "time_limit", "s": t}                       a spline stops after t s (Sunrise's change_obs_time)
  {"op": "fk"}                                       -> flange pose [x y z m, A B C rad]
  {"op": "joints"}                                   -> 7 joint angles, rad
  {"op": "move_joint", "q": [7]}                     joint move: teleport there in free space and settle
  {"op": "move", "pose": [6], "mode": "LIN"|"PTP"}   flange to pose (m, rad): LIN simulated along the line, PTP by
                                                     IK + teleport + settle
  {"op": "spline", "poses": [[6], ...]}              flange path (m, rad) followed at constant speed; samples every 10 ms
  {"op": "recv_obs"}                                 -> buffered samples [t_ms, x y z m, A B C rad, Fx Fy Fz N, Tx Ty Tz N m
                                                     at the flange, flange frame] since the last recv_obs
  {"op": "time"}                                     -> simulated robot time, s
  {"op": "truth"}                                    -> the true eyelet = seated hook pose in the base [x y z m, A B C deg]
  {"op": "estimate", "poses": [[7]], "free": [[7]], "bound": [6], "seed": s, "sigma": .., "robust": .., "particles": n,
   "axes": "6dof", "free_margin": .., "free_sigma": .., "free_max": n}
                                                     -> g (eyelet in the belief frame: mm, rotation vector deg), P
  {"op": "quit"}
Poses here follow KUKA's ABC (Rz(A) Ry(B) Rx(C)). Errors come back as {"error": "..."}.

    printf '{"op":"init"}\n{"op":"fk"}\n' | conda run -n mujoco_env python scripts/sim_sunrise_server.py
"""
from __future__ import annotations

import json
import os
import sys
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import kuka_hook_sim as K

SAMPLE_TICKS = 10        # Sunrise logs a sample every 10 ms (history.csv timestamps)
REF_REL = 0.4            # hook_v6's robot_speed; its chunks moved the flange at ~56 mm/s median (2026-10-21 A0 run)
SETTLE_S = 0.2


def abc_to_R(abc_rad):
    return Rotation.from_euler("ZYX", abc_rad).as_matrix()


def R_to_abc(R):
    return Rotation.from_matrix(R).as_euler("ZYX")


def pose_to_tf(p):
    return K.make_tf(abc_to_R(np.asarray(p[3:], float)), np.asarray(p[:3], float))


def tf_to_pose(T):
    return np.r_[T[:3, 3], R_to_abc(T[:3, :3])]


class Server:
    def __init__(self):
        self.cell = None

    def init(self, seed=0, impedance=(1000.0, 1000.0, 1000.0, 25.0, 25.0, 25.0), speed_mm_s=56.0, rot_deg_s=30.0,
             compliance=None):
        self.cell = c = K.KukaCell(impedance="HOOK_LOW", wrench="joint_torque", seed=int(seed), tcp="hook",
                                   cell=K.CELLS["hook_v6"], compliance=compliance)
        c.K = np.asarray(impedance, float)
        self.v_ref, self.w_ref = float(speed_mm_s), float(rot_deg_s)
        self.rel = REF_REL
        self.time_limit = None
        self.buf = []
        self.t = 0.0  # robot time, s
        c.T_sp = c.site_tf(c.tcp)
        c.tick, c.steps, c.log = 0, 0, None
        # start where the hardware cell would: the hook seated (the experiment disassembles first)
        self._teleport_flange(c.T_base_eyelet @ c.T_hook_flange)
        return {"ok": True, "truth": self.truth()}

    # ------------------------------------------------------------------ helpers
    def _teleport_q(self, q):
        c = self.cell
        mujoco.mj_resetData(c.m, c.d)                 # grasp joints (if any) back to the nominal grasp
        c.d.qpos[:7] = q
        mujoco.mj_forward(c.m, c.d)
        c.q_post = np.asarray(q, float).copy()
        c.T_sp = c.site_tf(c.tcp)
        self._hold(SETTLE_S, record=False)

    def _teleport_flange(self, T_bf):
        c = self.cell
        q = c.ik(T_bf, c.d.qpos[:7].copy() if c.d.qpos.any() else c.q_ref)
        self._teleport_q(q)

    def _tick(self, T_tcp, v, record):
        c = self.cell
        c.sim_step(T_tcp, v)
        self.t += K.CONTROL_DT
        if record and c.tick % SAMPLE_TICKS == 0:
            T_bf = c.flange_tf()
            w, _ = c.contact_wrench_flange()            # base frame, torque about the flange
            R = T_bf[:3, :3]
            self.buf.append(np.r_[self.t * 1e3, tf_to_pose(T_bf), R.T @ w[:3], R.T @ w[3:]])

    def _hold(self, s, record):
        c = self.cell
        T = c.site_tf(c.tcp)
        for _ in range(int(round(s / K.CONTROL_DT))):
            self._tick(T, np.zeros(6), record)

    def _follow(self, T_flange_path, record=True):
        """Set points along the flange path (tcp = flange @ T_flange_hook) at constant speed, linear between
        waypoints (slerp in rotation), with the motion's velocity as feedforward; then settle."""
        c = self.cell
        T_fh = c.T_flange_hook
        tcp = [T @ T_fh for T in T_flange_path]
        cur = c.site_tf(c.tcp)
        pts = [cur] + tcp
        v = self.v_ref * self.rel / REF_REL * 1e-3            # m/s
        w = np.deg2rad(self.w_ref * self.rel / REF_REL)       # rad/s
        t0 = self.t
        for A, B in zip(pts[:-1], pts[1:]):
            dp = B[:3, 3] - A[:3, 3]
            rv = Rotation.from_matrix(B[:3, :3] @ A[:3, :3].T).as_rotvec()
            dur = max(np.linalg.norm(dp) / v, np.linalg.norm(rv) / w, K.CONTROL_DT)
            n = max(1, int(round(dur / K.CONTROL_DT)))
            vel = np.r_[dp, rv] / (n * K.CONTROL_DT)
            RA = Rotation.from_matrix(A[:3, :3])
            for k in range(1, n + 1):
                s = k / n
                T_d = K.make_tf((Rotation.from_rotvec(rv * s) * RA).as_matrix(), A[:3, 3] + s * dp)
                self._tick(T_d, vel, record)
                if self.time_limit is not None and self.t - t0 > self.time_limit:
                    return {"ok": True, "stopped": "time_limit"}
        last = pts[-1]
        for _ in range(int(round(SETTLE_S / K.CONTROL_DT))):
            self._tick(last, np.zeros(6), record)
        return {"ok": True}

    # ------------------------------------------------------------------ requests
    def truth(self):
        c = self.cell
        T = c.T_base_eyelet                     # the seated hook pose = sunrise's hole frame
        return np.r_[T[:3, 3], np.degrees(R_to_abc(T[:3, :3]))].tolist()

    def handle(self, r):
        op = r["op"]
        if op == "init":
            return self.init(**{k: v for k, v in r.items() if k != "op"})
        c = self.cell
        if op == "impedance":
            c.K = np.asarray(r["K"], float)
            return {"ok": True}
        if op == "speed":
            self.rel = float(r["rel"])
            return {"ok": True}
        if op == "time_limit":
            self.time_limit = None if r["s"] in (None, 0) else float(r["s"])
            return {"ok": True}
        if op == "fk":
            return {"pose": tf_to_pose(c.flange_tf()).tolist()}
        if op == "joints":
            return {"q": c.d.qpos[:7].tolist()}
        if op == "deflection":                    # the compliant grasp's state: hook vs its nominal (mm, deg)
            if not c.compliance:
                return {"t_mm": [0.0] * 3, "r_deg": [0.0] * 3}
            return {"t_mm": (c.d.qpos[7:10] * 1e3).tolist(), "r_deg": np.degrees(c.d.qpos[10:13]).tolist()}
        if op == "move_joint":
            self._teleport_q(np.asarray(r["q"], float))
            return {"ok": True}
        if op == "move":
            T = pose_to_tf(r["pose"])
            if r.get("mode", "LIN") == "PTP":
                self._teleport_flange(T)
                return {"ok": True}
            return self._follow([T], record=True)
        if op == "spline":
            return self._follow([pose_to_tf(p) for p in r["poses"]], record=True)
        if op == "recv_obs":
            out, self.buf = self.buf, []
            return {"obs": np.asarray(out).reshape(-1, 13).tolist()}
        if op == "time":
            return {"t": self.t}
        if op == "truth":
            return {"truth": self.truth()}
        if op == "estimate":
            import kuka_hook_smc as S
            stats = {}
            g, P = S.estimate_local(np.asarray(r["poses"], float), r["bound"], r.get("seed", 0), r["sigma"],
                                    robust=r.get("robust"), particles=int(r.get("particles", 4096)),
                                    axes=r.get("axes", "6dof"),
                                    free=np.asarray(r["free"], float) if r.get("free") else None,
                                    free_margin=r.get("free_margin", 3.0), free_sigma=r.get("free_sigma", 0.5),
                                    free_max=int(r.get("free_max", 800)), stats=stats)
            return {"g": np.asarray(g, float).tolist(), "P": float(P), "free_used": stats.get("free", 0)}
        if op == "quit":
            return {"ok": True, "quit": True}
        return {"error": f"unknown op {op}"}


def main():
    srv = Server()
    out = sys.stdout
    sys.stdout = sys.stderr          # anything else printed goes to stderr, never into the reply stream
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            rep = srv.handle(json.loads(line))
        except Exception as e:  # report, keep serving
            rep = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        if srv.cell is not None:
            rep.setdefault("t", srv.t)    # robot time with every reply (the client's virtual clock)
        out.write(json.dumps(rep) + "\n")
        out.flush()
        if rep.get("quit"):
            break


if __name__ == "__main__":
    main()

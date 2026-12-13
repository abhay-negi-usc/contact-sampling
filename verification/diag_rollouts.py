#!/usr/bin/env python3
"""Diagnostics before verifying the true-pose hook policy (hook_rl final_policy) after training.

Two questions decide whether a free-space certificate can work:
  1. contact before the goal: does the policy touch the eyelet before it enters the assembled region G?
  2. step model: in a contact-free step, how closely is the achieved pose change the commanded one,
     x' = x (+) kappa * delta (translation added, rotation left-multiplied in the eyelet frame), and how large
     is the residual (the velocity carried over from the previous step)?

Rollouts: the policy's mean action, exact belief (the true-pose setting), end_on_success off, so that holding
inside G is visible too. Every physics substep's hook pose is kept; the exact mesh separation (hook_warp_contact)
is computed for all of them afterwards on the GPU, and the contact force each substep from MuJoCo.

    conda run -n mujoco_env python verification/diag_rollouts.py --task nominal --episodes 500
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hook_rl_env as E  # noqa: E402
from eval_hook_rl import load_policy  # noqa: E402

POLICY = "/media/rp/Elements1/abhay_ws/contact-sampling/hook_rl/final_policy/policy.pt"
OUT = Path("/home/rp/abhay_ws/sim_local/verification/diag")


def rollouts(policy, task, n, seed, steps):
    ac, env_kw = load_policy(policy)
    env = E.HookAssemblyBatch(n, seed=seed, auto_reset=False, task=task, end_on_success=False, record_every=1,
                              max_steps=steps, max_delta=np.array(env_kw.get("max_delta", E.MAX_DELTA)))
    sub_pose = np.zeros((n, steps, E.SUBSTEPS, 7))
    sub_force = np.zeros((n, steps, E.SUBSTEPS))
    cursor = {"t": 0, "k": np.zeros(n, int)}

    def record(i):  # called after every physics substep (record_every=1)
        d = env.d[i]
        k = cursor["k"][i]
        sub_pose[i, cursor["t"], k] = d.qpos[:7]
        sub_force[i, cursor["t"], k] = np.linalg.norm(E.hook_wrench(env.m, d, env.hook_body)[:3])
        cursor["k"][i] = k + 1

    env.record = record
    obs = env.reset(level=env.task_level)
    pos = np.zeros((n, steps + 1, 3))
    quat = np.zeros((n, steps + 1, 4))
    vel = np.zeros((n, steps + 1, 3))
    omega = np.zeros((n, steps + 1, 3))
    act = np.zeros((n, steps, 6))
    link = np.zeros((n, steps + 1))
    kp_err = np.zeros((n, steps + 1))
    alive = np.ones(n, bool)
    alive_until = np.full(n, steps)

    def snap(t):
        p, q, v, w = env.poses()
        pos[:, t], quat[:, t], vel[:, t], omega[:, t] = p, q, v, w
        pts, lk = env.geo.features(p, E.quat_to_mat(q))
        link[:, t] = lk
        kp_err[:, t] = np.linalg.norm(pts - env.goal_points, axis=-1).max(-1)

    snap(0)
    for t in range(steps):
        with torch.no_grad():
            a = ac.mean(ac.norm(torch.as_tensor(obs[:, :ac.norm.mean.shape[0]]))).numpy()
        a = np.clip(a, -1, 1)
        act[:, t] = a
        cursor["t"], cursor["k"][:] = t, 0
        obs, _, done, _, info = env.step(a)
        snap(t + 1)
        if done.any():
            for i in info["index"]:
                if alive[i]:
                    alive[i], alive_until[i] = False, t + 1
    return dict(pos=pos, quat=quat, vel=vel, omega=omega, act=act, link=link, kp_err=kp_err, sub_pose=sub_pose,
                sub_force=sub_force, alive_until=alive_until, max_delta=env.max_delta)


def separations(sub_pose):
    from hook_warp_contact import WarpContact
    geo = WarpContact(verbose=False)
    q = sub_pose.reshape(-1, 7)
    rv = Rotation.from_quat(q[:, 3:], scalar_first=True).as_rotvec(degrees=True)
    poses = np.concatenate([q[:, :3] * 1e3, rv], axis=1)
    return geo.separation(poses).reshape(sub_pose.shape[:-1])


def analyse(r):
    n, steps = r["act"].shape[:2]
    in_goal = (r["kp_err"] < E.SUCCESS_KP_MM) & (r["link"] > E.SUCCESS_LINK)
    sep_step = r["sep"].min(-1)  # (n, steps): smallest separation during the step
    force_step = r["sub_force"].max(-1)
    touch = (force_step > E.CONTACT_MIN_N) | (sep_step <= 0.0)
    res = {"episodes": int(n)}
    first_goal = np.where(in_goal.any(1), in_goal.argmax(1), -1)  # index into poses: after step first_goal - 1
    hold = np.zeros(n, int)
    success_step = np.full(n, -1)
    for i in range(n):
        h = 0
        for t in range(1, steps + 1):
            h = h + 1 if in_goal[i, t] else 0
            if h >= E.HOLD_STEPS:
                success_step[i] = t
                break
    res["success"] = float((success_step > 0).mean())
    res["first_goal_step"] = np.percentile(first_goal[first_goal > 0], [10, 50, 90]).tolist()
    # contact before entering G: steps 0 .. first_goal-1 (step t moves pose t -> t+1)
    pre_touch, pre_min_sep, pre_touch_steps = [], [], []
    for i in range(n):
        g = first_goal[i] if first_goal[i] > 0 else steps
        pre_touch.append(touch[i, :g].any())
        pre_touch_steps.append(int(touch[i, :g].sum()))
        pre_min_sep.append(sep_step[i, :g].min())
    pre_touch, pre_min_sep = np.array(pre_touch), np.array(pre_min_sep)
    res["touch_before_goal_frac"] = float(pre_touch.mean())
    res["touch_steps_before_goal"] = np.percentile(pre_touch_steps, [50, 90, 99, 100]).tolist()
    res["min_sep_before_goal_mm"] = np.percentile(pre_min_sep, [1, 10, 50, 90]).round(3).tolist()
    # where the first touch happens: distance to the goal then
    ft = [int(np.argmax(touch[i])) for i in range(n) if touch[i].any()]
    res["first_touch_step"] = np.percentile(ft, [10, 50, 90]).tolist() if ft else None
    # clearance profile before G: per step index relative to first goal entry
    prof = {}
    for back in (1, 2, 3, 5, 10, 20):
        v = [sep_step[i, first_goal[i] - back] for i in range(n) if first_goal[i] - back >= 0]
        if v:
            prof[back] = np.percentile(v, [1, 10, 50]).round(3).tolist()
    res["sep_k_steps_before_goal_p1_p10_p50"] = prof
    # holding: after entering G, does the hook stay?
    res["in_goal_at_end_frac"] = float(in_goal[:, -1].mean())
    res["touch_in_goal_frac_of_goal_steps"] = float(touch[:, :][in_goal[:, :-1]].mean()) if in_goal[:, :-1].any() else None

    # step model in free space: steps with clearance > 1 mm throughout and no force
    free = (sep_step > 1.0) & (force_step <= E.CONTACT_MIN_N)
    for i in range(n):
        free[i, r["alive_until"][i]:] = False
    d_cmd = r["act"] * r["max_delta"]  # (n, steps, 6) mm, deg, eyelet frame (exact belief)
    p0, p1 = r["pos"][:, :-1], r["pos"][:, 1:]
    R0 = Rotation.from_quat(r["quat"][:, :-1].reshape(-1, 4), scalar_first=True)
    R1 = Rotation.from_quat(r["quat"][:, 1:].reshape(-1, 4), scalar_first=True)
    dw = (R1 * R0.inv()).as_rotvec(degrees=True).reshape(n, steps, 3)  # left increment, eyelet frame
    d_ach = np.concatenate([p1 - p0, dw], axis=-1)
    m = free.reshape(-1)
    X, Y = d_cmd.reshape(-1, 6)[m], d_ach.reshape(-1, 6)[m]
    V = np.concatenate([r["vel"][:, :-1], np.rad2deg(r["omega"][:, :-1])], -1).reshape(-1, 6)[m]  # mm/s, deg/s
    res["free_steps"] = int(m.sum())
    res["free_frac_of_alive_steps"] = float(m.sum() / sum(r["alive_until"]))
    kappa = (X * Y).sum(0) / (X * X).sum(0)
    resid = Y - kappa * X
    res["kappa"] = kappa.round(4).tolist()
    res["resid_abs_p50_p99_max"] = np.stack([np.percentile(np.abs(resid), q, axis=0) for q in (50, 99, 100)]
                                            ).round(4).tolist()
    # linear fit with the incoming velocity: Y = A X + B V
    Z = np.concatenate([X, V], 1)
    coef, *_ = np.linalg.lstsq(Z, Y, rcond=None)
    resid2 = Y - Z @ coef
    res["resid_with_vel_abs_p99_max"] = np.stack([np.percentile(np.abs(resid2), q, axis=0) for q in (99, 100)]
                                                 ).round(4).tolist()
    res["vel_abs_p99_max_mm_s_deg_s"] = np.stack([np.percentile(np.abs(V), q, axis=0) for q in (99, 100)]
                                                 ).round(2).tolist()
    np.savez(OUT / "step_model.npz", X=X, Y=Y, V=V, coef=coef, kappa=kappa)
    return res


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=POLICY)
    ap.add_argument("--task", default="nominal", choices=["nominal", "wide"])
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = rollouts(args.policy, args.task, args.episodes, args.seed, args.steps)
    t1 = time.time()
    r["sep"] = separations(r["sub_pose"])
    np.savez_compressed(OUT / f"rollouts_{args.task}.npz", **{k: v for k, v in r.items() if k != "sub_pose"})
    res = analyse(r)
    res.update(task=args.task, policy=args.policy, rollout_s=round(t1 - t0, 1), sep_s=round(time.time() - t1, 1))
    (OUT / f"diag_{args.task}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

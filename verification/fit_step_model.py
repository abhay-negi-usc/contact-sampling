#!/usr/bin/env python3
"""Fit the free-space step model the certificate uses (crown_reach.py) to a policy's own MuJoCo rollouts
(diag_rollouts.py output), and bound its residual.

    p' - p      = kp * Dp + beta * (Dth x v) + beta2 * (Dth x (Dth x v))     per axis; v = R c (mm), Dth in rad
    Log(R' R^T) = kr * Dth + gam * (v x Dp) + delta * (v x (v x Dth))       per axis; gam in deg/mm^2, delta 1/mm^2
The v-terms come from the centre of mass sitting |c| ~ 24 mm off the welded origin: the turn swings it (beta, and
the chord of its arc, beta2), a translation step tilts the hook (gam), and the parallel-axis inertia slows turns
about axes across v (delta).

Free steps: smallest mesh separation during the step > --min-sep mm and no contact force. rho = --factor x the
largest |residual| seen, per axis (and at least --floor-mm / --floor-deg).

    conda run -n mujoco_env python verification/fit_step_model.py ROLLOUTS.npz [...] --out model.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hook_rl_env as E  # noqa: E402


def free_steps(path, min_sep):
    r = np.load(path)
    n, T = r["act"].shape[:2]
    free = (r["sep"].min(-1) > min_sep) & (r["sub_force"].max(-1) <= E.CONTACT_MIN_N)
    for i in range(n):
        free[i, r["alive_until"][i]:] = False
    X = (r["act"] * r["max_delta"])[free]
    R0 = Rotation.from_quat(r["quat"][:, :-1].reshape(-1, 4), scalar_first=True)
    R1 = Rotation.from_quat(r["quat"][:, 1:].reshape(-1, 4), scalar_first=True)
    dw = (R1 * R0.inv()).as_rotvec(degrees=True).reshape(n, T, 3)[free]
    dp = (r["pos"][:, 1:] - r["pos"][:, :-1])[free]
    Rm = R0.as_matrix().reshape(n, T, 3, 3)[free]
    return X, dp, dw, Rm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rollouts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-sep", type=float, default=1.0)
    ap.add_argument("--factor", type=float, default=1.5)
    ap.add_argument("--floor-mm", type=float, default=0.01)
    ap.add_argument("--floor-deg", type=float, default=0.01)
    args = ap.parse_args()
    parts = [free_steps(p, args.min_sep) for p in args.rollouts]
    X, dp, dw, Rm = (np.concatenate([q[i] for q in parts]) for i in range(4))
    _, com, _ = E.hook_inertial()
    v = np.einsum("nij,j->ni", Rm, np.asarray(com) * 1e3)
    th = np.deg2rad(X[:, 3:])
    sw = np.cross(th, v)  # mm
    sw2 = np.cross(th, np.cross(th, v))  # mm
    tq = np.cross(v, X[:, :3])  # mm^2
    pa = np.cross(v, np.cross(v, X[:, 3:]))  # deg mm^2
    kp, beta, beta2, kr, gam, dlt, rp, rr = [], [], [], [], [], [], [], []
    for j in range(3):
        A = np.column_stack([X[:, j], sw[:, j], sw2[:, j]])
        c, *_ = np.linalg.lstsq(A, dp[:, j], rcond=None)
        kp.append(c[0]), beta.append(c[1]), beta2.append(c[2]), rp.append(np.abs(dp[:, j] - A @ c).max())
        A = np.column_stack([X[:, 3 + j], tq[:, j], pa[:, j]])
        c, *_ = np.linalg.lstsq(A, dw[:, j], rcond=None)
        kr.append(c[0]), gam.append(c[1]), dlt.append(c[2]), rr.append(np.abs(dw[:, j] - A @ c).max())
    model = {"kappa_p": kp, "beta": beta, "beta2": beta2, "kappa_r": kr, "gamma_deg_per_mm2": gam,
             "delta_per_mm2": dlt,
             "rho_p_mm": [max(args.factor * x, args.floor_mm) for x in rp],
             "rho_r_deg": [max(args.factor * x, args.floor_deg) for x in rr],
             "max_resid_p_mm": rp, "max_resid_r_deg": rr, "free_steps": int(len(X)), "min_sep_mm": args.min_sep,
             "factor": args.factor, "rollouts": args.rollouts}
    Path(args.out).write_text(json.dumps(model, indent=1, default=float))
    print(json.dumps(model, indent=1, default=float))


if __name__ == "__main__":
    main()

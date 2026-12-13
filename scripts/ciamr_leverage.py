#!/usr/bin/env python3
"""Exploration leverage of CIAMR: how much of each axis of its estimate comes from where the robot explored rather
than from contact. ciamr_contacts draws each trial's starts around the true hole, as it draws the reference's, so
an estimate that matches the online contacts' distribution to the reference's is right for a reason a robot
exploring in its believed frame does not have. Per trial and axis j, this shifts every start by Exp(+-delta_j e_j)
(hole frame, about its origin), regenerates the contacts (the same random streams for both signs) and re-runs
CIAMR-full (noise-free, the bench's random streams). The leverage L[:, j] = (eps(+) - eps(-)) / (2 delta_j), eps the
estimate's error in the truth frame (mm, deg): L_jj = 1, the axis follows the exploration; 0, contact informs it.
Starts that penetrate are redrawn (the acceptance is reported).

    python scripts/ciamr_leverage.py --geometry hook --delta 0.5 0.5 0.5 2 2 2 --out OUT.npz
"""

import argparse
import time

import numpy as np

import ciamr as C
import ciamr_contacts as CC
from ciamr_bench import PRIOR_SD, trial_inputs

AXES = ["x", "y", "z", "rx", "ry", "rz"]
MAX_STARTS = 200  # starts drawn per contact, at most, before the offset is declared infeasible


def frame_err(X_true, X):
    """X's error in the truth frame: position (mm) and rotation vector (deg)."""
    R = X_true[:3, :3]
    return np.r_[1e3 * R.T @ (X[:3, 3] - X_true[:3, 3]), np.degrees(C.so3_log(R.T @ X[:3, :3]))]


def shifted_contacts(geo, n, rng, E):
    """n contacts (mm, hole frame) with every start moved to E @ start; the starts' acceptance."""
    base, drawn = geo.starts, [0]

    def starts(m, rng):
        drawn[0] += m
        if drawn[0] > MAX_STARTS * n:
            raise RuntimeError("the shifted starts penetrate")
        return E @ base(m, rng)

    geo.starts = starts
    try:
        T, _, _ = geo.contacts(n, rng)
    finally:
        geo.starts = base
    return T, n / drawn[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", required=True, choices=list(CC.GEOMETRIES))
    p.add_argument("--contacts", default="/media/rp/Elements1/abhay_ws/contact-sampling/ciamr")
    p.add_argument("--set", help="contact set's file stem (default: the geometry)")
    p.add_argument("--delta", type=float, nargs=6, required=True, help="x y z (mm) rx ry rz (deg)")
    p.add_argument("--trials", type=int, nargs=2, default=[0, 50])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    d = np.load(f"{args.contacts}/{args.set or args.geometry}.npz")
    axis = int(d["axis"])
    prior_sd = C.axial(PRIOR_SD, axis)
    solver = C.make(d["ref"], "full", axis)
    geo = CC.Hook(tuple(eval(d["args"].item())["hook_range"])) if args.geometry == "hook" else CC.Peg()
    delta = np.array(args.delta)
    unit = np.r_[delta[:3], np.radians(delta[3:])]  # mm, rad
    per = d["online"].shape[1]
    rows, t0 = [], time.perf_counter()
    for n in range(*args.trials):
        X_true, _, seed = trial_inputs(d["online"][n], "nominal", n, args.seed)
        row = dict(trial=n, eps={}, accept={})
        for j in range(6):
            for s in (1, -1):
                tw = np.zeros(6)
                tw[j] = s * unit[j]
                E = C.se3_exp(tw)
                try:
                    T, acc = shifted_contacts(geo, per, np.random.default_rng([args.seed, 3, n]), E)
                except RuntimeError:
                    row["eps"][(j, s)], row["accept"][(j, s)] = np.full(6, np.nan), 0.0
                    continue
                T[:, :3, 3] *= 1e-3
                X, _ = solver.run(X_true @ T, np.eye(4), prior_sd, np.random.default_rng(seed))
                row["eps"][(j, s)], row["accept"][(j, s)] = frame_err(X_true, X), acc
        row["L"] = np.stack([(row["eps"][(j, 1)] - row["eps"][(j, -1)]) / (2 * delta[j]) for j in range(6)], 1)
        rows.append(row)
        print(f"trial {n} ({time.perf_counter() - t0:.0f} s): L_jj {np.diag(row['L']).round(2)}, acceptance "
              f"{np.round([min(row['accept'][(j, 1)], row['accept'][(j, -1)]) for j in range(6)], 2)}", flush=True)
        np.savez(args.out, rows=np.array(rows, dtype=object), args=str(vars(args)))
    L = np.stack([r["L"] for r in rows])
    m, se = np.nanmean(L, 0), np.nanstd(L, 0) / np.sqrt(np.sum(np.isfinite(L), 0))
    print("leverage L (rows: estimate axis, columns: shifted axis), mean +- SE over trials:")
    print("      " + "".join(f"{a:>16}" for a in AXES))
    for i, a in enumerate(AXES):
        print(f"{a:>4}  " + "".join(f"{m[i, j]:+8.2f} +-{se[i, j]:5.2f} " for j in range(6)))


if __name__ == "__main__":
    main()

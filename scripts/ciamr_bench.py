#!/usr/bin/env python3
"""T-ASE-2026-5673's experiment protocol in simulation (ciamr_contacts.py's contact sets): per condition (Table I)
and trial, the true hole pose in the trial frame X* = Exp(xi*), xi* ~ N(0, start SD per component); the trial's 80
online contacts Z_k = X* T_k Exp(nu_k) with the condition's added noise nu; the prior centred on the starting pose
(the identity) with SD (5, 5, 8) mm and (5, 5, 5) deg (8 on the insertion axis). Every method gets the same inputs
and the same random stream (the CIAMR variants share their initial particles).

Errors (eqs. 44, 45): e_p the hole frame's origin (peg: the bore entry; hook: the assembled hook frame) in mm, e_R
the geodesic angle in deg; for the peg also e_R_perp (eq. 52), the rotation error without the turn about the axis.
Success stands in for the paper's compliant insertion: peg, the entry's error across the axis <= 0.5 mm (the
radial clearance) and e_R_perp <= 1 deg; hook, e_p <= 2 mm and e_R <= 3 deg (the hook studies' tolerance).

    python scripts/ciamr_bench.py --geometry peg --conditions nominal --out OUT.npz
"""

import argparse
import ast
import math
import time

import numpy as np

import ciamr as C
from ciamr_baselines import negi_sp2p, particle_filter, se3_icp

CONDITIONS = {  # start SD (mm, deg), added SD (mm, deg) per observation: [(share, sd_t, sd_r), ...]
    "nominal": ((2.0, 2.0), [(1.0, 0.0, 0.0)]),
    "uniform-noise": ((2.0, 2.0), [(1.0, 0.15, 0.25)]),
    "large-offset": ((5.0, 5.0), [(1.0, 0.0, 0.0)]),
    "heteroscedastic": ((2.0, 2.0), [(0.5, 0.05, 0.10), (0.5, 0.50, 0.80)]),
}
METHODS = ["se3-icp", "pf", "negi-sp2p"] + [f"ciamr-{v}" for v in C.VARIANTS]
PRIOR_SD = (0.005, 0.005, 0.008, math.radians(5), math.radians(5), math.radians(5))
SUCCESS = {"peg": (0.5, 1.0), "hook": (2.0, 3.0)}


def errors(X_true, X_est, sym_axis):
    """(e_p mm, e_R deg, e_R_perp deg, lateral entry error mm) (eqs. 44, 45, 52)."""
    dt = X_est[:3, 3] - X_true[:3, 3]
    Rerr = X_true[:3, :3].T @ X_est[:3, :3]
    phi = C.so3_log(Rerr)
    e_R = math.degrees(np.linalg.norm(phi))
    if np.any(sym_axis):
        a = sym_axis / np.linalg.norm(sym_axis)
        perp = math.degrees(np.linalg.norm(phi - a * (a @ phi)))
        local = X_true[:3, :3].T @ dt
        lateral = 1e3 * np.linalg.norm(local - a * (a @ local))
    else:
        perp, lateral = e_R, 1e3 * np.linalg.norm(dt)
    return 1e3 * np.linalg.norm(dt), e_R, perp, lateral


def succeeded(geometry, err):
    tp, tr = SUCCESS[geometry]
    return bool(err[3] <= tp and err[2] <= tr) if geometry == "peg" else bool(err[0] <= tp and err[1] <= tr)


def trial_inputs(online, condition, n, seed):
    rng = np.random.default_rng([seed, list(CONDITIONS).index(condition), n])
    (st, sr), noise = CONDITIONS[condition]
    X_true = C.se3_exp(np.r_[rng.normal(0, st * 1e-3, 3), rng.normal(0, math.radians(sr), 3)])
    Nz = len(online)
    sd = np.zeros((Nz, 6))
    groups = np.repeat(np.arange(len(noise)), np.round(np.array([s for s, _, _ in noise]) * Nz).astype(int))[:Nz]
    groups = rng.permutation(np.r_[groups, np.zeros(Nz - len(groups), int)])
    for g, (_, a, b) in enumerate(noise):
        sd[groups == g] = np.r_[[a * 1e-3] * 3, [math.radians(b)] * 3]
    Z = X_true @ online @ C.se3_exp(rng.standard_normal((Nz, 6)) * sd)
    return X_true, Z, int(rng.integers(2 ** 31))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", required=True, choices=list(SUCCESS))
    p.add_argument("--contacts", default="/media/rp/Elements1/abhay_ws/contact-sampling/ciamr")
    p.add_argument("--set", help="contact set's file stem (default: the geometry)")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    p.add_argument("--trials", type=int, nargs=2, default=[0, 50], help="range [a, b)")
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    d = np.load(f"{args.contacts}/{args.set or args.geometry}.npz")
    axis, sym = int(d["axis"]), d["sym_axis"]
    prior_sd = C.axial(PRIOR_SD, axis)
    solvers = {m: C.make(d["ref"], m[len("ciamr-"):], axis) for m in args.methods if m.startswith("ciamr-")}
    rows, t0 = [], time.perf_counter()
    for condition in args.conditions:
        for n in range(*args.trials):
            X_true, Z, seed = trial_inputs(d["online"][n], condition, n, args.seed)
            for m in args.methods:
                rng = np.random.default_rng(seed)
                t1 = time.perf_counter()
                if m == "se3-icp":
                    X, info = se3_icp(d["ref"], Z, np.eye(4))
                elif m == "pf":
                    X, info = particle_filter(d["ref"], Z, np.eye(4), prior_sd, rng)
                elif m == "negi-sp2p":
                    X, info = negi_sp2p(d["ref"], Z, np.eye(4), prior_sd, rng)
                else:
                    X, info = solvers[m].run(Z, np.eye(4), prior_sd, rng)
                err = errors(X_true, X, sym)
                rows.append(dict(geometry=args.geometry, set=args.set or args.geometry, condition=condition, trial=n, method=m, X=X, X_true=X_true,
                                 e_p=err[0], e_R=err[1], e_R_perp=err[2], lateral=err[3],
                                 success=succeeded(args.geometry, err), time=time.perf_counter() - t1, **info))
            print(f"{condition} trial {n} done ({time.perf_counter() - t0:.0f} s): " + ", ".join(
                f"{r['method']} {r['e_p']:.2f}/{r['e_R_perp']:.2f}" for r in rows[-len(args.methods):]), flush=True)
        np.savez(args.out, rows=np.array(rows, dtype=object), args=str(vars(args)))


if __name__ == "__main__":
    main()

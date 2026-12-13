#!/usr/bin/env python3
"""What contact geometry alone tells about the hole pose in the CIAMR trials, without the reference's sampling or
the exploration's distribution: the exact separation model's (ciamr_contacts.Peg / Hook) per-contact Jacobian
j_k = d sep(Exp(-delta) T_k) / d delta (hole twist, right perturbation; central differences), at the truth, and the
information I = sum_k j_k j_k^T / sigma^2 (sigma = SIGMA mm of separation noise), for each trial's noise-free
contacts and for the pooled exploration (every trial's contacts at once). A direction weak for a trial but not for
the pool is underconstrained by that trial's data; weak for the pool too, a symmetry of the explored contact set.

Writes OUT (npz): per trial the SD per axis sqrt(diag((I + prior)^-1)) (m, rad; the bench's prior), I's eigenvalues
and eigenvectors (twists scaled by ciamr's S), and the pool's.

    python scripts/ciamr_information.py --geometry peg --out OUT.npz
"""

import argparse
import math

import numpy as np

import ciamr as C
from ciamr_bench import PRIOR_SD
from ciamr_contacts import Hook, Peg

SIGMA = 0.01  # mm
H = (1e-5, 1e-4)  # m, rad


def jacobian(geo, T):
    """d sep / d delta (n, 6), mm per m and per rad, of hole-frame contact poses T (n, 4, 4) m."""
    out = np.zeros((len(T), 6))
    for i in range(6):
        d = np.zeros(6)
        d[i] = H[i >= 3]
        vals = []
        for s in (1, -1):
            P = C.se3_exp(-s * d) @ T
            P[:, :3, 3] *= 1e3
            vals.append(geo.separation(P))
        out[:, i] = (vals[0] - vals[1]) / (2 * d[i])
    return out


def summary(J, prior_prec, S):
    I = J.T @ J / SIGMA ** 2
    Is = I / S[:, None] / S  # information on scaled twists
    ev, V = np.linalg.eigh(Is)
    return dict(sd=np.sqrt(np.diag(np.linalg.inv(I + prior_prec))), eig=ev, vec=V, info=I)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", required=True, choices=["peg", "hook"])
    p.add_argument("--contacts", default="/media/rp/Elements1/abhay_ws/contact-sampling/ciamr")
    p.add_argument("--set")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    d = np.load(f"{args.contacts}/{args.set or args.geometry}.npz")
    geo = Peg() if args.geometry == "peg" else Hook()
    axis = int(d["axis"])
    prior_prec = np.diag(1 / C.axial(PRIOR_SD, axis) ** 2)
    S = np.array([1, 1, 1, C.Config().s_r, C.Config().s_r, C.Config().s_r])
    on = d["online"]
    Jall = jacobian(geo, on.reshape(-1, 4, 4)).reshape(on.shape[0], on.shape[1], 6)
    trials = [summary(Jall[n], prior_prec, S) for n in range(len(on))]
    pool = summary(Jall.reshape(-1, 6), prior_prec, S)
    P = on.reshape(-1, 4, 4).copy()
    P[:, :3, 3] *= 1e3
    sep = geo.separation(P)
    np.savez(args.out, trials=np.array(trials, dtype=object), pool=np.array(pool, dtype=object), sep_at_truth=sep,
             args=str(vars(args)))
    U = np.r_[[1e3] * 3, [math.degrees(1)] * 3]
    print("separation at the truth (mm): median", np.median(sep), "max |.|", np.abs(sep).max())
    print("per-trial SD (mm, deg) at sigma", SIGMA, "mm: median", np.median([t["sd"] for t in trials], 0).round(4) * U)
    print("pool SD:", (pool["sd"] * U).round(5))
    print("pool eigenvalues (scaled):", pool["eig"].round(2))
    print("pool weakest direction:", pool["vec"][:, 0].round(3))
    w = np.array([t["vec"][:, 0] for t in trials])
    print("trials' weakest direction, mean |component|:", np.abs(w).mean(0).round(3))


if __name__ == "__main__":
    main()

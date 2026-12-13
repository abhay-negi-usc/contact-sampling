#!/usr/bin/env python3
"""Does CIAMR's peg depth come from contact or from where the robot explored? ciamr_contacts generates each trial's
contacts around the true hole (start depths U(DEPTH) below the true entry), so at the truth the online contacts'
depth range matches the reference's. A robot explores in its believed frame: start depths U(DEPTH) below the
believed entry, U(DEPTH) + delta below the true one, delta the believed entry's error along the axis. This
regenerates each trial's contacts that way (the lateral start stays on the true axis and the peg upright in the true
hole, as compliance centres a partly inserted peg; starts at least MIN_DEPTH deep) and re-runs CIAMR-full
(noise-free, the bench's random streams) next to the bench's own contacts. The axial error's slope on delta
(+ = deeper): 0, contact informs the depth; +1, the estimate is the believed depth.

    python scripts/ciamr_support_test.py --conditions nominal large-offset --out OUT.npz
"""

import argparse

import numpy as np
from scipy.stats import linregress

import ciamr as C
import ciamr_contacts as CC
from ciamr_bench import PRIOR_SD, trial_inputs

MIN_DEPTH = 1.0  # mm


def axial(X_true, X, a=1):
    """The estimate's entry offset along the true axis (mm) and delta's convention: + = deeper than the truth."""
    return -1e3 * (X_true[:3, :3].T @ (X[:3, 3] - X_true[:3, 3]))[a]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--contacts", default="/media/rp/Elements1/abhay_ws/contact-sampling/ciamr")
    p.add_argument("--conditions", nargs="+", default=["nominal", "large-offset"])
    p.add_argument("--trials", type=int, nargs=2, default=[0, 50])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    d = np.load(f"{args.contacts}/peg.npz")
    axis = int(d["axis"])
    prior_sd = C.axial(PRIOR_SD, axis)
    solver = C.make(d["ref"], "full", axis)
    geo = CC.Peg()
    base = CC.DEPTH
    rows = []
    for condition in args.conditions:
        for n in range(*args.trials):
            X_true, Z_bench, seed = trial_inputs(d["online"][n], condition, n, args.seed)
            # the believed entry (the trial frame's origin) lies delta below the true one along the true axis
            delta = axial(X_true, np.eye(4))
            CC.DEPTH = (max(MIN_DEPTH, base[0] + delta), base[1] + delta)
            T, _, _ = geo.contacts(d["online"].shape[1], np.random.default_rng([args.seed, 3, n]))
            CC.DEPTH = base
            T[:, :3, 3] *= 1e-3
            Z = X_true @ T
            out = dict(condition=condition, trial=n, delta=delta)
            for tag, ZZ in (("bench", Z_bench), ("believed", Z)):
                X, _ = solver.run(ZZ, np.eye(4), prior_sd, np.random.default_rng(seed))
                local = 1e3 * (X_true[:3, :3].T @ (X[:3, 3] - X_true[:3, 3]))
                out[tag] = dict(X=X, axial=axial(X_true, X), lateral=np.hypot(local[0], local[2]))
            rows.append(out)
            print(f"{condition} {n}: delta {delta:+.2f} mm, axial error bench {out['bench']['axial']:+.2f}, "
                  f"believed-frame {out['believed']['axial']:+.2f}", flush=True)
    np.savez(args.out, rows=np.array(rows, dtype=object), args=str(vars(args)))
    dl = np.array([r["delta"] for r in rows])
    for tag in ("bench", "believed"):
        ax = np.array([r[tag]["axial"] for r in rows])
        lat = np.array([r[tag]["lateral"] for r in rows])
        f = linregress(dl, ax)
        print(f"{tag}: axial error = {f.slope:+.2f} delta {f.intercept:+.2f} (r {f.rvalue:.2f}), RMS axial "
              f"{np.sqrt(np.mean(ax ** 2)):.2f} mm, RMS lateral {np.sqrt(np.mean(lat ** 2)):.3f} mm")


if __name__ == "__main__":
    main()

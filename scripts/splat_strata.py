#!/usr/bin/env python3
"""Strata in a contact-splat map (splat_map.py), exploratory: does a splat whose neighbours' measured normals split
into groups sit where two contact sheets meet (two features touching at once, a codimension-2 stratum)?

Ground truth per reference contact: the exact separation's gradient (in g) at R random points within RADIUS mm-eq;
the contact is on a kink when two of them differ by more than KINK_DEG. Splat score: the share of its K neighbours
whose normal is more than SPLIT_DEG from its own, and the number of normal groups among them (greedy, SPLIT_DEG).

    python scripts/splat_strata.py --geometry peg --set peg_dense24000
"""

import argparse

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

import ciamr_contacts as CC
import splat_map as SM

RADIUS, R, KINK_DEG, SPLIT_DEG = 0.01, 8, 15.0, 20.0


def grads(geo, g, h=2e-4):
    """Unit separation gradients (N, 6) in g."""
    return SM.true_normals(geo, g, h)[0]


def groups(nrm, thr):
    """Greedy angular groups of unit vectors nrm (K, 6): their count."""
    left, count = np.ones(len(nrm), bool), 0
    c = np.cos(np.radians(thr))
    while left.any():
        i = np.flatnonzero(left)[0]
        left &= ~(nrm @ nrm[i] > c)
        count += 1
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", required=True, choices=["hook", "peg"])
    p.add_argument("--contacts", default="/media/rp/Elements1/abhay_ws/contact-sampling/splat")
    p.add_argument("--set", required=True)
    p.add_argument("--K", type=int, default=32)
    p.add_argument("--n", type=int, default=4000, help="reference contacts scored")
    p.add_argument("--out")
    args = p.parse_args()
    d = np.load(f"{args.contacts}/{args.set}.npz")
    geo = CC.Hook(tuple(eval(d["args"].item())["hook_range"])) if args.geometry == "hook" else CC.Peg()
    g = SM.features(d["ref"])
    nrm = grads(geo, g)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(g), min(args.n, len(g)), replace=False)
    # ground truth: gradient jumps within RADIUS
    off = rng.standard_normal((len(idx), R, 6))
    off *= RADIUS * rng.uniform(0, 1, (len(idx), R, 1)) ** (1 / 6) / np.linalg.norm(off, axis=2, keepdims=True)
    G = grads(geo, (g[idx, None] + off).reshape(-1, 6)).reshape(len(idx), R, 6)
    cosmin = np.einsum("nra,nsa->nrs", G, G).min((1, 2))
    kink = np.degrees(np.arccos(np.clip(cosmin, -1, 1))) > KINK_DEG
    _, nb = cKDTree(g).query(g[idx], args.K)
    cosn = np.einsum("nka,na->nk", nrm[nb], nrm[idx])
    split = np.mean(cosn < np.cos(np.radians(SPLIT_DEG)), 1)
    ng = np.array([groups(nrm[nb[i]], SPLIT_DEG) for i in range(len(idx))])
    print(f"{args.set}: {len(idx)} contacts scored; on a kink (gradient jump > {KINK_DEG} deg within {RADIUS} mm-eq): "
          f"{kink.mean():.3f}")
    print(f"splat split share (neighbours' normals > {SPLIT_DEG} deg off): AUC for the kink {roc_auc_score(kink, split):.3f}; "
          f"median on kinks {np.median(split[kink]):.2f}, elsewhere {np.median(split[~kink]):.2f}")
    for k in range(1, 5):
        s = ng == k if k < 4 else ng >= 4
        if s.any():
            print(f"  {k}{'+' if k == 4 else ''} normal groups: {s.mean():.3f} of splats, of which on a kink {kink[s].mean():.3f}")
    if args.out:
        np.savez(args.out, idx=idx, kink=kink, split=split, groups=ng, args=str(vars(args)))


if __name__ == "__main__":
    main()

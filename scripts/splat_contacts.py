#!/usr/bin/env python3
"""ciamr_contacts' contact sets again, with each guarded move's start P0 (hole frame, mm) and body twist u kept, so
a contact's free side (the pose just before it, P0 Exp((travel - step) u)) and its free path are known. Same random
streams as ciamr_contacts (ref [seed, 1], online [seed, 2]), so the contacts are those of CIAMR's sets; checked
against FROM. Also a held-out set ([seed, 9]) for map fidelity.

Writes OUT/<geometry>.npz: ref, online, held (m, hole frame) and per contact start (mm), twist u, travel (mm-eq);
with --dense N, OUT/<geometry>_dense<N>.npz: a reference of N contacts (and the same held-out set).

    python scripts/splat_contacts.py --geometry hook peg --out /media/rp/Elements1/abhay_ws/contact-sampling/splat
"""

import argparse
import time

import numpy as np

import ciamr_contacts as CC
from ciamr import se3_exp


def contacts_with_paths(geo, n, rng, chunk=4096):
    """ciamr_contacts.Geometry.contacts (same draws, same order), also returning the starts and twists."""
    out, sep, travel, start, twist = [], [], [], [], []
    while sum(len(o) for o in out) < n:
        m = min(chunk, int(1.3 * (n - sum(len(o) for o in out))) + 16)
        P0, u = geo.starts(m, rng), geo.directions(m, rng)
        s = np.arange(0, CC.TRAVEL[geo.name] + CC.STEP, CC.STEP)
        S = np.stack([geo.separation(P0 @ se3_exp(si * u)) for si in s], 1)
        hit = (S <= 0).any(1) & (S[:, 0] > 0)
        k = np.argmax(S <= 0, 1)
        lo, hi = s[np.maximum(k - 1, 0)], s[k]
        for _ in range(CC.BISECT):
            mid = (lo + hi) / 2
            pen = geo.separation(P0 @ se3_exp(mid[:, None] * u)) <= 0
            hi, lo = np.where(pen, mid, hi), np.where(pen, lo, mid)
        T = P0 @ se3_exp(lo[:, None] * u)
        out.append(T[hit])
        sep.append(geo.separation(T[hit]))
        travel.append(lo[hit])
        start.append(P0[hit])
        twist.append(u[hit])
    return [np.concatenate(a)[:n] for a in (out, sep, travel, start, twist)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", nargs="+", default=["hook", "peg"], choices=list(CC.GEOMETRIES))
    p.add_argument("--from", dest="src", default="/media/rp/Elements1/abhay_ws/contact-sampling/ciamr")
    p.add_argument("--n-held", type=int, default=2000)
    p.add_argument("--dense", type=int, nargs="*", default=[],
                   help="also denser references (stream [seed, 5]), each to OUT/<geometry>_dense<N>.npz")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    for name in args.geometry:
        d = np.load(f"{args.src}/{name}.npz")
        a = eval(d["args"].item())
        geo = CC.Hook(tuple(a["hook_range"])) if name == "hook" else CC.Peg()
        seed, trials, per = a["seed"], a["trials"], a["per_trial"]
        t0 = time.perf_counter()
        sets = {"ref": contacts_with_paths(geo, a["n_ref"], np.random.default_rng([seed, 1])),
                "online": contacts_with_paths(geo, trials * per, np.random.default_rng([seed, 2])),
                "held": contacts_with_paths(geo, args.n_held, np.random.default_rng([seed, 9]))}
        res = {}
        for key, (T, sep, trav, P0, u) in sets.items():
            Tm = T.copy()
            Tm[:, :3, 3] *= 1e-3
            if key == "online":
                Tm = Tm.reshape(trials, per, 4, 4)
            if key in ("ref", "online"):
                dev = np.abs(Tm - d[key]).max()
                print(f"{name} {key}: max deviation from {args.src}/{name}.npz {dev:.2e}", flush=True)
                assert dev < 1e-9, "not the same contacts"
            res.update({key: Tm, f"{key}_sep": sep, f"{key}_travel": trav, f"{key}_start": P0, f"{key}_twist": u})
        np.savez(f"{args.out}/{name}.npz", **res, axis=d["axis"], sym_axis=d["sym_axis"], args=d["args"])
        print(f"{name}: done in {time.perf_counter() - t0:.0f} s", flush=True)
        for N in args.dense:
            T, sep, trav, P0, u = contacts_with_paths(geo, N, np.random.default_rng([seed, 5]))
            T[:, :3, 3] *= 1e-3
            np.savez(f"{args.out}/{name}_dense{N}.npz", ref=T, ref_sep=sep, ref_travel=trav, ref_start=P0,
                     ref_twist=u, **{k: v for k, v in res.items() if k.startswith("held")}, axis=d["axis"],
                     sym_axis=d["sym_axis"], args=d["args"])
            print(f"{name}: dense {N} in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

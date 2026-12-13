#!/usr/bin/env python3
"""Per-axis error budget of CIAMR's objective predicted offline, from the geometry and a simulated exploration only
(no trial data), against the trials' global minima X_g (ciamr_exhaustive.py runs). A fresh pool of contacts
(ciamr_contacts' Geometry, its own random stream) stands in for the exploration's distribution:

  geometry   per hole-pose axis j, the displacement v_kj = d S Log(Exp(-delta e_j) T_k) / d delta that a hole error
             induces on each contact pose (CIAMR's scaled features), split by the contact manifold's normal there
             (the separation's gradient in the features): kappa_j = sum (n.v)^2 / sum |v|^2, the normal share; the
             explored extent along j (the SD of the contacts along the mean flow, in the axis' units); the Fisher SD
             of the exact separations per trial (n contacts, --sigma of separation noise): the contact-only bound
  offset     b = argmin J_pool, CIAMR's objective over the pool with the hole at the truth (the infinite-online
             limit), per reference set and neighbourhood K (--Ks; --iso adds the isotropic metric)
  scatter    the M-estimator sandwich H^-1 Cov(s) H^-1 / n at b: a quadratic fitted to every contact's e_k^2 over
             the 3^6 design b + FD diag(-1, 0, 1)^6 gives the scores s_k (its slopes) and H (the mean's curvature);
             X_g's SD over trials of n contacts
  reference  --ref-draws R --ref-n N: R fresh references of N contacts (their own random streams), the asymptotic
             offset and sandwich SD of each: the reference-sampling offset's spread across realisations (a fixed
             error per reference, random over references) and its mean (a bias every reference shares)
  finite n   --mc R: the minima of R random n-contact subsets of the pool (pattern search from the truth and from
             +-1.5 and +-3 sandwich SDs along the widest axis): X_g's mean and SD with the objective's asymmetry,
             which the asymptotic offset misses

Errors in mm and deg (the truth's frame; the peg's spin is held at the truth and not reported).

    python scripts/ciamr_axis_budget.py --geometry hook --refs hook hook_6k hook_24k \
        --observed hook=anatomy/hook_a055.npz hook_6k=anatomy/hook_ref6k.npz hook_24k=anatomy/hook_ref24k.npz \
        --Ks 10 20 50 100 --iso --out OUT.npz
"""

import argparse
import ast
import math
import os
import time
from dataclasses import replace

import numpy as np
import torch

import ciamr as C
import ciamr_contacts as CC
from ciamr_anatomy_report import AX, U, frame_err
from ciamr_exhaustive import OFFSETS, descend
from ciamr_information import jacobian
from ciamr_warp import Objective

FD = (1e-4, math.radians(1.0))  # m, rad: the sandwich's design half-width
STEP = np.array([5e-4] * 3 + [math.radians(2)] * 3)  # the pattern search's first step
H_G = 1e-5  # m (scaled features): the normal's step


class Pooled:
    """CIAMR's objective summed in double precision (the pool is large)."""

    def __init__(self, obj):
        self.obj, self.tdev = obj, obj.tdev

    def cost(self, xi, Z, chunk=2 ** 25):
        xi = torch.as_tensor(xi, dtype=torch.float32, device=self.tdev)
        per = max(1, chunk // len(Z))
        return torch.cat([self.obj.residuals(xi[a:a + per], Z).double().square().sum(1)
                          for a in range(0, len(xi), per)]).float()


def features(T, S):
    return C.se3_log(T) * S


def geometry_terms(geo, T, S, keep, n, sigma):
    """kappa (6,), extent (6,: mm, deg), Fisher SD per trial (6,: mm, deg; nan off keep)."""
    g = features(T, S)
    grad = np.zeros((len(T), 6))
    for i in range(6):
        vals = []
        for s in (1, -1):
            gi = g.copy()
            gi[:, i] += s * H_G
            P = C.se3_exp(gi / S)
            P[:, :3, 3] *= 1e3
            vals.append(geo.separation(P))
        grad[:, i] = (vals[0] - vals[1]) / (2 * H_G)
    nrm = grad / np.linalg.norm(grad, axis=1, keepdims=True)
    kappa, extent = np.zeros(6), np.zeros(6)
    for j in range(6):
        h = np.zeros(6)
        h[j] = 1e-5 if j < 3 else 1e-4
        v = (features(C.se3_exp(-h) @ T, S) - features(C.se3_exp(h) @ T, S)) / (2 * h[j])
        kappa[j] = np.sum(np.einsum("ka,ka->k", nrm, v) ** 2) / np.sum(v ** 2)
        m = v.mean(0)
        extent[j] = np.std((g - g.mean(0)) @ m / (m @ m)) * U[j]
    J = jacobian(geo, T)  # mm per m and per rad
    I = n * (J[:, keep].T @ J[:, keep]) / len(J) / sigma ** 2
    sd = np.full(6, np.nan)
    sd[keep] = np.sqrt(np.diag(np.linalg.inv(I))) * U[keep]
    return kappa, extent, sd


def quadratic_design(D):
    """Columns 1, D_i, D_i D_j (i <= j) of the design D (m, d)."""
    iu = np.triu_indices(D.shape[1])
    return np.concatenate([np.ones((len(D), 1)), D, D[:, iu[0]] * D[:, iu[1]]], 1), iu


def budget(obj, Z, n):
    """Asymptotic offsets (6,: twists): the pattern search's bottom b and the fitted quadratic's bq; b's J; the sandwich
    SD (6,: mm, deg) for n contacts. All six axes move (a zero step would stall the pattern search: moves equal to
    the centre); a symmetric part's spin is bounded by the exploration's turn and simply not reported."""
    pooled = Pooled(obj)
    starts = np.zeros((3, 6))
    starts[1:, 4] = [math.radians(2), -math.radians(2)]
    b, Jb = descend(pooled, Z, starts, STEP)
    i = int(torch.argmin(Jb))
    b = b[i].double().cpu().numpy()
    O = OFFSETS.numpy().astype(float)
    h = np.array([FD[int(j >= 3)] for j in range(6)])
    E2 = obj.residuals(b + O * h, Z).double().square().cpu().numpy()  # (729, K)
    A, iu = quadratic_design(O)
    coef, *_ = np.linalg.lstsq(A, E2, rcond=None)  # (p, K), in design units
    s = coef[1:7].T / h  # scores per m and rad
    Hd = np.zeros((6, 6))
    Hd[iu] = coef[7:].mean(1)
    Hd = Hd + Hd.T  # d^2 / dD_i dD_j of the mean e^2
    Hinv = np.linalg.inv(Hd / h[:, None] / h)
    V = Hinv @ np.cov(s.T) @ Hinv / n
    return b, b - Hinv @ s.mean(0), float(Jb[i]), np.sqrt(np.diag(V)) * U


def subsample(obj, Z, n, reps, sd, rng):
    """Minima (reps, 6: mm, deg) of reps random n-contact subsets of the pool, from the truth and from +-1.5 and +-3
    sandwich SDs (sd) along its widest axis."""
    j = int(np.argmax(sd / U / STEP))
    starts = np.zeros((5, 6))
    starts[1:, j] = np.array([1.5, -1.5, 3, -3]) * sd[j] / U[j]
    out = []
    for _ in range(reps):
        sub = Z[rng.choice(len(Z), n, replace=False)]
        b, J = descend(obj, sub, starts, STEP)
        out.append(frame_err(np.eye(4), C.se3_exp(b[int(torch.argmin(J))].double().cpu().numpy())))
    return np.array(out)


def observed(path, condition):
    rows = [r for r in np.load(path, allow_pickle=True)["rows"] if r["condition"] == condition]
    return np.array([frame_err(r["X_true"], C.se3_exp(r["minima"][0]["xi"].astype(float))) for r in rows])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", required=True, choices=["peg", "hook"])
    p.add_argument("--contacts", default="/media/rp/Elements1/abhay_ws/contact-sampling/ciamr")
    p.add_argument("--set", help="contact set whose exploration the pool repeats (default: the geometry)")
    p.add_argument("--refs", nargs="+", required=True, help="reference sets' file stems")
    p.add_argument("--observed", nargs="*", default=[], help="SET=RUN.npz: X_g of an exhaustive run per reference")
    p.add_argument("--hook-range", type=int, nargs=2, help="the set's start range, if its file does not record it")
    p.add_argument("--condition", default="nominal")
    p.add_argument("--Ks", type=int, nargs="+", default=[C.Config().K], help="neighbourhoods (first reference)")
    p.add_argument("--iso", action="store_true", help="also the isotropic metric (alpha 1), first reference")
    p.add_argument("--alpha", type=float, default=0.55)
    p.add_argument("--pool", type=int, default=8000)
    p.add_argument("--n", type=int, default=80, help="contacts per trial")
    p.add_argument("--sigma", type=float, default=0.15, help="mm of separation noise for the Fisher SD")
    p.add_argument("--mc", type=int, default=0, help="random n-contact subsets per reference (K 50)")
    p.add_argument("--ref-draws", type=int, default=0, help="fresh reference realisations")
    p.add_argument("--ref-n", type=int, nargs="+", default=[1500], help="their sizes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    stem = args.set or args.geometry
    d = np.load(f"{args.contacts}/{stem}.npz")
    axis = int(d["axis"])
    if args.geometry == "hook":
        geo = CC.Hook(tuple(args.hook_range or ast.literal_eval(str(d["args"]))["hook_range"]))
    else:
        geo = CC.Peg()
    keep = np.array([0, 1, 2, 3, 5]) if args.geometry == "peg" else np.arange(6)
    path = f"{args.contacts}/{stem}_pool{args.pool}.npz"
    if os.path.exists(path):
        Z = np.load(path)["pool"]
    else:
        T, _, _ = geo.contacts(args.pool, np.random.default_rng([args.seed, 9]))
        T[:, :3, 3] *= 1e-3
        np.savez(path, pool=T)
        Z = T
    S = np.array([1, 1, 1, C.Config().s_r, C.Config().s_r, C.Config().s_r])
    t0 = time.perf_counter()
    kappa, extent, fisher = geometry_terms(geo, Z, S, keep, args.n, args.sigma)
    print(f"geometry ({time.perf_counter() - t0:.0f} s)")
    out = dict(kappa=kappa, extent=extent, fisher=fisher, keep=keep)
    obs = dict(a.split("=", 1) for a in args.observed)
    cases = [(r, C.Config().K, False) for r in args.refs]
    cases += [(args.refs[0], K, False) for K in args.Ks if K != C.Config().K]
    cases += [(args.refs[0], C.Config().K, True)] if args.iso else []
    res = []
    for ref_set, K, iso in cases:
        t0 = time.perf_counter()
        ref = C.Reference(np.load(f"{args.contacts}/{ref_set}.npz")["ref"], replace(C.Config(), K=K), axis, iso)
        obj = Objective(ref, 1.0 if iso else args.alpha)
        b, bq, Jb, sd = budget(obj, Z, args.n)
        e = dict(ref=ref_set, K=K, iso=iso, n_ref=len(ref.T), b_search=frame_err(np.eye(4), C.se3_exp(b)),
                 b=frame_err(np.eye(4), C.se3_exp(bq)), J=Jb, sd=sd)
        if args.mc and K == C.Config().K and not iso:
            E = subsample(obj, Z, args.n, args.mc, sd, np.random.default_rng([args.seed, 10]))
            e.update(mc_mean=E.mean(0), mc_sd=E.std(0, ddof=1), mc_n=len(E))
        if ref_set in obs and K == C.Config().K and not iso:
            E = observed(f"{args.contacts}/{obs[ref_set]}", args.condition)
            e.update(obs_mean=E.mean(0), obs_sd=E.std(0, ddof=1), obs_n=len(E))
        res.append(e)
        print(f"{ref_set} K {K}{' iso' if iso else ''} ({time.perf_counter() - t0:.0f} s): offset "
              f"{e['b'][keep].round(3)} (search {e['b_search'][keep].round(3)}), sandwich SD {sd[keep].round(3)}",
              flush=True)
    draws = {}
    for N in args.ref_n if args.ref_draws else []:
        dpath = f"{args.contacts}/{stem}_refdraws{N}x{args.ref_draws}.npz"
        if os.path.exists(dpath):
            refs = np.load(dpath)["refs"]
        else:
            refs = np.stack([geo.contacts(N, np.random.default_rng([args.seed, 20 + r]))[0]
                             for r in range(args.ref_draws)])
            refs[..., :3, 3] *= 1e-3
            np.savez(dpath, refs=refs)
        B, Bs, V = [], [], []
        for R_ in refs:
            b, bq, _, sd = budget(Objective(C.Reference(R_, C.Config(), axis), args.alpha), Z, args.n)
            B.append(frame_err(np.eye(4), C.se3_exp(bq)))
            Bs.append(frame_err(np.eye(4), C.se3_exp(b)))
            V.append(sd)
        draws[N] = dict(b=np.array(B), b_search=np.array(Bs), sd=np.array(V))
        print(f"{N}-contact references x {len(refs)}: offset (search) mean {np.mean(Bs, 0)[keep].round(3)}, SD "
              f"{np.std(Bs, 0, ddof=1)[keep].round(3)}; sandwich SD {np.mean(V, 0)[keep].round(3)}", flush=True)
    out["cases"] = np.array(res, dtype=object)
    out["draws"] = np.array(draws, dtype=object)
    np.savez(args.out, **out, args=str(vars(args)))

    names = [AX[j] for j in keep]
    print(f"\n### {stem}: geometry and exploration (pool {len(Z)}, n = {args.n}, sigma {args.sigma} mm)\n")
    print("| quantity | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(keep))
    print("| normal share kappa | " + " | ".join(f"{kappa[j]:.3f}" for j in keep) + " |")
    print("| explored extent (mm, deg) | " + " | ".join(f"{extent[j]:.2f}" for j in keep) + " |")
    print("| contact-only (Fisher) SD | " + " | ".join(f"{fisher[j]:.3f}" for j in keep) + " |")
    print(f"\n### {stem}: offset and scatter, predicted (offline) against observed (X_g, {args.condition})\n")
    print("| reference | K | quantity | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(keep))
    for e in res:
        tag = f"{e['ref']} ({e['n_ref']})" + (" iso" if e["iso"] else "")
        print(f"| {tag} | {e['K']} | offset, predicted | " + " | ".join(f"{e['b'][j]:+.3f}" for j in keep) + " |")
        for k, name in (("mc", "mean, finite n (+- SE)"), ("obs", "mean, observed (+- SE)")):
            if f"{k}_mean" in e:
                se = e[f"{k}_sd"] / math.sqrt(e[f"{k}_n"])
                print(f"| | | {name} | " + " | ".join(f"{e[f'{k}_mean'][j]:+.3f} +- {se[j]:.3f}" for j in keep) + " |")
        print(f"| | | SD, predicted | " + " | ".join(f"{e['sd'][j]:.3f}" for j in keep) + " |")
        if "mc_sd" in e:
            print(f"| | | SD, finite n | " + " | ".join(f"{e['mc_sd'][j]:.3f}" for j in keep) + " |")
        if "obs_sd" in e:
            print(f"| | | SD, observed | " + " | ".join(f"{e['obs_sd'][j]:.3f}" for j in keep) + " |")

    if draws:
        print(f"\n### {stem}: reference sampling across fresh realisations (the pooled objective's bottom)\n")
        print("| references | quantity | " + " | ".join(names) + " |")
        print("|---|---|" + "---|" * len(keep))
        for N, v in draws.items():  # the pattern search's bottoms: the quadratic's Newton step is erratic along a
            m, sdv = v["b_search"].mean(0), v["b_search"].std(0, ddof=1)  # flat valley (peg depth)
            print(f"| {len(v['b'])} x {N} | offset mean (+- SE) | " + " | ".join(
                f"{m[j]:+.3f} +- {sdv[j] / math.sqrt(len(v['b'])):.3f}" for j in keep) + " |")
            print(f"| | offset SD | " + " | ".join(f"{sdv[j]:.3f}" for j in keep) + " |")
            print(f"| | sandwich SD (mean) | " + " | ".join(f"{v['sd'].mean(0)[j]:.3f}" for j in keep) + " |")


if __name__ == "__main__":
    main()

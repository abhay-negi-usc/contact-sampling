#!/usr/bin/env python3
"""Which hole primitives inform which axis (peg): at each trial's prims+p estimate (fg_bench.py's rows), each
contact's selected primitive and its Gauss-Newton information (rows of fg_assoc.Prims' block at that primitive,
differences over X, the Cauchy weight at the estimate), summed per primitive, plus the separation factor's.
Prints each axis's information share per primitive (H12).

    python scripts/fg_prim_info.py ROWS.npz [--method prims+p:ft] [--init belief]
"""

import argparse
import math

import numpy as np
import torch

import ciamr as C
import fg_assoc as A
import fg_bench as FB
import fg_contact as F
from ciamr_bench import PRIOR_SD, trial_inputs

AXES = ["x", "depth", "z", "rx", "spin", "rz"]


def name(p):
    if p[0] == "edge":
        return f"edge r{p[2]:g} y{p[3]:g}"
    return (f"cylinder r{p[2]:g} y{p[3]:g}-{p[4]:g}" if p[1] == 0 else f"plane y{p[2]:g} r{p[3]:g}-{p[4]:g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows")
    ap.add_argument("--method", default="prims+p:ft")
    ap.add_argument("--init", default="belief")
    args = ap.parse_args()
    rows = [r for r in np.load(args.rows, allow_pickle=True)["rows"]
            if r["method"] == args.method and r["init"] == args.init and r["condition"] == "uniform-noise"]
    d = np.load(f"{FB.BULK}/splat/peg.npz")
    sep = F.Separation("peg")
    trials = [r["trial"] for r in rows]
    Z = FB.to_mm(np.stack([trial_inputs(d["online"][n], "uniform-noise", n, 0)[1] for n in trials]))
    Zt = torch.as_tensor(Z, dtype=F.F64, device=F.DEV)
    X = torch.as_tensor(np.stack([r["X"] for r in rows]), dtype=F.F64, device=F.DEV)
    sdn, sdp = FB.noise_sd("uniform-noise"), FB.to_mm_sd(C.axial(PRIOR_SD, 1))
    lvl = args.method.split(":")[1]
    sdw = np.r_[[FB.WRENCH_NOISE[lvl][0]] * 3, [FB.WRENCH_NOISE[lvl][1]] * 3]
    W = FB.wrenches(sep, FB.to_mm(d["online"][trials]), lvl, 0, "uniform-noise")
    sphi = FB.sigma_phi(sep, d["held"], "uniform-noise", 0)
    obj = A.Prims(sep, Zt, W, sdn, sdp, sdw, sigma_phi=sphi, scale=A.calibrate_prims(sep, d["held"], sdn, sdp, sdw, lvl))
    M = len(obj.prims)
    r0 = obj._block(X)
    B, K, Cn, _, _ = r0.shape
    c = torch.where(obj.ok[..., None], (r0 ** 2).sum(-1), torch.full_like(r0[..., 0], math.inf))
    sel = c.view(B, K, Cn * M).argmin(-1)
    pick = lambda r: r.view(B, K, Cn * M, 5).gather(2, sel[..., None, None].expand(B, K, 1, 5))[:, :, 0]
    best = pick(r0)
    s2 = (best ** 2).sum(-1).clamp(min=1e-12)
    w = torch.where(obj.ok.any(-1), obj.robust / (obj.robust + s2), torch.zeros_like(s2))  # Cauchy IRLS weight
    hs = F.steps(A.HJ)
    E = torch.eye(6, dtype=F.F64, device=F.DEV)
    J = torch.stack([(pick(obj._block(X @ F.se3_exp(hs[i] * E[i]))) - pick(obj._block(X @ F.se3_exp(-hs[i] * E[i]))))
                     / (2 * hs[i]) for i in range(6)], -1)  # (B, K, 5, 6)
    info = w[..., None, None] * (J.transpose(-1, -2) @ J)  # (B, K, 6, 6)
    prim = sel % M
    T = F.inv(X)[:, None] @ Zt
    _, g = sep.grad(T)
    jp = -(g[..., None, :] @ F.adjoint(F.inv(T)))[..., 0, :] / sphi
    info_p = (jp[..., :, None] * jp[..., None, :]).sum((0, 1))
    tot = {name(p): info[prim == m].sum(0) for m, p in enumerate(obj.prims)}
    tot["separation (proprio)"] = info_p
    allinfo = sum(tot.values())
    print(f"{args.method} from {args.init}, {len(rows)} trials: share of each axis's information (diagonal)")
    print("| source | contacts | " + " | ".join(a for i, a in enumerate(AXES) if i != 4) + " |")
    print("|---" * 7 + "|")
    counts = {name(p): int((prim == m).sum()) for m, p in enumerate(obj.prims)}
    for k, v in sorted(tot.items(), key=lambda kv: -float(kv[1][1, 1])):
        share = (torch.diagonal(v) / torch.diagonal(allinfo)).cpu().numpy()
        if share.max() < 0.01:
            continue
        print(f"| {k} | {counts.get(k, B * K) if k in counts else '-'} | " + " | ".join(
            f"{share[i]:.2f}" for i in range(6) if i != 4) + " |")


if __name__ == "__main__":
    main()

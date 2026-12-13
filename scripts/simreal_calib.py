#!/usr/bin/env python3
"""Sim-vs-real contact maps of the hook (hook_v6): how far the hardware map's contacts sit from the CAD contact
surface, and the eyelet-frame calibration that brings them onto it.

Maps (sunrise-wrapper-abhay format: hook pose in the hole frame, x y z mm, qx qy qz qw; the hole frame is the hook's
seated pose, which is also this repo's eyelet frame, see kuka_hook_sim.py). A contact's separation is the GPU model's
(contact_gpu.GpuContactModel: eyelet SDF, hook as balls) at the eyelet pose g in the map's frame (x y z mm, rotation
vector deg; nominal g = 0). A true contact reads ~0; positive = the CAD says the hook is clear of the eyelet; negative
= penetration (compliance, pose error or calibration).

  fit      g* = argmin sum rho(s_k(g) / sigma) over a random subset of the real map's rows (Cauchy rho), L-BFGS from
           g = 0; held-out rows score it. --by-half also fits on each half of the rows (stability).
  report   separation quantiles and shares (|s| <= 0.5 / 1 mm, s < -1 mm, s > 2 mm) for the real map at g = 0 and at
           g*, and for the sim map at g = 0 (its own frame, so its spread is the model's / simulator's floor).

    conda run -n mujoco_env python scripts/simreal_calib.py --real REAL.csv --sim SIM.csv --out OUT_DIR
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from contact_gpu import GpuContactModel

COLS = ["x", "y", "z", "qx", "qy", "qz", "qw"]
FCOLS = ["force_X", "force_Y", "force_Z"]


def load(path: str, n: int | None, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(poses (k, 7): x y z mm, qw qx qy qz; force magnitude (k,) N)."""
    df = pd.read_csv(path, usecols=COLS + FCOLS)
    a = df[COLS].to_numpy(np.float64)
    f = np.linalg.norm(df[FCOLS].to_numpy(np.float64), axis=1)
    if n and len(a) > n:
        i = np.random.default_rng(seed).choice(len(a), n, replace=False)
        a, f = a[i], f[i]
    return np.concatenate([a[:, :3], a[:, 6:7], a[:, 3:6]], axis=1), f


def _skew(w: torch.Tensor) -> torch.Tensor:
    z = torch.zeros((), dtype=w.dtype, device=w.device)
    return torch.stack([torch.stack([z, -w[2], w[1]]), torch.stack([w[2], z, -w[0]]),
                        torch.stack([-w[1], w[0], z])])


def sep_pts(model, g: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """GpuContactModel.separations for one eyelet pose g (6: mm, rotation vector deg), with the rotation built by
    matrix_exp (differentiable at g = 0, where contact_gpu.rotvec_to_matrix's small-angle branch has zero gradient)."""
    R = torch.linalg.matrix_exp(_skew(torch.deg2rad(g[3:])))
    local = torch.einsum("ba,knb->kna", R, pts - g[:3])
    return (model.sdf(local) - model.radius).amin(-1)


def separations(model, g: torch.Tensor, poses: np.ndarray, chunk: int = 20000) -> torch.Tensor:
    return torch.cat([sep_pts(model, g, model.hook_points(poses[i:i + chunk])) for i in range(0, len(poses), chunk)])


def stats(s: np.ndarray) -> dict:
    q = np.percentile(s, [5, 25, 50, 75, 95])
    return {"n": int(len(s)), "p05": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4],
            "abs<=0.5": float(np.mean(np.abs(s) <= 0.5)), "abs<=1": float(np.mean(np.abs(s) <= 1.0)),
            "pen<-1": float(np.mean(s < -1.0)), "clear>2": float(np.mean(s > 2.0))}


def fit(model, poses: np.ndarray, sigma: float, iters: int) -> np.ndarray:
    pts = model.hook_points(poses)
    g = torch.zeros(6, device=model.device, requires_grad=True)
    opt = torch.optim.LBFGS([g], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        s = sep_pts(model, g, pts)
        loss = torch.log1p((s / sigma) ** 2).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return g.detach().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True)
    ap.add_argument("--sim", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-fit", type=int, default=60000)
    ap.add_argument("--n-eval", type=int, default=200000)
    ap.add_argument("--sigma", type=float, default=0.5, help="Cauchy scale, mm")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fmin", type=float, default=0.0,
                    help="fit only on real rows with |force| >= fmin N (the rest still scored)")
    ap.add_argument("--fbins", default="0,2,4,6,8,10,15,20,1e9", help="force bins (N) for the by-force report")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = GpuContactModel()
    t0 = time.time()
    real, freal = load(a.real, None, a.seed)
    perm = np.random.default_rng(a.seed).permutation(len(real))
    fit_i = perm[:a.n_fit * 4]
    fit_i = fit_i[freal[fit_i] >= a.fmin][:a.n_fit]
    eval_i = perm[a.n_fit * 4:a.n_fit * 4 + a.n_eval]
    fit_rows, eval_rows, f_eval = real[fit_i], real[eval_i], freal[eval_i]
    zero = torch.zeros(6, device=model.device)
    names = ["x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg"]
    res = {"real": a.real, "sim": a.sim, "n_real": int(len(real)), "sigma": a.sigma, "fmin": a.fmin,
           "n_fit_rows": int(len(fit_rows)), "real_force_quantiles_N": dict(zip(
               ["p10", "p50", "p90"], map(float, np.percentile(freal, [10, 50, 90]))))}
    with torch.no_grad():
        s_nom = separations(model, zero, eval_rows).cpu().numpy()
    res["real_nominal"] = stats(s_nom)
    g = fit(model, fit_rows, a.sigma, a.iters)
    res["g_fit"] = dict(zip(names, map(float, g)))
    halves = [fit(model, fit_rows[i::2], a.sigma, a.iters) for i in (0, 1)]
    res["g_fit_halves_diff"] = dict(zip(names, map(float, halves[0] - halves[1])))
    with torch.no_grad():
        gt = torch.as_tensor(g, dtype=torch.float32, device=model.device)
        s_cal = separations(model, gt, eval_rows).cpu().numpy()
    res["real_calibrated_heldout"] = stats(s_cal)
    edges = [float(x) for x in a.fbins.split(",")]
    res["real_by_force"] = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f_eval >= lo) & (f_eval < hi)
        if m.sum() >= 50:
            res["real_by_force"][f"{lo:g}-{hi:g} N"] = {"share": float(m.mean()), "nominal": stats(s_nom[m]),
                                                        "calibrated": stats(s_cal[m])}
    np.savez_compressed(out / "real_heldout.npz", sep_nominal=s_nom.astype(np.float32),
                        sep_calibrated=s_cal.astype(np.float32), force=f_eval.astype(np.float32),
                        poses=eval_rows.astype(np.float32))
    if a.sim:
        sim, fsim = load(a.sim, a.n_eval, a.seed)
        with torch.no_grad():
            s_sim = separations(model, zero, sim).cpu().numpy()
        res["sim_nominal"] = stats(s_sim)
        res["sim_force_quantiles_N"] = dict(zip(["p10", "p50", "p90"], map(float, np.percentile(fsim, [10, 50, 90]))))
        np.savez_compressed(out / "sim.npz", sep=s_sim.astype(np.float32), force=fsim.astype(np.float32),
                            poses=sim.astype(np.float32))
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(out / "calib.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()

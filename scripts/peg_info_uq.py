#!/usr/bin/env python3
"""Information metric and uncertainty of the peg/hole estimate (peg_estimator_bench.py's best estimator), per
observation set of the bench (peg_probe_bench.py, replayed as peg_loss_landscape.replay).

Estimator: tempered SMC (--particles) on the likelihood with --sigma per noise level; two point estimates from its
posterior: the MAP (polished, pose_filters.polish) and the pose with the most posterior mass within TOL
(peg_estimator_bench.tol_decision). For each, per set:
  sufficiency candidates (to predict 'correct' before knowing the truth)
    p           posterior mass within TOL of the estimate: the Bayes P(correct)
    lap_p       the same under the Laplace approximation: N(estimate, F^-1) in body twists, F the whitened Fisher
                information of the contacts at the estimate plus the prior's precision (peg_probe_bench.PRIOR_STD)
    logdet, mineig   of F over the five identifiable twists (the turn about the axis left out)
    hits        contacts
    basins, gap distinct polished minima (more than TOL apart) within CHI2_GAP of the best; the cost of the best
                one more than TOL from the estimate minus the best's (inf: none)
    fit         the best cost per contact (misfit)
    r90         the 90% quantile of the posterior's distance from the estimate (tolerance units: max of entry
                |error| / 0.5 mm and axis angle / 1 deg; 'correct' is distance <= 1)
  uncertainty (needs the truth)
    pit         the share of the posterior closer to the estimate than the truth is (distance as above): uniform
                when the posterior is calibrated; coverage of the level-a ball = P(pit <= a)
    nees        the truth's twist from the estimate under F (five dims; chi^2_5 when the Laplace one is right)
    ranks       (per set) simulation-based calibration: the share of the posterior below the truth, per coordinate
                of g (6), of the bore entry (3, robot frame) and of the axis direction (x, z); uniform when the
                posterior is calibrated, as the bench's truths are prior draws (Talts et al. 2018)

    python scripts/peg_info_uq.py --cases 0 64 --out OUT.npz
"""

import argparse
import ast
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import peg_probe as P
import pose_filters as PF
from contact_gpu import rotvec_to_matrix
from peg_estimator_bench import frames, tol_decision, tol_mass
from peg_loss_landscape import BENCH, replay
from peg_probe_bench import CHI2_GAP, IDENTIFIABLE, PRIOR_PRECISION, rows_at
from peg_warp_model import PegWarpModel

KEEP = 1024  # posterior particles stored per set
LAPLACE_DRAWS = 4096


def tol_dist(x, est):
    """Distance (N,) of particles x (N, 6), as the truth, from the estimate est (6,), tolerance units."""
    e_t, a_t, _ = frames(x)
    e_e, a_e, R_e = frames(est[None])
    entry = (e_t - est[:3]) @ R_e[0] - torch.as_tensor(P.ENTRY, dtype=x.dtype, device=x.device)
    ang = torch.rad2deg(torch.arccos((a_t * a_e).sum(-1).clamp(-1, 1)))
    return torch.maximum((entry.abs() / P.TOL[0]).amax(-1), ang / P.TOL[1])


def twist_errors(xi):
    """Body twists xi (N, 6) of the truth from the estimate, tolerance units -> the error's distance (N,)."""
    v = xi[:, :3] * P.TOL[0]
    w = torch.deg2rad(xi[:, 3:] * P.TOL[1])
    R = rotvec_to_matrix(w)
    entry = torch.as_tensor(P.ENTRY, dtype=xi.dtype, device=xi.device)
    e = R @ entry + v - entry
    ang = torch.rad2deg(torch.arccos(R[:, 1, 1].clamp(-1, 1)))
    return torch.maximum((e.abs() / P.TOL[0]).amax(-1), ang / P.TOL[1])


def truth_twist(truth, est):
    """Body twist (6,) of the truth from the estimate (first order in translation), tolerance units."""
    Re, Rt = Rotation.from_rotvec(np.deg2rad(est[3:])), Rotation.from_rotvec(np.deg2rad(truth[3:]))
    v = Re.inv().apply(truth[:3] - est[:3])
    w = (Re.inv() * Rt).as_rotvec()
    return np.r_[v / P.TOL[0], np.degrees(w) / P.TOL[1]]


def laplace(model, est, rec, sigma, truth, gen):
    """Fisher information at the estimate (6, 6, with the prior's precision), its P(correct), and the truth's NEES."""
    J = rows_at(model, est, rec, sigma).double()
    F = J.T @ J + torch.diag(torch.as_tensor(PRIOR_PRECISION, dtype=torch.float64, device=J.device))
    L = torch.linalg.cholesky(torch.linalg.inv(F))
    xi = torch.randn(LAPLACE_DRAWS, 6, generator=gen, device=J.device, dtype=torch.float64) @ L.T
    lap_p = float((twist_errors(xi.float()) <= 1).double().mean())
    F5 = F[IDENTIFIABLE][:, IDENTIFIABLE].cpu().numpy()
    ev = np.linalg.eigvalsh(F5)
    t = truth_twist(truth, est)[IDENTIFIABLE]
    return dict(lap_p=lap_p, logdet=float(np.sum(np.log(ev))), mineig=float(ev[0]), nees=float(t @ F5 @ t))


def basins(prob, polished, costs, est):
    """(distinct polished minima within CHI2_GAP of the best, cost gap to the best one more than TOL from est)."""
    order = torch.argsort(costs)
    x, c = polished[order], costs[order].double()
    keep = []
    for i in range(len(x)):
        if not keep or bool((tol_dist(x[torch.as_tensor(keep, device=x.device)], x[i]) > 1).all()):
            keep.append(i)
    n = int(sum(c[i] <= c[0] + CHI2_GAP for i in keep))
    far = tol_dist(x, torch.as_tensor(est, dtype=x.dtype, device=x.device)) > 1
    gap = float(c[far].min() - c[0]) if far.any() else float("inf")
    return n, gap


def one_set(model, truth, rec, hit, sigma, seed, particles):
    prob = PF.Problem(model, rec[hit], sigma, P.PRIOR_BOUND)
    t0 = time.perf_counter()
    out = PF.smc(prob, n=particles, seed=seed)
    x = out["x"]
    best, cost, polished, costs = PF.polish(prob, out)
    ests = {"map": best.cpu().numpy().astype(np.float64), "tol": tol_decision(x, seed)[0].astype(np.float64)}
    row = dict(hits=int(hit.sum()), time=time.perf_counter() - t0, fit=cost / max(1, int(hit.sum())),
               post=x[torch.randperm(len(x), device=x.device)[:KEEP]].cpu().numpy())
    gen = PF.generator(seed + 1)
    tt = torch.as_tensor(truth[None], dtype=torch.float32, device=x.device)
    for name, est in ests.items():
        e = torch.as_tensor(est, dtype=torch.float32, device=x.device)
        err = P.axis_error(truth, est)[0]
        d = tol_dist(x, e)
        d_true = float(tol_dist(tt, e)[0])
        r = dict(est=est, err=err, correct=bool(P.within(err)), p=float((d <= 1).double().mean()),
                 r90=float(torch.quantile(d, 0.9)), pit=float((d <= d_true).double().mean()), dist=d_true)
        r.update(laplace(model, est, rec[hit], sigma, truth, gen))
        r["basins"], r["gap"] = basins(prob, polished, costs, est)
        row[name] = r
    entry, axis, _ = frames(x)
    te, ta, _ = frames(tt)
    q = torch.cat([x, entry, axis[:, [0, 2]]], 1)
    qt = torch.cat([tt, te, ta[:, [0, 2]]], 1)[0]
    row["ranks"] = (q < qt).double().mean(0).cpu().numpy()
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", default=BENCH)
    p.add_argument("--cases", type=int, nargs=2, default=[0, 64], help="range [a, b)")
    p.add_argument("--strategies", nargs="+", default=["random", "fixed", "robust", "adaptive"])
    p.add_argument("--ks", type=int, nargs="+", default=[4, 5, 6, 8, 12])
    p.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.3])
    p.add_argument("--sigma", type=float, nargs="+", default=None, help="per noise level (default: the bench's)")
    p.add_argument("--particles", type=int, default=16384)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    d = np.load(args.records, allow_pickle=True)
    recs, bench_args = d["records"], ast.literal_eval(str(d["args"]))
    sigmas = dict(zip(args.noise, args.sigma)) if args.sigma else dict(zip(bench_args["noise"], bench_args["sigma"]))
    model = PegWarpModel()
    rows = []
    t0 = time.perf_counter()
    for case in range(*args.cases):
        for noise in args.noise:
            for strategy in args.strategies:
                truth, rec_all, hit_all, R = replay(model, recs, bench_args, case, noise, strategy)
                for k in args.ks:
                    if k not in R or not hit_all[:k].any():
                        continue
                    row = dict(case=case, noise=noise, strategy=strategy, k=k, truth=truth, sigma=sigmas[noise])
                    row.update(one_set(model, truth, rec_all[:k], hit_all[:k], sigmas[noise],
                                       1000 * case + int(round(noise * 10)), args.particles))
                    rows.append(row)
        print(f"case {case} done ({time.perf_counter() - t0:.0f} s)", flush=True)
        np.savez(args.out, rows=np.array(rows, dtype=object), args=str(vars(args)))


if __name__ == "__main__":
    main()

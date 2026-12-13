#!/usr/bin/env python3
"""Which estimator localises the hole best from the bench's probe contacts (peg_probe_bench.py), and why the rest fail.

Observation sets: the bench's records replayed (peg_loss_landscape.replay: the same contacts, the same noise draws),
per --strategies and --ks. Every estimator sees the same set; the MAP estimators all end in the same polish
(pose_filters.polish: Gauss-Newton from the 16 best distinct particles), so they differ only in their search.
  smc         tempered SMC, 4096 particles (the bench's, same seed), polished: the most probable pose (MAP)
  smc16k      the same with 16384 particles
  smc-mean    the posterior mean of smc16k's particles
  smc-tol     the pose with the most posterior mass within TOL of it (among smc16k's particles): the Bayes decision
              for 'correct' (0-1 loss on the tolerance box); its mass is the largest P(correct) any estimate can have
  smc-tol4k   the same among smc's 4096 particles
  smc-tol-sig.4, smc-tol-sig.2   smc-tol on the posterior with 0.4 / 0.2 times the likelihood sigma (16384 particles)
  grid        every pose of the 1 mm / 1 deg grid, Gauss-Newton from the 64 best distinct (peg_probe_bench.grid_search)
  multistart  Gauss-Newton from 1024 prior draws, the best
  scaling     Petrovskaya & Khatib's scaling series, polished
  mpf         sequential: the mixture particle filter (half dual) over the contacts in probe order, polished
  smc-sig-lo, smc-sig-hi   smc with half / twice the likelihood sigma
  smc-sig-i   (noise > 0) smc with each contact's own sigma: the pose noise (--noise mm, deg per axis, as
              info_metric_bench.noisy) propagated through the separation's sensitivity to the peg's pose at the true
              contact. An oracle control: does the bench's single sigma cost accuracy?
Per set also the truth's own basin (Gauss-Newton from the truth). An estimate costing more than it (by > SEARCH_GAP) is
a search failure; one that is wrong but costs no more is the data's ambiguity (identifiability).

    python scripts/peg_estimator_bench.py --cases 0 16 --out OUT.npz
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
from peg_loss_landscape import BENCH, replay
from peg_probe_bench import grid_search, probe
from peg_warp_model import PegWarpModel

ESTIMATORS = ["smc", "smc16k", "smc-mean", "smc-tol", "smc-tol4k", "smc-tol-sig.4", "smc-tol-sig.2", "grid",
              "multistart", "scaling", "mpf", "smc-sig-lo", "smc-sig-hi", "smc-sig-i"]
DEFAULT = ["smc", "smc16k", "smc-mean", "smc-tol", "grid", "multistart", "scaling", "mpf", "smc-sig-lo", "smc-sig-hi",
           "smc-sig-i"]
SEARCH_GAP = 1.0  # cost (sum r^2) above the truth's basin counted a search failure
KEEP = 2048  # posterior particles stored per set (smc, smc16k)


def frames(g):
    """Hole poses g (N, 6) -> (bore entry (N, 3), axis (N, 3)) in the robot's frame."""
    R = rotvec_to_matrix(torch.deg2rad(g[:, 3:]))
    entry = torch.as_tensor(P.ENTRY, dtype=g.dtype, device=g.device)
    return R @ entry + g[:, :3], R[:, :, 1], R


def tol_mass(x, cand, chunk=512):
    """Posterior mass within TOL (peg_probe.within of axis_error) of each candidate estimate: particles x (N, 6), equally
    weighted, as the truth; cand (M, 6) as the estimate. Returns (M,)."""
    e_t, a_t, _ = frames(x)
    out = []
    for c in torch.split(cand, chunk):
        _, a_e, R_e = frames(c)
        d = e_t[:, None] - c[None, :, :3]  # (N, M, 3)
        entry = torch.einsum("mba,nmb->nma", R_e, d) - torch.as_tensor(P.ENTRY, dtype=x.dtype, device=x.device)
        cosang = (a_t[:, None] * a_e[None]).sum(-1).clamp(-1, 1)
        ok = (entry.abs() <= P.TOL[0]).all(-1) & (torch.rad2deg(torch.arccos(cosang)) <= P.TOL[1])
        out.append(ok.double().mean(0))
    return torch.cat(out)


def contact_sigmas(model, truth, clean, noise, h=0.01):
    """Per-contact separation std (k,): pose noise of std noise (mm per axis; deg per axis about the world axes, the
    peg frame's origin fixed) through the separation's central-difference gradient at the clean contact pose."""
    g = torch.as_tensor(truth[None], dtype=torch.float32, device=model.device)
    grads = []
    for a in range(6):
        pair = []
        for s in (h, -h):
            q = clean.copy()
            if a < 3:
                q[:, a] += s
            else:
                turn = Rotation.from_rotvec(np.deg2rad(s) * np.eye(3)[a - 3])
                q[:, 3:] = (turn * Rotation.from_quat(q[:, 3:], scalar_first=True)).as_quat(scalar_first=True)
            pair.append(model.fast_separations(g, model.hook_points(q))[0].double().cpu().numpy())
        grads.append((pair[0] - pair[1]) / (2 * h))
    return noise * np.linalg.norm(np.array(grads), axis=0)


def map_of(prob, out):
    best, cost, _, _ = PF.polish(prob, out)
    return best


def tol_decision(x, seed, m=4096):
    """The candidate (of m of the particles x) with the most mass within TOL: (pose (6,), its mass)."""
    cand = x[torch.randperm(len(x), generator=PF.generator(seed), device=x.device)[:m]]
    mass = tol_mass(x, cand)
    b = int(torch.argmax(mass))
    return cand[b].cpu().numpy(), {"mass": float(mass[b])}


def run_set(model, prob, truth, rec, hit, clean, noise, sigma, seed, estimators):
    """Every estimator on one observation set: {name: dict(est, time, extras)}."""
    res = {}

    def timed(name, fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        est, extra = fn()
        torch.cuda.synchronize()
        res[name] = dict(est=np.asarray(est, np.float64), time=time.perf_counter() - t0, **extra)

    post = {}

    def smc_n(n):
        def fn():
            out = PF.smc(prob, n=n, seed=seed)
            post[n] = out["x"]
            return map_of(prob, out).cpu().numpy(), {}
        return fn

    if {"smc", "smc-tol4k"} & set(estimators):
        timed("smc", smc_n(4096))
    if {"smc16k", "smc-mean", "smc-tol"} & set(estimators):
        timed("smc16k", smc_n(16384))
    if "smc-mean" in estimators:
        res["smc-mean"] = dict(est=post[16384].mean(0).cpu().numpy().astype(np.float64), time=res["smc16k"]["time"])
    if "smc-tol" in estimators:
        timed("smc-tol", lambda: tol_decision(post[16384], seed))
    if "smc-tol4k" in estimators:
        timed("smc-tol4k", lambda: tol_decision(post[4096], seed))
    for name, f in (("smc-tol-sig.4", 0.4), ("smc-tol-sig.2", 0.2)):
        if name in estimators:
            p2 = PF.Problem(model, rec[hit], sigma * f, P.PRIOR_BOUND)
            timed(name, lambda p2=p2: tol_decision(PF.smc(p2, n=16384, seed=seed)["x"], seed))
    if "grid" in estimators:
        timed("grid", lambda: (grid_search(prob, 1.0, 64)[0], {}))
    if "multistart" in estimators:
        def fn():
            out = PF.multistart(prob, n=1024, seed=seed)
            return out["x"][int(torch.argmin(out["cost"]))].cpu().numpy(), {}
        timed("multistart", fn)
    if "scaling" in estimators:
        timed("scaling", lambda: (map_of(prob, PF.scaling_series(prob, n=4096, seed=seed)).cpu().numpy(), {}))
    if "mpf" in estimators:
        def fn():
            steps = [(i, rec[hit][i:i + 1]) for i in range(int(hit.sum()))]
            out = PF.sequential(model, steps, sigma, P.PRIOR_BOUND, kind="mpf", n=4096, phi=0.5, seed=seed,
                                checkpoints=[len(steps)])[len(steps)]
            x = out["x"][PF.resample(out["logw"], PF.generator(seed))]
            return map_of(prob, {"x": x, "ll": prob.loglik(x)}).cpu().numpy(), {}
        timed("mpf", fn)
    for name, f in (("smc-sig-lo", 0.5), ("smc-sig-hi", 2.0)):
        if name in estimators:
            p2 = PF.Problem(model, rec[hit], sigma * f, P.PRIOR_BOUND)
            timed(name, lambda p2=p2: (map_of(p2, PF.smc(p2, n=4096, seed=seed)).cpu().numpy(), {}))
    if "smc-sig-i" in estimators and noise > 0:
        p2 = PF.Problem(model, rec[hit], 1.0, P.PRIOR_BOUND)
        sig = contact_sigmas(model, truth, clean[hit], noise)
        p2.sigma = torch.as_tensor(sig, dtype=torch.float32, device=model.device)
        timed("smc-sig-i", lambda: (map_of(p2, PF.smc(p2, n=4096, seed=seed)).cpu().numpy(), {"sigmas": sig}))
    return res, post


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", default=BENCH)
    p.add_argument("--cases", type=int, nargs=2, default=[0, 16], help="range [a, b)")
    p.add_argument("--strategies", nargs="+", default=["random", "fixed", "robust", "adaptive"])
    p.add_argument("--ks", type=int, nargs="+", default=[5, 6, 12])
    p.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.3])
    p.add_argument("--estimators", nargs="+", default=DEFAULT, choices=ESTIMATORS)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    d = np.load(args.records, allow_pickle=True)
    recs, bench_args = d["records"], ast.literal_eval(str(d["args"]))
    model = PegWarpModel()
    rows = []
    t0 = time.perf_counter()
    for case in range(*args.cases):
        for noise in args.noise:
            sigma = dict(zip(bench_args["noise"], bench_args["sigma"]))[noise]
            for strategy in args.strategies:
                truth, rec_all, hit_all, R = replay(model, recs, bench_args, case, noise, strategy)
                clean_all = probe(model, truth, R[max(R)]["actions"])[1]
                for k in args.ks:
                    if k not in R:
                        continue
                    rec, hit, clean = rec_all[:k], hit_all[:k], clean_all[:k]
                    row = dict(case=case, noise=noise, strategy=strategy, k=k, hits=int(hit.sum()), truth=truth)
                    if not hit.any():
                        rows.append(row)
                        continue
                    prob = PF.Problem(model, rec[hit], sigma, P.PRIOR_BOUND)
                    seed = 1000 * case + int(round(noise * 10))
                    gt = torch.as_tensor(truth[None], dtype=torch.float32, device=model.device)
                    tm, c_tm, _ = PF.gauss_newton(prob, gt, iters=30)
                    row.update(L_truth=float((prob.residuals(gt).double() ** 2).sum()), tm=tm[0].cpu().numpy(),
                               L_tm=float(c_tm[0]), err_tm=P.axis_error(truth, tm[0].cpu().numpy())[0])
                    res, post = run_set(model, prob, truth, rec, hit, clean, noise, sigma, seed, args.estimators)
                    for name, r in res.items():
                        g = torch.as_tensor(r["est"][None], dtype=torch.float32, device=model.device)
                        r["L"] = float((prob.residuals(g).double() ** 2).sum())
                        r["err"] = P.axis_error(truth, r["est"])[0]
                        r["correct"] = bool(P.within(r["err"]))
                    for n, name in ((4096, "smc"), (16384, "smc16k")):
                        if n in post and name in res:
                            x = post[n]
                            res[name]["p_correct"] = float(tol_mass(x, torch.as_tensor(
                                res[name]["est"][None], dtype=torch.float32, device=model.device))[0])
                            res[name]["post"] = x[torch.randperm(len(x), device=x.device)[:KEEP]].cpu().numpy()
                    bench = R[k]
                    row.update(res=res, bench_correct=bench["correct"], bench_est=bench["est"])
                    rows.append(row)
        print(f"case {case} done ({time.perf_counter() - t0:.0f} s)", flush=True)
        np.savez(args.out, rows=np.array(rows, dtype=object), args=str(vars(args)))


if __name__ == "__main__":
    main()

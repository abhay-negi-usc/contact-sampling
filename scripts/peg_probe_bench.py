#!/usr/bin/env python3
"""Probe strategies for localising the hole with the held peg (peg_probe.py's world, peg_warp_model.py's contact
model), scored by the batch SMC of pose_filters.py and by an exhaustive grid search.

Cases: --cases hole poses drawn uniformly within +-PRIOR_BOUND. Every strategy picks K probes from the same action
family (peg_probe.action_lines: aim point and approach, the peg upright in the believed frame), executed as guarded
moves against the true hole; the recorded contact pose takes hook-pose noise --noise (mm and deg per axis, as
info_metric_bench.noisy), the likelihood sigma --sigma. Candidates: --candidates uniform actions whose probe touches
the hole at the believed pose.

strategies
  random     uniform over the candidates
  fixed      greedy D-optimal at the believed pose (the Fisher information of the probes' contacts there, whitened,
             tolerance units, from the prior's precision): one plan for every case, a function of the geometry alone
  robust     greedy Bayesian D-optimal over --prior-draws hole poses from the prior: each candidate's probe simulated
             at every draw (its contact's row there, or a miss), the plan maximising the mean log det of the draws'
             Fisher information (Chaloner & Verdinelli 1995); one plan, still made before any contact
  adaptive   the first probe as fixed; after each probe the SMC estimate, and the next probe greedy D-optimal there
             (probe_design.py's rule, re-planned per probe)
estimators
  smc        tempered SMC (4096 particles) and polish: the estimate, P(correct) (posterior mass within TOL of it)
  grid       every pose of a --grid-step mm / deg grid over the prior box (11^6 at 1 mm / 1 deg), Gauss-Newton from the
             --grid-starts best distinct ones: the exhaustive answer, and how many distinct minima lie within
             CHI2_GAP of the best (posterior modes the data leave)
Per record also the Fisher eigenvalues at the truth of the identifiable 5 directions (the turn about the hole's axis
excluded: its row is zero), tolerance units.

    python scripts/peg_probe_bench.py --out OUT.npz --cases 64
"""

import argparse
import itertools
import time

import numpy as np
import torch

import peg_probe as P
import pose_filters as PF
from info_metric_bench import noisy
from peg_warp_model import PegWarpModel

IDENTIFIABLE = [0, 1, 2, 3, 5]  # body twists; 4 (the turn about the hole's y axis) carries no information
CHI2_GAP = 9.21  # cost above the best still counted a mode (chi^2_2 99%)
PRIOR_STD = np.r_[P.PRIOR_BOUND[:3] / np.sqrt(3) / P.TOL[0], P.PRIOR_BOUND[3:] / np.sqrt(3) / P.TOL[1]]  # tolerance units
PRIOR_PRECISION = 1.0 / PRIOR_STD ** 2
UPRIGHT = torch.tensor([1.0, 0.0, 0.0, 0.0])


def probe(model, g, actions, noise=0.0, rng=None):
    """Probes of actions (B, 4) against holes at g (B, 6): (recorded poses (B, 7), clean contact poses (B, 7),
    contact (B,) bool)."""
    start, d = P.action_lines(torch.as_tensor(actions, dtype=torch.float32, device=model.device))
    sp = torch.cat([start, UPRIGHT.to(model.device).expand(len(start), 4)], -1)
    s, hit = model.guarded(torch.as_tensor(g, dtype=torch.float32, device=model.device).expand(len(start), 6), sp, d,
                           2 * P.BACK)
    clean = sp.clone()
    clean[:, :3] = start + s[:, None] * d
    clean = clean.cpu().numpy().astype(np.float64)
    hit = hit.cpu().numpy()
    rec = clean.copy()
    if noise > 0 and hit.any():
        rec[hit] = noisy(clean[hit], noise, rng)
    return rec, clean, hit


def rows_at(model, g, poses, sigma):
    """Whitened rows (k, 6) of contact poses (k, 7) at the hole pose g (6)."""
    if not len(poses):
        return torch.zeros(0, 6, device=model.device)
    J, _ = model.rows(torch.as_tensor(g, dtype=torch.float32).expand(len(poses), 6), poses)
    return J / sigma


def greedy(F, Jc, n, exclude=()):
    """Greedy D-optimal picks of n candidates (rows Jc (C, 6), whitened) from information F (6, 6)."""
    F, out = F.clone(), []
    for _ in range(n):
        gain = torch.einsum("ka,ab,kb->k", Jc, torch.linalg.inv(F), Jc)
        gain[list(out) + list(exclude)] = -1
        b = int(torch.argmax(gain))
        out.append(b)
        F += torch.outer(Jc[b], Jc[b])
    return out


def robust_plan(model, actions, n, draws, sigma, rng):
    """Greedy Bayesian D-optimal plan of n of the candidate actions over prior draws (module docstring)."""
    G = rng.uniform(-1, 1, (draws, 6)) * P.PRIOR_BOUND
    C = len(actions)
    J = torch.zeros(draws, C, 6, device=model.device)
    for m, g in enumerate(G):
        _, clean, hit = probe(model, g, actions)
        if hit.any():
            J[m, torch.as_tensor(hit, device=model.device)] = rows_at(model, g, clean[hit], sigma)
    F = torch.diag(torch.as_tensor(PRIOR_PRECISION, dtype=torch.float32, device=model.device)).expand(draws, 6, 6).clone()
    out = []
    for _ in range(n):
        q = torch.einsum("mka,mab,mkb->mk", J, torch.linalg.inv(F), J)
        gain = torch.log1p(q).mean(0)
        gain[out] = -1
        b = int(torch.argmax(gain))
        out.append(b)
        F += torch.einsum("ma,mb->mab", J[:, b], J[:, b])
    return out


def grid_search(prob, step, starts):
    """Exhaustive grid over the prior box, then Gauss-Newton from the best distinct poses: (best (6,), its cost,
    number of distinct minima within CHI2_GAP of it)."""
    axes = [np.arange(-b, b + 1e-9, step) for b in P.PRIOR_BOUND]
    G = torch.as_tensor(np.array(list(itertools.product(*axes))), dtype=torch.float32, device=prob.dev)
    cost = torch.cat([(prob.residuals(G[a:a + 2 ** 18]).double() ** 2).sum(-1) for a in range(0, len(G), 2 ** 18)])
    idx = PF.distinct_best(G, -cost, starts)
    x, c, _ = PF.gauss_newton(prob, G[idx], iters=30)
    b = int(torch.argmin(c))
    near = x[c <= c[b] + CHI2_GAP].cpu().numpy().astype(np.float64)
    modes = []  # distinct up to the turn about the axis: some coordinate of the axis error beyond TOL
    for m in near:
        if not any(P.within(P.axis_error(m, q)[0]) for q in modes):
            modes.append(m)
    return x[b].cpu().numpy().astype(np.float64), float(c[b]), len(modes)


def evaluate(model, truth, rec, clean, hit, sigma, seed, grid_step, grid_starts):
    out = {"hits": int(hit.sum())}
    lam = np.zeros(5)
    if hit.any():
        J = rows_at(model, truth, clean[hit], sigma).double().cpu().numpy()
        F = J.T @ J
        lam = np.linalg.eigvalsh(F[np.ix_(IDENTIFIABLE, IDENTIFIABLE)])
    out["lam"] = lam
    if not hit.any():
        out.update(err=np.full(4, np.nan), correct=False, p_correct=0.0, grid_err=np.full(4, np.nan),
                   grid_correct=False, grid_modes=0)
        return out
    prob = PF.Problem(model, rec[hit], sigma, P.PRIOR_BOUND)
    t0 = time.perf_counter()
    res = PF.smc(prob, n=4096, seed=seed)
    best, _, _, _ = PF.polish(prob, res)
    est = best.cpu().numpy().astype(np.float64)
    out["smc_time"], out["smc_stages"] = time.perf_counter() - t0, res["stages"]
    err = P.axis_error(truth, est)[0]
    x = res["x"].cpu().numpy().astype(np.float64)
    out.update(est=est, err=err, correct=bool(P.within(err)),
               p_correct=float(np.mean(P.within(P.axis_error(x, np.broadcast_to(est, x.shape))))))
    if grid_step:
        t0 = time.perf_counter()
        gb, _, modes = grid_search(prob, grid_step, grid_starts)
        ge = P.axis_error(truth, gb)[0]
        out.update(grid_est=gb, grid_err=ge, grid_correct=bool(P.within(ge)), grid_modes=modes,
                   grid_time=time.perf_counter() - t0, grid_vs_smc=P.axis_error(gb, est)[0])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--cases", type=int, default=64)
    p.add_argument("--probes", type=int, default=12)
    p.add_argument("--at", type=int, nargs="+", default=[4, 5, 6, 8, 12],
                   help="probe counts scored (adaptive: every count, by SMC)")
    p.add_argument("--grid-at", type=int, nargs="+", default=[6, 12], help="probe counts also searched by the grid")
    p.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.3])
    p.add_argument("--sigma", type=float, nargs="+", default=[0.05, 0.33])
    p.add_argument("--candidates", type=int, default=20000)
    p.add_argument("--prior-draws", type=int, default=128)
    p.add_argument("--strategies", nargs="+", default=["random", "fixed", "robust", "adaptive"])
    p.add_argument("--grid-step", type=float, default=1.0, help="0: no grid search")
    p.add_argument("--grid-starts", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    model = PegWarpModel()
    dev = model.device
    rng = np.random.default_rng(args.seed)
    acts = rng.uniform(-1, 1, (args.candidates, 4))
    _, clean0, hit0 = probe(model, np.zeros(6), acts)
    acts, clean0 = acts[hit0], clean0[hit0]
    truths = rng.uniform(-1, 1, (args.cases, 6)) * P.PRIOR_BOUND
    print(f"{len(acts)} of {args.candidates} candidate probes touch the hole at the believed pose", flush=True)
    F0 = torch.diag(torch.as_tensor(PRIOR_PRECISION, dtype=torch.float32, device=dev))
    plans = {}
    for noise, sigma in zip(args.noise, args.sigma):
        J0 = rows_at(model, np.zeros(6), clean0, sigma)
        plans[("fixed", sigma)] = greedy(F0, J0, args.probes)
        if "robust" in args.strategies:
            t0 = time.perf_counter()
            plans[("robust", sigma)] = robust_plan(model, acts, args.probes, args.prior_draws, sigma,
                                                   np.random.default_rng(args.seed + 1))
            print(f"robust plan (sigma {sigma}) in {time.perf_counter() - t0:.0f} s", flush=True)
    recs = []
    for case, truth in enumerate(truths):
        t0 = time.perf_counter()
        for (noise, sigma), strat in itertools.product(zip(args.noise, args.sigma), args.strategies):
            seed = 1000 * case + int(round(noise * 10))
            r = np.random.default_rng(seed + 17)
            if strat in ("random", "fixed", "robust"):
                pick = (r.choice(len(acts), args.probes, replace=False) if strat == "random"
                        else plans[(strat, sigma)])
                rec, clean, hit = probe(model, truth, acts[pick], noise, r)
                for k in args.at:
                    out = evaluate(model, truth, rec[:k], clean[:k], hit[:k], sigma, seed,
                                   args.grid_step if k in args.grid_at else 0, args.grid_starts)
                    recs.append({"case": case, "truth": truth, "noise": noise, "strategy": strat, "k": k,
                                 "actions": acts[pick[:k]], **out})
                continue
            # adaptive: the first probe as fixed, then D-optimal at the SMC estimate after each probe
            picks, R, C, H = [plans[("fixed", sigma)][0]], [], [], []
            for k in range(1, args.probes + 1):
                rec, clean, hit = probe(model, truth, acts[picks[-1:]], noise, r)
                R.append(rec[0]), C.append(clean[0]), H.append(hit[0])
                out = evaluate(model, truth, np.array(R), np.array(C), np.array(H), sigma, seed,
                               args.grid_step if k in args.grid_at else 0, args.grid_starts)
                recs.append({"case": case, "truth": truth, "noise": noise, "strategy": strat, "k": k,
                             "actions": acts[picks], **out})
                if k == args.probes:
                    break
                est = out.get("est", np.zeros(6))
                _, ce, he = probe(model, est, acts)
                Jc = torch.zeros(len(acts), 6, device=dev)
                Jc[torch.as_tensor(he, device=dev)] = rows_at(model, est, ce[he], sigma)
                Jd = rows_at(model, est, np.array(R)[np.array(H)], sigma)
                F = F0 + Jd.T @ Jd
                picks.append(greedy(F, Jc, 1, exclude=picks)[0])
        print(f"case {case} done ({time.perf_counter() - t0:.0f} s)", flush=True)
        np.savez(args.out, records=np.array(recs, dtype=object), args=str(vars(args)))


if __name__ == "__main__":
    main()

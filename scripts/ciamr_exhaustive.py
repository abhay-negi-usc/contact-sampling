#!/usr/bin/env python3
"""Exhaustive search of CIAMR's objective (ciamr_warp.Objective) on ciamr_bench.py's trials, for the anatomy of its
errors and a multi-basin uncertainty model. Per trial (hypotheses X = Exp(xi), trial frame):

  grid       J on a 6-D grid over the prior's 3-sigma box (STEP, BOX; the bench's prior SD), its local minima (min
             over the 3^6 neighbourhood) the seeds
  basins     batched pattern search (3^6 moves, the step halved when the centre is best) from the best SEEDS grid
             minima, then basin hopping at the reference's scale (polish), deduplicated (a symmetry axis ignored):
             the distinct local minima, X_g the lowest; the same descent from the truth (its basin's bottom L*) and
             from CIAMR-full's and CIAMR-isotropic's estimates (L_c; the bench's runs)
  barriers   the highest J on the straight segment between L* and each other bottom (same basin if no barrier)
  posterior  per temperature T: p(X) ~ exp(-J / 2T) as a mixture over the competitive basins (J_m - J_g <= 2T DJ_MAX,
             at most MAX_BASINS), each by adaptive importance sampling (Student-t proposals, ROUNDS rounds); basins
             whose centres fall within 2 SD of a heavier one merged. Summaries: weights, means, covariances, ESS;
             P(correct) of X_g, of the heaviest basin's mean and of CIAMR-full's estimate per tolerance
             (ciamr_uq.TOLS); the truth's HPD level (posterior mass with J below J(X*)); THIN posterior draws; the
             truth basin sampled alike (for its shape, not the posterior)

Writes OUT (npz rows). --seeds RUN.npz descends from an earlier run's bottoms instead of a grid (another reference,
--ref-set, with the same online contacts; or --objective exact); --posterior-only reuses its bottoms outright.
--n-contacts N keeps each trial's first N online contacts (sparse contact, CIAMR-full re-run on them).

    python scripts/ciamr_exhaustive.py --geometry peg --conditions nominal --out OUT.npz
"""

import argparse
import math
import time

import numpy as np
import torch

import ciamr as C
from ciamr_bench import PRIOR_SD, errors, trial_inputs
from ciamr_uq import TOLS, errors_many
from ciamr_warp import Objective

STEP = (0.002, math.radians(2))
BOX = 3.0  # prior SDs
SEEDS = 64
DJ_MAX = 10.0
MAX_BASINS = 8
ROUNDS = 5
DRAWS = 8192
NU = 5.0
THIN = 512
POLISH_ROUNDS = 2
POLISH_DRAWS = 65536
OFFSETS = torch.cartesian_prod(*[torch.tensor([-1.0, 0.0, 1.0])] * 6)
CENTRE = int(torch.nonzero((OFFSETS == 0).all(1))[0])


def grid(prior_sd):
    axes = []
    for i, sd in enumerate(prior_sd):
        h = STEP[i >= 3]
        n = int(BOX * sd / h)
        axes.append(torch.arange(-n, n + 1, dtype=torch.float32) * h)
    return axes


def local_minima(J):
    """Mask of grid points no higher than any of their 3^6 - 1 neighbours (separable min filter)."""
    m = J.clone()
    for d in range(J.dim()):
        for s in (1, -1):
            r = torch.roll(m, s, d)
            r.index_fill_(d, torch.tensor([0 if s == 1 else J.shape[d] - 1], device=J.device), float("inf"))
            m = torch.minimum(m, r)
    return J <= m


def descend(obj, Z, xi, step, tol=2.5e-3, iters=200):
    """Batched pattern search from xi (B, 6) with initial steps step (6,): returns bottoms (B, 6), J (B,)."""
    dev = obj.tdev
    xi = torch.as_tensor(xi, dtype=torch.float32, device=dev).clone()
    h = torch.as_tensor(step, dtype=torch.float32, device=dev).repeat(len(xi), 1)
    O = OFFSETS.to(dev)
    stop = h[0] * tol
    J = obj.cost(xi, Z)
    for _ in range(iters):
        live = (h > stop).any(1)
        if not live.any():
            break
        cand = xi[live, None] + O[None] * h[live, None]
        Jc = obj.cost(cand.reshape(-1, 6), Z).reshape(len(cand), -1)
        b = Jc.argmin(1)
        moved = b != CENTRE
        idx = torch.nonzero(live).squeeze(1)
        xi[idx[moved]] = cand[moved, b[moved]]
        J[idx[moved]] = Jc[moved, b[moved]]
        h[idx[~moved]] *= 0.5
    return xi, J


def dedupe(xi, J, free=(), tol=(5e-5, math.radians(0.05))):
    """Distinct bottoms, lowest J first: the same bottom if their relative pose is within tol, its components free (a
    symmetry axis) ignored. Relative, not the twists' difference: in the twist chart two poses a spin apart differ
    in translation as well."""
    order = np.argsort(J)
    rot = [i for i in range(3, 6) if i not in free]
    X = C.se3_exp(np.asarray(xi, float))
    keep = []
    for i in order:
        d = C.se3_log(C.se3_inv(X[i]) @ X[keep]) if keep else np.zeros((0, 6))
        if np.all((np.abs(d[:, :3]).max(1) > tol[0]) | (np.abs(d[:, rot]).max(1) > tol[1])):
            keep.append(i)
    return np.array(keep, int)


def polish(obj, Z, xi, J, scale, gen, free, rounds=POLISH_ROUNDS, n=POLISH_DRAWS, top=32, best=8):
    """Basin hopping at the reference's scale: Gaussian perturbations (SD scale) of the best distinct bottoms, the
    lowest top of them descended, merged with the bottoms so far. Returns all bottoms (numpy) and J."""
    dev = obj.tdev
    xi, J = torch.as_tensor(xi, device=dev), torch.as_tensor(J, device=dev)
    s = torch.as_tensor(scale, dtype=torch.float32, device=dev)
    for _ in range(rounds):
        k = dedupe(xi.cpu().numpy(), J.cpu().numpy(), free)[:best]
        base = xi[k]
        pert = (base[:, None] + torch.randn(len(base), n // len(base), 6, generator=gen, device=dev) * s).reshape(-1, 6)
        Jp = obj.cost(pert, Z)
        b2, J2 = descend(obj, Z, pert[torch.argsort(Jp)[:top]], scale)
        xi, J = torch.cat([xi, b2]), torch.cat([J, J2])
    return xi.cpu().numpy(), J.cpu().numpy()


def barrier(obj, Z, a, b, n=33):
    t = torch.linspace(0, 1, n, device=obj.tdev)[:, None]
    a, b = (torch.as_tensor(v, dtype=torch.float32, device=obj.tdev) for v in (a, b))
    return float(obj.cost(a + t * (b - a), Z).max())


def t_logpdf(z, nu=NU):
    d = z.shape[-1]
    return (math.lgamma((nu + d) / 2) - math.lgamma(nu / 2) - d / 2 * math.log(nu * math.pi)
            - (nu + d) / 2 * torch.log1p((z ** 2).sum(-1) / nu))


def sample_basins(obj, Z, centres, T, J_ref, init_sd, gen):
    """Adaptive importance sampling of exp(-J / 2T) around each centre (B, 6): per basin the final samples (n, 6), J,
    normalised weights, log evidence, mean, covariance, ESS."""
    dev = obj.tdev
    B = len(centres)
    mu = torch.as_tensor(centres, dtype=torch.float32, device=dev)
    L = torch.diag(torch.as_tensor(init_sd, dtype=torch.float32, device=dev)).repeat(B, 1, 1)
    for r in range(ROUNDS):
        n = DRAWS * (2 if r == ROUNDS - 1 else 1)
        z = torch.randn(B, n, 6, generator=gen, device=dev)
        u = torch.randn(B, n, int(NU), generator=gen, device=dev).square().sum(-1, keepdim=True) / NU
        zt = z / u.sqrt()
        x = mu[:, None] + torch.einsum("bij,bnj->bni", L, zt)
        J = obj.cost(x.reshape(-1, 6), Z).reshape(B, n)
        logq = t_logpdf(zt) - torch.logdet(L)[:, None]
        logw = -(J.double() - J_ref) / (2 * T) - logq.double()
        lz = torch.logsumexp(logw, 1) - math.log(n)
        w = torch.softmax(logw, 1).float()
        mean = torch.einsum("bn,bni->bi", w, x)
        d = x - mean[:, None]
        cov = torch.einsum("bn,bni,bnj->bij", w, d, d)
        if r < ROUNDS - 1:
            floor = torch.diag(torch.as_tensor(init_sd, dtype=torch.float32, device=dev) ** 2) * 1e-3
            L = torch.linalg.cholesky(1.5 * cov + floor)
            mu = mean
    ess = 1 / (w.double() ** 2).sum(1)
    return x, J, w, lz, mean, cov, ess


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", required=True, choices=list(TOLS))
    p.add_argument("--contacts", default="/media/rp/Elements1/abhay_ws/contact-sampling/ciamr")
    p.add_argument("--set", help="contact set (online poses; default the geometry)")
    p.add_argument("--ref-set", help="reference set's file stem (default --set)")
    p.add_argument("--conditions", nargs="+", required=True)
    p.add_argument("--trials", type=int, nargs=2, default=[0, 50])
    p.add_argument("--alpha", type=float, default=0.55)
    p.add_argument("--isotropic", action="store_true", help="the isotropic variant's metric (and alpha 1)")
    p.add_argument("--K", type=int, default=C.Config().K, help="neighbours of the local covariances")
    p.add_argument("--objective", choices=["ciamr", "exact"], default="ciamr",
                   help="exact: ciamr_exact.ExactObjective (sum of squared separations, mm^2; needs --seeds)")
    p.add_argument("--temps", type=float, nargs="+", default=[0.25, 0.35, 0.5, 0.7, 1, 1.4, 2, 2.8, 4])
    p.add_argument("--seeds", help="an earlier run: descend from its bottoms instead of a grid")
    p.add_argument("--no-posterior", action="store_true")
    p.add_argument("--posterior-only", action="store_true", help="reuse --seeds' bottoms; only the posterior")
    p.add_argument("--max-basins", type=int, default=MAX_BASINS)
    p.add_argument("--n-contacts", type=int, help="only each trial's first n online contacts (CIAMR-full re-run)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bench", default="/media/rp/Elements1/abhay_ws/contact-sampling/ciamr/runs")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    name = args.set or args.geometry
    d = np.load(f"{args.contacts}/{name}.npz")
    dref = np.load(f"{args.contacts}/{args.ref_set or name}.npz")
    axis, sym = int(d["axis"]), d["sym_axis"]
    prior_sd = C.axial(PRIOR_SD, axis)
    cfg = C.replace(C.Config(), K=args.K)
    if args.objective == "exact":
        from ciamr_exact import ExactObjective
        obj = ExactObjective(args.geometry)
    else:
        obj = Objective(C.Reference(dref["ref"], cfg, axis, isotropic=args.isotropic),
                        1.0 if args.isotropic else args.alpha)
    tols = TOLS[args.geometry]
    axes = grid(prior_sd)
    shape = [len(a) for a in axes]
    G = torch.cartesian_prod(*axes).cuda() if not args.seeds else None
    step0 = np.r_[[STEP[0] / 2] * 3, [STEP[1] / 2] * 3]
    init_sd = np.r_[[7e-4] * 3, [math.radians(0.7)] * 3]
    free = [3 + int(np.argmax(np.abs(sym)))] if np.any(sym) else []
    init_sd[free] = math.radians(5)
    prev = {}
    if args.seeds:
        for r in np.load(args.seeds, allow_pickle=True)["rows"]:
            prev[(r["condition"], r["trial"])] = r
    solver = C.make(dref["ref"], "full", axis) if args.n_contacts else None
    gen = torch.Generator(device="cuda")
    rows, t0 = [], time.perf_counter()
    print(f"grid {shape} = {int(np.prod(shape))} hypotheses", flush=True)
    for condition in args.conditions:
        try:
            bench = {(r["trial"], r["method"]): r["X"]
                     for r in np.load(f"{args.bench}/{name}_{condition}.npz", allow_pickle=True)["rows"]}
        except FileNotFoundError:
            bench = {}
        for n in range(*args.trials):
            X_true, Z, seed = trial_inputs(d["online"][n][:args.n_contacts], condition, n, args.seed)
            gen.manual_seed(int(1e6 * args.seed + 1e3 * n + len(condition)))
            xi_true = C.se3_log(X_true)
            if solver:
                est = {"ciamr-full": C.se3_log(solver.run(Z, np.eye(4), prior_sd, np.random.default_rng(seed))[0])}
            else:
                est = {m: C.se3_log(bench[(n, m)]) for m in ("ciamr-full", "ciamr-isotropic") if (n, m) in bench}
            if args.posterior_only:
                r0 = prev[(condition, n)]
                minima, truth, ests = r0["minima"], r0["truth"], r0["estimates"]
                grid_info = {k: r0[k] for k in ("grid_min", "n_local_minima") if k in r0}
                sb = np.array([truth["bottom"]])
            else:
                if args.seeds:
                    r0 = prev[(condition, n)]
                    seeds = np.array([b["xi"] for b in r0["minima"]])
                    grid_info = {}
                else:
                    J = obj.cost(G, Z).reshape(shape)
                    mask = local_minima(J)
                    Jm = J[mask]
                    order = torch.argsort(Jm)[:SEEDS]
                    seeds = G[mask.reshape(-1)][order].cpu().numpy()
                    grid_info = dict(grid_min=float(Jm.min()), n_local_minima=int(mask.sum()))
                bot, Jb = descend(obj, Z, seeds, step0 * 2)
                bot, Jb = polish(obj, Z, bot, Jb, init_sd, gen, free)
                keep = dedupe(bot, Jb, free)
                minima = [dict(xi=bot[i], J=float(Jb[i])) for i in keep[:16]]
                starts = np.array([xi_true] + list(est.values()))
                sb, sJ = descend(obj, Z, starts, step0)
                sb, sJ = sb.cpu().numpy(), sJ.cpu().numpy()
                truth = dict(xi=xi_true, J=float(obj.cost(xi_true[None], Z)[0]), bottom=sb[0], J_bottom=float(sJ[0]))
                ests = {}
                for i, m in enumerate(est):
                    ests[m] = dict(xi=est[m], J=float(obj.cost(est[m][None], Z)[0]), bottom=sb[1 + i],
                                   J_bottom=float(sJ[1 + i]), barrier_to_truth_bottom=barrier(obj, Z, sb[1 + i], sb[0]))
                for b in minima:
                    b["barrier_to_truth_bottom"] = barrier(obj, Z, b["xi"], sb[0])
            X_g = C.se3_exp(minima[0]["xi"].astype(float))
            post = {}
            if not args.no_posterior:
                J_g = minima[0]["J"]
                refs = {"map": X_g}
                if "ciamr-full" in est:
                    refs["ciamr-full"] = C.se3_exp(est["ciamr-full"])
                for T in args.temps:
                    cand = [b for b in minima if b["J"] - J_g <= 2 * T * DJ_MAX][:args.max_basins]
                    x, Jx, w, lz, mean, cov, ess = sample_basins(obj, Z, np.array([b["xi"] for b in cand]), T, J_g,
                                                                 init_sd, gen)
                    # merge basins whose centres lie within 2 SD of a heavier basin's samples
                    order = torch.argsort(lz, descending=True).tolist()
                    kept = []
                    for i in order:
                        if all(float((mean[i] - mean[k]) @ torch.linalg.solve(cov[k], mean[i] - mean[k])) > 4
                               for k in kept):
                            kept.append(i)
                    pi = torch.softmax(lz[kept], 0).float()
                    X_mean = C.se3_exp(mean[kept[0]].cpu().numpy().astype(float))
                    refs["mean"] = X_mean
                    Xs = x[kept].reshape(-1, 6).cpu().numpy().astype(float)
                    ws = (pi[:, None] * w[kept]).reshape(-1).cpu().numpy().astype(float)
                    Js = Jx[kept].reshape(-1).cpu().numpy()
                    good = ws > 1e-9 * ws.max()
                    keep_s = C.systematic(ws / ws.sum(), THIN, start=float(torch.rand(1, generator=gen,
                                                                                     device="cuda")) / THIN)
                    Xh = C.se3_exp(Xs[good])
                    pc = {}
                    for rname, E in refs.items():
                        e = errors_many(Xh, E, sym)
                        pc[rname] = {k: float(ws[good] @ f(e)) for k, f in tols.items()}
                    tb = sample_basins(obj, Z, sb[:1], T, J_g, init_sd, gen)
                    post[T] = dict(weights=pi.cpu().numpy(), log_evidence=lz[kept].cpu().numpy(),
                                   means=mean[kept].cpu().numpy(), covs=cov[kept].cpu().numpy(),
                                   ess=ess[kept].cpu().numpy(), n_candidates=len(cand), p=pc,
                                   hpd_truth=float(ws[Js < truth["J"]].sum()),
                                   err_mean=errors(X_true, X_mean, sym),
                                   sample=dict(xi=Xs[keep_s].astype(np.float32), J=Js[keep_s]),
                                   truth_basin=dict(mean=tb[4][0].cpu().numpy(), cov=tb[5][0].cpu().numpy(),
                                                    ess=float(tb[6][0]), log_evidence=float(tb[3][0])))
            err_g = errors(X_true, X_g, sym)
            rows.append(dict(geometry=args.geometry, set=name, ref_set=args.ref_set or name, condition=condition,
                             trial=n, X_true=X_true, minima=minima, truth=truth, estimates=ests, posterior=post,
                             e_p_map=err_g[0], e_R_map=err_g[1], e_R_perp_map=err_g[2], lateral_map=err_g[3],
                             **grid_info))
            print(f"{condition} trial {n} ({time.perf_counter() - t0:.0f} s): {len(minima)} minima, J_g "
                  f"{minima[0]['J']:.1f}, J* {truth['J']:.1f} -> {truth['J_bottom']:.1f}, map error {err_g[0]:.2f} mm "
                  f"{err_g[1]:.2f} deg" + "".join(f", {m} J {v['J']:.1f} -> {v['J_bottom']:.1f}"
                                                  for m, v in ests.items()), flush=True)
        np.savez(args.out, rows=np.array(rows, dtype=object), args=str(vars(args)), sym_axis=sym)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The factor graph (fg_contact.py) on the CIAMR bench's trials (ciamr_bench.trial_inputs: the same truths, contacts
and noise as ciamr_bench, splat_localize and the anatomy runs), solved locally from each init, all trials batched.

Methods (fg_contact's factors): gauss, eiv, marg, eiv+w:<level>, gauss+w:<level>; fg_assoc's: prims:<level>,
prims+p:<level> (the wrench's contact point against the hole's primitives, + the Gaussian separation), cone:<level>,
lines:<level>, labels-p, lgraph:<level> (hard EM over labels with latent poses). Wrench levels (force N, torque N mm
SD) in WRENCH_NOISE. The wrench is synthesised at each true contact (frictionless: the separation's gradient
scaled to a force lambda ~ U(3, 10) N, tool frame) plus Gaussian noise.
Inits: belief (the identity; eiv, eiv+w and marg after a gauss solve from it), exact (the exact objective's global X_g, splat/loc/<g>_exact.npz), ciamr (CIAMR-full's
estimate, ciamr/runs), truth (diagnostic only: which basin each init reached).

Noise model given to eiv / marg: the condition's pose noise (floor FLOOR when it adds none). sigma_phi (gauss): the
RMS separation at the truth of the held-out contacts under the condition's noise (splat_localize's calibration).

    python scripts/fg_bench.py --geometry peg --conditions uniform-noise --methods gauss eiv --out OUT.npz
"""

import argparse
import math
import time

import numpy as np
import torch
from scipy.stats import chi2

import ciamr as C
import fg_contact as F
from ciamr_bench import CONDITIONS, PRIOR_SD, errors, succeeded, trial_inputs
from ciamr_leverage import frame_err

BULK = "/media/rp/Elements1/abhay_ws/contact-sampling"
WRENCH_NOISE = {"ft": (0.1, 3.0), "coarse": (1.0, 30.0)}
LAMBDA = (3.0, 10.0)
FLOOR = (0.01, math.radians(0.01))
SAME = (0.05, 0.1)  # mm, deg: the same optimum as another init's
AXES = ["x", "y", "z", "rx", "ry", "rz"]
STARTS = {"eiv": 16, "eiv+w": 16}  # per-contact latent multistart
RESTART = 50  # LM iterations between multistarts
ITERS = 200
CONTINUATION = (10.0, 3.0, 1.0)  # wrench factor SD multiples
ROBUST = 16.8  # Cauchy scale c^2 of a contact's wrench block (chi2_6, 99%)
STAGED = ("eiv", "eiv+w", "marg", "lgraph")  # from the belief: after gauss (their projections fail millimetres away)


def to_mm(T):
    T = np.array(T, float, copy=True)
    T[..., :3, 3] *= 1e3
    return T


def to_m(T):
    T = np.array(T, float, copy=True)
    T[..., :3, 3] *= 1e-3
    return T


def noise_sd(cond):
    """The pose noise SD (6: mm, rad) the condition adds (a mixture's RMS), floored at FLOOR."""
    _, groups = CONDITIONS[cond]
    a = math.sqrt(sum(s * t ** 2 for s, t, _ in groups))
    b = math.radians(math.sqrt(sum(s * r ** 2 for s, _, r in groups)))
    return np.r_[[max(a, FLOOR[0])] * 3, [max(b, FLOOR[1])] * 3]


def sigma_phi(sep, held, cond, seed):
    """RMS separation at the truth of the held-out contacts under the condition's noise (splat_localize.noisy)."""
    _, groups = CONDITIONS[cond]
    _, a, b = groups[0]
    rng = np.random.default_rng([seed, 78, list(CONDITIONS).index(cond)])
    Th = held @ C.se3_exp(rng.standard_normal((len(held), 6)) * np.r_[[a * 1e-3] * 3, [math.radians(b)] * 3])
    phi = sep(torch.as_tensor(to_mm(Th), dtype=F.F64, device=F.DEV)).cpu().numpy()
    return max(float(np.sqrt(np.mean(phi ** 2))), 0.005)


def inits(geometry, cond, n_trials):
    out = {"belief": np.repeat(np.eye(4)[None], n_trials, 0)}
    try:
        rows = np.load(f"{BULK}/splat/loc/{geometry}_exact.npz", allow_pickle=True)["rows"]
        X = {}
        for r in rows:
            if r["condition"] == cond:
                b, c = r["gauss"]["bottoms"], r["gauss"]["costs"]
                X[int(r["trial"])] = C.se3_exp(b[np.argmin(c[:-1])])  # the last seed is the truth (diagnostic)
        if len(X) >= n_trials:
            out["exact"] = to_mm(np.stack([X[n] for n in range(n_trials)]))
    except FileNotFoundError:
        pass
    try:
        rows = np.load(f"{BULK}/ciamr/runs/{geometry}_{cond}.npz", allow_pickle=True)["rows"]
        X = {int(r["trial"]): r["X"] for r in rows if r["method"] == "ciamr-full"}
        if len(X) >= n_trials:
            out["ciamr"] = to_mm(np.stack([X[n] for n in range(n_trials)]))
    except FileNotFoundError:
        pass
    return out


def wrenches(sep, online_mm, level, seed, cond):
    """Measured wrenches (B, K, 6) at the true contacts (B, K, 4, 4) mm."""
    u = F.unit_wrench(sep, torch.as_tensor(online_mm, dtype=F.F64, device=F.DEV))
    rng = np.random.default_rng([seed, 31, list(CONDITIONS).index(cond), list(WRENCH_NOISE).index(level)])
    lam = rng.uniform(*LAMBDA, u.shape[:2])
    sf, st = WRENCH_NOISE[level]
    e = rng.standard_normal(u.shape) * np.r_[[sf] * 3, [st] * 3]
    return u * torch.as_tensor(lam[..., None], device=F.DEV) + torch.as_tensor(e, device=F.DEV)


def run(sep, method, Z, X0, sdn, sdp, sphi, W=None, level=None, h_marg=None, seed=0, robust=ROBUST, held=None):
    base = method.split(":")[0]
    if base in ("prims", "prims+p", "cone", "lines", "labels-p", "lgraph"):  # fg_assoc's association-aware graphs
        import fg_assoc as A
        sdw = np.r_[[WRENCH_NOISE[level][0]] * 3, [WRENCH_NOISE[level][1]] * 3] if level else None
        if base.startswith("prims"):
            scale = A.calibrate_prims(sep, held, sdn, sdp, sdw, level)
            obj = A.Prims(sep, Z, W, sdn, sdp, sdw, sigma_phi=sphi if base == "prims+p" else None, scale=scale)
            return F.lm(obj, X0, iters=ITERS)
        feats = A.Features(sep)
        if base == "cone":
            return F.lm(A.Cone(sep, feats, Z, W, sdn, sdp, sdw), X0, iters=ITERS)
        if base == "lines":
            return F.lm(A.Lines(sep, Z, W, sdn, sdp, sdw, sphi), X0, iters=ITERS)
        if base == "labels-p":
            return A.em_labels(A.Labels(feats, Z, None, sdp, np.ones(6), sphi, use_wrench=False), X0)
        return A.label_em(feats, Z, W, sdn, sdp, sdw, X0)
    if base == "marg":
        obj = F.Marginal(sep, Z, sdn, sdp, h_marg, seed=seed)
    else:
        sdw = np.r_[[WRENCH_NOISE[level][0]] * 3, [WRENCH_NOISE[level][1]] * 3] if level else None
        obj = F.Graph(sep, base, Z, sdn, sdp, sigma_phi=sphi, W=W, sd_w=sdw, robust=robust if level else None)
    if level:  # continuation: the wrench factor's SD annealed (a smoother objective first), each stage from the last
        for s in CONTINUATION[:-1]:
            obj.sw = torch.as_tensor(sdw * s, dtype=F.F64, device=F.DEV)
            X0 = F.lm(obj, X0, iters=ITERS, starts=STARTS.get(base, 0), restart=RESTART)["X"]
        obj.sw = torch.as_tensor(sdw, dtype=F.F64, device=F.DEV)
    fit = F.lm(obj, X0, iters=ITERS, starts=STARTS.get(base, 0), restart=RESTART)
    if base == "marg":
        fit["info"] = F.hessian_fd(obj, fit["X"])
    return fit


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", required=True, choices=["peg", "hook"])
    p.add_argument("--contacts", default=f"{BULK}/splat")
    p.add_argument("--conditions", nargs="+", default=["uniform-noise"])
    p.add_argument("--methods", nargs="+", default=["gauss", "eiv", "marg"])
    p.add_argument("--inits", nargs="+", default=["belief", "exact", "ciamr", "truth"])
    p.add_argument("--trials", type=int, nargs=2, default=[0, 50])
    p.add_argument("--marg-h", type=float, default=0.25, help="KDE bandwidth in sigma_phi")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    d = np.load(f"{args.contacts}/{args.geometry}.npz")
    a = eval(d["args"].item())
    sep = F.Separation(args.geometry, a.get("hook_range", (180, 235)))
    axis = int(d["axis"])
    sym = d["sym_axis"]
    keep = [i for i in range(6) if not (args.geometry == "peg" and i == 3 + axis)]
    sdp = to_mm_sd(C.axial(PRIOR_SD, axis))
    trials = list(range(*args.trials))
    online = d["online"][trials]
    out, t00 = [], time.perf_counter()
    for cond in args.conditions:
        Xt, Z = zip(*[trial_inputs(online[i], cond, n, args.seed)[:2] for i, n in enumerate(trials)])
        Xt_mm, Z_mm = to_mm(np.stack(Xt)), to_mm(np.stack(Z))
        Zt = torch.as_tensor(Z_mm, dtype=F.F64, device=F.DEV)
        Xtt = torch.as_tensor(Xt_mm, dtype=F.F64, device=F.DEV)
        sdn = noise_sd(cond)
        sphi = sigma_phi(sep, d["held"], cond, args.seed)
        print(f"{args.geometry} {cond}: noise SD {sdn[:3].max():.3f} mm / {math.degrees(sdn[3:].max()):.3f} deg, "
              f"sigma_phi {sphi:.4f} mm", flush=True)
        X0s = inits(args.geometry, cond, args.trials[1])
        X0s = {k: v[trials] for k, v in X0s.items() if k in args.inits}
        if "truth" in args.inits:
            X0s["truth"] = Xt_mm
        W = {}
        for m in args.methods:
            if ":" in m:
                lvl = m.split(":")[1]
                if lvl not in W:
                    W[lvl] = wrenches(sep, to_mm(online), lvl, args.seed, cond)
        res = {}
        for m in args.methods:
            lvl = m.split(":")[1] if ":" in m else None
            for ini, X0 in X0s.items():
                t0 = time.perf_counter()
                X0 = torch.as_tensor(X0, dtype=F.F64, device=F.DEV)
                if ini == "belief" and m.split(":")[0] in STAGED:
                    X0 = run(sep, "gauss", Zt, X0, sdn, sdp, sphi)["X"]
                fit = run(sep, m, Zt, X0, sdn, sdp, sphi, W.get(lvl), lvl, args.marg_h * sphi, args.seed,
                          held=d["held"])
                dt = time.perf_counter() - t0
                Xh = fit["X"].cpu().numpy()
                e = F.pose_err(fit["X"], Xtt).cpu().numpy()
                info = fit["info"].cpu().numpy()
                rows = []
                for i, n in enumerate(trials):
                    cov = np.linalg.pinv(info[i])[np.ix_(keep, keep)]
                    ek = e[i, keep]
                    nees = float(ek @ np.linalg.solve(cov, ek))
                    err = errors(to_m(Xt_mm[i]), to_m(Xh[i]), sym)
                    rows.append(dict(geometry=args.geometry, condition=cond, trial=n, method=m, init=ini,
                                     X=Xh[i], X_true=Xt_mm[i], err=frame_err(to_m(Xt_mm[i]), to_m(Xh[i])),
                                     e=e[i], info=info[i], nees=nees, cost=float(fit["cost"][i]),
                                     iters=int(fit["iters"][i]), converged=bool(fit["converged"][i]),
                                     success=succeeded(args.geometry, err), e_p=err[0], e_R=err[1]))
                res[(m, ini)] = rows
                out += rows
                summary(rows, keep, dt, sep.evals)
        # basin: the same optimum as the truth-started descent (diagnostic)
        if "truth" in X0s:
            for (m, ini), rows in res.items():
                tr = res[(m, "truth")]
                for r, t in zip(rows, tr):
                    dd = np.abs(r["err"] - t["err"])
                    r["same_as_truth"] = bool(dd[:3].max() < SAME[0] and dd[3:].max() < SAME[1])
                    # search gap: the truth-started descent ends lower, elsewhere (the local solve missed it)
                    r["gap"] = bool(t["cost"] < r["cost"] - 1e-6 * max(1.0, abs(r["cost"])) and not r["same_as_truth"])
                    r["cost_truth"] = t["cost"]
        np.savez(args.out, rows=np.array(out, dtype=object), args=str(vars(args)), keep=keep)
    print(f"done in {time.perf_counter() - t00:.0f} s")


def to_mm_sd(sd):
    sd = np.asarray(sd, float).copy()
    sd[:3] *= 1e3
    return sd


def summary(rows, keep, dt, evals):
    E = np.array([r["err"] for r in rows])[:, keep]
    nees = np.array([r["nees"] for r in rows])
    dof = len(keep)
    cov90 = np.mean(nees < chi2.ppf(0.9, dof))
    r0 = rows[0]
    print(f"  {r0['method']:>14} from {r0['init']:>6}: RMS " + " ".join(
        f"{AXES[j]} {v:.3f}" for j, v in zip(keep, np.sqrt(np.mean(E ** 2, 0)))) + " | mean " + " ".join(
        f"{v:+.3f}" for v in E.mean(0)) + f" | success {np.mean([r['success'] for r in rows]):.2f} | NEES "
        f"{nees.mean():.1f} (median {np.median(nees):.1f}, dof {dof}) cover90 {cov90:.2f} | iters "
        f"{np.median([r['iters'] for r in rows]):.0f}, conv {np.mean([r['converged'] for r in rows]):.2f} | "
        f"{dt:.1f} s", flush=True)


if __name__ == "__main__":
    main()

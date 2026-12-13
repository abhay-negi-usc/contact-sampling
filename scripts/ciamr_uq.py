#!/usr/bin/env python3
"""Uncertainty quantification of CIAMR and its baselines on ciamr_bench.py's trials: the same inputs and random
streams, so the estimates are the bench's (checked against its runs). T-ASE-2026-5673 returns only the pose; the
covariances below are what each method has to offer (twist at the estimate, m and rad):

  <ciamr>:particles      the final weighted particle covariance (eq. 11)
  <ciamr>:laplace        (S H_sum S / (tau sigma_l^2) + Sigma_0^-1)^-1: the paper's curvature (eq. 20) over all
                         observations as the Hessian of the kernel's log (eq. 16) at the last tau, plus the prior
  ciamr-full:search      the last Sigma_info (eq. 36), the paper's diffusion covariance (per observation, clipped)
  pf:particles           the bootstrap filter's final weighted particles
  negi-sp2p:gauss-newton (J^T J / s^2 + Sigma_0^-1)^-1 at the kept solution

Per trial and source: the covariance and P(correct), the probability mass of the source's belief whose pose is
within each tolerance of the estimate (particles: weighted share; Gaussians: 4000 draws X_hat Exp(eps)). The
error twist is eps = Log(X_hat^-1 X*). Tolerances: the bench's success (peg: lateral 0.5 mm, e_R_perp 1 deg; hook:
2 mm, 3 deg) and a tight one (peg: e_p 0.3 mm, e_R_perp 0.3 deg, since every method meets the success tolerance;
hook: 1 mm, 1.5 deg).

    python scripts/ciamr_uq.py --geometry peg --conditions nominal --out OUT.npz
"""

import argparse
import time

import numpy as np

import ciamr as C
from ciamr_baselines import negi_sp2p, particle_filter
from ciamr_bench import PRIOR_SD, errors, succeeded, trial_inputs

METHODS = ["ciamr-full", "ciamr-isotropic", "pf", "negi-sp2p"]
TOLS = {"peg": {"success": lambda e: (e[3] <= 0.5) & (e[2] <= 1.0), "tight": lambda e: (e[0] <= 0.3) & (e[2] <= 0.3),
                "lateral": lambda e: (e[3] <= 0.1) & (e[2] <= 0.25)},
        "hook": {"success": lambda e: (e[0] <= 2.0) & (e[1] <= 3.0), "tight": lambda e: (e[0] <= 1.0) & (e[1] <= 1.5)}}
DRAWS = 4000


def errors_many(Xh, M, sym):
    """errors(X, M) of ciamr_bench for each hypothetical truth X in Xh (n, 4, 4): (e_p, e_R, e_R_perp, lateral)."""
    dt = M[:3, 3] - Xh[:, :3, 3]
    phi = C.so3_log(np.swapaxes(Xh[:, :3, :3], 1, 2) @ M[:3, :3])
    e_p, e_R = 1e3 * np.linalg.norm(dt, axis=1), np.degrees(np.linalg.norm(phi, axis=1))
    if np.any(sym):
        a = sym / np.linalg.norm(sym)
        perp = np.degrees(np.linalg.norm(phi - np.outer(phi @ a, a), axis=1))
        local = np.einsum("nji,nj->ni", Xh[:, :3, :3], dt)
        lateral = 1e3 * np.linalg.norm(local - np.outer(local @ a, a), axis=1)
    else:
        perp, lateral = e_R, e_p
    return e_p, e_R, perp, lateral


def particle_source(M, X, w, tols, sym):
    xi = C.se3_log(C.se3_inv(M) @ X)
    d = xi - w @ xi
    e = errors_many(X, M, sym)
    return dict(cov=np.einsum("i,ia,ib->ab", w, d, d), p={k: float(w @ f(e)) for k, f in tols.items()},
                ess=float(1 / np.sum(w ** 2)))


def gaussian_source(M, cov, tols, sym, rng):
    ev, V = np.linalg.eigh((cov + cov.T) / 2)
    eps = rng.standard_normal((DRAWS, 6)) @ (V * np.sqrt(np.maximum(ev, 0))).T
    e = errors_many(M @ C.se3_exp(eps), M, sym)
    return dict(cov=cov, p={k: float(np.mean(f(e))) for k, f in tols.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", required=True, choices=list(TOLS))
    p.add_argument("--contacts", default="/media/rp/Elements1/abhay_ws/contact-sampling/ciamr")
    p.add_argument("--set", help="contact set's file stem (default: the geometry)")
    p.add_argument("--conditions", nargs="+", required=True)
    p.add_argument("--trials", type=int, nargs=2, default=[0, 50], help="range [a, b)")
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bench", default="/media/rp/Elements1/abhay_ws/contact-sampling/ciamr/runs",
                   help="ciamr_bench runs to check the estimates against (skipped where absent)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    name = args.set or args.geometry
    d = np.load(f"{args.contacts}/{name}.npz")
    axis, sym = int(d["axis"]), d["sym_axis"]
    prior_sd = C.axial(PRIOR_SD, axis)
    prior_prec = np.diag(1 / np.asarray(prior_sd) ** 2)
    tols = TOLS[args.geometry]
    solvers = {m: C.make(d["ref"], m[len("ciamr-"):], axis) for m in args.methods if m.startswith("ciamr-")}
    rows, t0, worst = [], time.perf_counter(), 0.0
    for condition in args.conditions:
        try:
            bench = {(r["trial"], r["method"]): r["X"]
                     for r in np.load(f"{args.bench}/{name}_{condition}.npz", allow_pickle=True)["rows"]}
        except FileNotFoundError:
            bench = {}
        for n in range(*args.trials):
            X_true, Z, seed = trial_inputs(d["online"][n], condition, n, args.seed)
            for m in args.methods:
                rng = np.random.default_rng(seed)
                draw = np.random.default_rng([args.seed, n, 7])
                if m == "pf":
                    X, info = particle_filter(d["ref"], Z, np.eye(4), prior_sd, rng, uq=True)
                    src = {"particles": particle_source(X, info["X"], info["w"], tols, sym)}
                    resid = np.nan
                elif m == "negi-sp2p":
                    X, info = negi_sp2p(d["ref"], Z, np.eye(4), prior_sd, rng, uq=True)
                    src = {"gauss-newton": gaussian_source(X, np.linalg.inv(info["JtJ"] + prior_prec), tols, sym,
                                                           draw)}
                    resid = info["cost"]
                else:
                    sv = solvers[m]
                    X, info = sv.run(Z, np.eye(4), prior_sd, rng, uq=True)
                    S = sv.S
                    lap = np.linalg.inv(S[:, None] * info["H_sum"] * S / (info["tau"][-1] * sv.cfg.sigma_l ** 2)
                                        + prior_prec)
                    src = {"particles": particle_source(X, info["X"], info["w"], tols, sym),
                           "laplace": gaussian_source(X, lap, tols, sym, draw)}
                    if m == "ciamr-full":
                        src["search"] = gaussian_source(X, info["Sigma_info"] / S[:, None] / S, tols, sym, draw)
                    resid = info["E"][-1]
                if (n, m) in bench:
                    worst = max(worst, float(np.abs(bench[(n, m)] - X).max()))
                err = errors(X_true, X, sym)
                rows.append(dict(geometry=args.geometry, set=name, condition=condition, trial=n, method=m, X=X,
                                 X_true=X_true, eps=C.se3_log(C.se3_inv(X) @ X_true), e_p=err[0], e_R=err[1],
                                 e_R_perp=err[2], lateral=err[3], success=succeeded(args.geometry, err),
                                 truth={k: bool(f(np.array(err)[:, None])[0]) for k, f in tols.items()},
                                 resid=resid, sources=src))
            print(f"{condition} trial {n} done ({time.perf_counter() - t0:.0f} s), max |X - bench X| {worst:.1e}",
                  flush=True)
        np.savez(args.out, rows=np.array(rows, dtype=object), args=str(vars(args)), sym_axis=sym)


if __name__ == "__main__":
    main()

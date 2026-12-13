#!/usr/bin/env python3
"""Localization against a contact-splat map (splat_map.py), or the exact Warp objective as the CAD control, on the
CIAMR bench's trials (the same truths, contacts and noise as ciamr_bench.trial_inputs).

Residual per online contact: the signed distance f (splats, mm-eq) or the separation (exact, mm) at the hole
hypothesis. The kernel across the surface:
- gauss: f / sigma (symmetric, centred at 0);
- gauss-loc: (f - mean) / sigma (location only);
- split: a split normal, (f - mode) / sigma_- below the mode and / sigma_+ above (asymmetric shape);
- cauchy: sign(f) sqrt(log(1 + (f / s)^2)), s = 1.4826 MAD (heavy tails);
- hetero (splats only): f / sigma_k, sigma_k^2 = sigma_sense^2 + sigma_map(q_k)^2, the map's error growing with the
  contact's nearest-window distance q_k, plus the normaliser's residual sqrt(2 log(sigma_k / sigma_min)).
Its parameters come from f at the truth on the held-out contacts under the condition's noise (fresh draws), never
from the trials. --free adds a one-sided hinge min(f, 0) / sigma on each contact's free path, at FREE_BACK mm-eq
before the contact. Those poses were free, so penetration is penalised and separation is not.

Estimator: LM (central-difference Jacobian) from every seed:
- the bottoms of the CIAMR objective's exhaustive run (--seeds, its grid search: no truth);
- --n-random draws from the start prior.
X_g is the lowest bottom. A descent from the truth runs as a diagnostic only. "Search gap": its bottom is lower than
X_g at another pose (the search missed the objective's minimum).

--leverage: per trial and axis, shift every start by +-delta (ciamr_leverage.shifted_contacts, its streams),
re-estimate (nominal; --n-random prior seeds, the same for every shift, no truth), L = d(error) / d(delta).

    python scripts/splat_localize.py --geometry hook --objective splat --kernel gauss --out OUT.npz
"""

import argparse
import math
import time

import numpy as np
import torch

import ciamr as C
import ciamr_contacts as CC
import splat_map as SM
from ciamr_bench import CONDITIONS, trial_inputs
from ciamr_leverage import frame_err, shifted_contacts

FREE_BACK = (0.25, 0.5, 1.0, 2.0)
SENSE_FLOOR = 0.005  # mm-eq: hetero's sensing SD when the condition adds no noise
H = np.r_[[1e-5] * 3, [1e-4] * 3]  # FD steps (m, rad)
U = np.r_[[1e3] * 3, [math.degrees(1)] * 3]
AXES = ["x", "y", "z", "rx", "ry", "rz"]


class Kernel:
    """The residual transform of one kernel, calibrated on f at the truth (cal: under the condition's noise; cal0, q0:
    noise-free, with the contacts' nearest-window distances, for hetero)."""

    def __init__(self, kind, cal, cal0=None, q0=None):
        self.kind = kind
        f = cal[np.isfinite(cal)]
        self.sigma = float(np.sqrt(np.mean(f ** 2)))
        self.mean = float(f.mean())
        self.mode, self.lo, self.hi = split_normal_fit(f)
        self.s = float(1.4826 * np.median(np.abs(f)))
        self.free_sigma = self.s
        if kind == "hetero":
            edges = np.quantile(q0, np.linspace(0, 1, 21))
            mid, rms = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                sel = (q0 >= a) & (q0 <= b)
                mid.append(np.median(q0[sel]))
                rms.append(np.sqrt(np.mean(cal0[sel] ** 2)))
            self.qt = torch.as_tensor(np.log(np.maximum(mid, 1e-6)), dtype=torch.float64, device="cuda")
            self.st = torch.as_tensor(np.maximum.accumulate(rms), dtype=torch.float64, device="cuda")
            self.sense2 = max(np.mean(f ** 2) - np.mean(cal0 ** 2), 0.0) + SENSE_FLOOR ** 2
            self.smin = math.sqrt(self.sense2 + float(self.st[0]) ** 2)

    def _smap(self, q):
        lq = torch.log(torch.clamp(q, min=1e-6))
        i = torch.clamp(torch.searchsorted(self.qt, lq.contiguous()), 1, len(self.qt) - 1)
        x0, x1, y0, y1 = self.qt[i - 1], self.qt[i], self.st[i - 1], self.st[i]
        w = torch.clamp((lq - x0) / (x1 - x0), 0, None)  # beyond the last bin: extrapolate linearly in log q
        return y0 + w * (y1 - y0)

    def __call__(self, f, q=None):
        if self.kind == "gauss":
            return f / self.sigma
        if self.kind == "gauss-loc":
            return (f - self.mean) / self.sigma
        if self.kind == "cauchy":
            r = f / self.s
            return torch.sign(r) * torch.sqrt(torch.log1p(r * r))
        if self.kind == "hetero":
            sig = torch.sqrt(self.sense2 + self._smap(q.double()) ** 2)
            return torch.cat([f / sig, torch.sqrt(2 * torch.log(sig / self.smin).clamp(min=0))], 1)
        d = f - self.mode
        return torch.where(d < 0, d / self.lo, d / self.hi)

    def describe(self):
        out = dict(kind=self.kind, sigma=self.sigma, mean=self.mean, mode=self.mode, lo=self.lo, hi=self.hi, s=self.s)
        if self.kind == "hetero":
            out.update(q=np.exp(self.qt.cpu().numpy()), smap=self.st.cpu().numpy(), sense2=self.sense2)
        return out


def split_normal_fit(f):
    """ML split normal (mode, sigma_-, sigma_+) of samples f, profile over the mode."""
    best = None
    for m in np.quantile(f, np.linspace(0.05, 0.95, 181)):
        lo, hi = f[f < m] - m, f[f >= m] - m
        s1, s2 = np.sum(lo ** 2), np.sum(hi ** 2)
        a, b = s1 ** (1 / 3), s2 ** (1 / 3)
        sl, sh = math.sqrt(a * (a + b) / len(f)) + 1e-9, math.sqrt(b * (a + b) / len(f)) + 1e-9
        ll = -len(f) * math.log(sl + sh) - s1 / (2 * sl ** 2) - s2 / (2 * sh ** 2)
        if best is None or ll > best[0]:
            best = (ll, float(m), sl, sh)
    return best[1:]


def noisy(T, condition, rng):
    """T (n, 4, 4) m with the condition's per-contact pose noise (as trial_inputs adds it)."""
    _, groups = CONDITIONS[condition]
    share, a, b = groups[0]
    sd = np.r_[[a * 1e-3] * 3, [math.radians(b)] * 3]
    return T @ C.se3_exp(rng.standard_normal((len(T), 6)) * sd)


def make_objective(args, d, geo):
    if args.objective == "exact":
        from ciamr_exact import ExactObjective
        return ExactObjective(args.geometry), None
    md = np.load(f"{args.contacts}/{args.map_set or args.geometry}.npz")
    nrm = SM.true_normals(geo, SM.features(md["ref"]))[0] if args.normals == "measured" else None
    m = SM.build(md["ref"], md["ref_start"], md["ref_twist"], md["ref_travel"], args.K, args.order, args.c,
                 normals=nrm)
    return SM.SplatField(m), m


def lm(res, x0, iters=60, tol=1e-7):
    """Batched LM on residual vectors res(x) (P, M) torch from x0 (P, 6): bottoms, costs."""
    x = torch.as_tensor(x0, dtype=torch.float64, device="cuda")
    e = res(x).double()
    cost = (e ** 2).sum(1)
    lam = torch.full((len(x),), 1e-3, dtype=torch.float64, device="cuda")
    h = torch.as_tensor(H, dtype=torch.float64, device="cuda")
    live = torch.ones(len(x), dtype=torch.bool, device="cuda")
    for _ in range(iters):
        idx = torch.nonzero(live).squeeze(1)
        if len(idx) == 0:
            break
        xl = x[idx]
        P = torch.cat([xl[:, None] + torch.diag(h)[None], xl[:, None] - torch.diag(h)[None]], 1).reshape(-1, 6)
        ep = res(P).double().reshape(len(idx), 12, -1)
        J = ((ep[:, :6] - ep[:, 6:]) / (2 * h)[None, :, None]).transpose(1, 2)  # (p, M, 6)
        A = J.transpose(1, 2) @ J
        gvec = J.transpose(1, 2) @ e[idx][:, :, None]
        dA = torch.diagonal(A, dim1=1, dim2=2)
        step = -torch.linalg.solve(A + (lam[idx][:, None] * dA + 1e-12)[:, :, None] * torch.eye(6, device="cuda",
                                   dtype=torch.float64), gvec)[:, :, 0]
        xn = xl + step
        en = res(xn).double()
        cn = (en ** 2).sum(1)
        ok = cn < cost[idx]
        x[idx[ok]], e[idx[ok]], cost[idx[ok]] = xn[ok], en[ok], cn[ok]
        lam[idx] = torch.where(ok, lam[idx] / 3, lam[idx] * 4)
        small = (step.abs() / h).max(1).values < tol / 1e-5
        live[idx] = ~((ok & small) | (lam[idx] > 1e8))
    return x.cpu().numpy(), cost.cpu().numpy()


def estimate(obj, kern, Z, Zf, seeds):
    """X_g and every bottom for online poses Z (n, 4, 4) m and free-path poses Zf (m, 4, 4) or None."""
    n = len(Z)
    Zall = Z if Zf is None else np.concatenate([Z, Zf])

    def res(x):
        f = obj.residuals(x, Zall)
        q = getattr(obj, "q", None)
        r = kern(f[:, :n].double(), None if q is None else q[:, :n])
        if Zf is None:
            return r
        return torch.cat([r, torch.clamp(f[:, n:].double(), max=0.0) / kern.free_sigma], 1)

    xb, cb = lm(res, seeds)
    return xb, cb


def free_path(start, twist, travel, X_true, online, Z):
    """Free-path poses (trial frame, m) of each contact at FREE_BACK before it, carrying the contact's own noise."""
    Nk = C.se3_inv(X_true @ online) @ Z  # each contact's noise transform
    out = []
    for back in FREE_BACK:
        P = start @ C.se3_exp(np.maximum(travel - back, 0)[:, None] * twist)
        P[:, :3, 3] *= 1e-3
        out.append(X_true @ P @ Nk)
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", required=True, choices=["hook", "peg"])
    p.add_argument("--contacts", default="/media/rp/Elements1/abhay_ws/contact-sampling/splat")
    p.add_argument("--map-set", help="contact file stem whose reference builds the map (default: the geometry)")
    p.add_argument("--objective", default="splat", choices=["splat", "exact"])
    p.add_argument("--normals", default="measured", choices=["pca", "measured"])
    p.add_argument("--K", type=int, default=32)
    p.add_argument("--order", type=int, default=2)
    p.add_argument("--c", type=float, default=0.5)
    p.add_argument("--kernels", nargs="+", default=["gauss"], choices=["gauss", "gauss-loc", "split", "cauchy", "hetero"])
    p.add_argument("--free", action="store_true", help="add the free-path hinge")
    p.add_argument("--conditions", nargs="+", default=["nominal", "uniform-noise"])
    p.add_argument("--trials", type=int, nargs=2, default=[0, 50])
    p.add_argument("--seeds", default="/media/rp/Elements1/abhay_ws/contact-sampling/ciamr/anatomy/{g}_a055.npz")
    p.add_argument("--n-random", type=int, default=64)
    p.add_argument("--leverage", type=float, nargs=6, help="x y z (mm) rx ry rz (deg): the leverage test instead")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    d = np.load(f"{args.contacts}/{args.geometry}.npz")
    geo = CC.Hook(tuple(eval(d["args"].item())["hook_range"])) if args.geometry == "hook" else CC.Peg()
    keep = [i for i in range(6) if not (args.geometry == "peg" and i == 3 + int(d["axis"]))]
    obj, m = make_objective(args, d, geo)
    rng = np.random.default_rng([args.seed, 77])
    held = d["held"]
    # kernels per condition, from the held-out contacts at the truth
    kerns = {}
    cal0 = obj.residuals(np.zeros((1, 6)), held)[0].cpu().numpy().astype(float)
    q0 = obj.q[0].cpu().numpy().astype(float) if hasattr(obj, "q") else None
    for cond in (["nominal"] if args.leverage else args.conditions):
        Th = noisy(held, cond, np.random.default_rng([args.seed, 78, list(CONDITIONS).index(cond)]))
        cal = obj.residuals(np.zeros((1, 6)), Th)[0].cpu().numpy().astype(float) if cond != "nominal" else cal0
        kerns[cond] = {k: Kernel(k, cal, cal0, q0) for k in args.kernels}
        print(f"{cond}: f at the truth on held-out contacts: mean {cal.mean():+.4f}, RMS {np.sqrt(np.mean(cal ** 2)):.4f}, "
              f"split normal mode {kerns[cond][args.kernels[0]].mode:+.4f}, sigma -/+ "
              f"{kerns[cond][args.kernels[0]].lo:.4f} / {kerns[cond][args.kernels[0]].hi:.4f}", flush=True)
    seeds_rows = {}
    if args.seeds and not args.leverage:
        for r in np.load(args.seeds.format(g=args.geometry), allow_pickle=True)["rows"]:
            seeds_rows[(r["condition"], int(r["trial"]))] = np.array([b["xi"] for b in r["minima"]], float)
    prior = np.r_[[2e-3] * 3, [math.radians(2)] * 3]
    rows, t0 = [], time.perf_counter()
    for n in range(*args.trials):
        online = d["online"][n]
        sl = slice(n * online.shape[0], (n + 1) * online.shape[0])
        if args.leverage:
            X_true, _, _ = trial_inputs(online, "nominal", n, args.seed)
            delta = np.array(args.leverage)
            unit = np.r_[delta[:3] * 1e-3, np.radians(delta[3:])]
            row = dict(trial=n, eps={})
            x0 = np.random.default_rng([args.seed, 79, n]).uniform(-2, 2, (args.n_random, 6)) * prior  # no truth
            shifted = {}
            for j in range(6):
                for s in (1, -1):
                    tw = np.zeros(6)
                    tw[j] = s * unit[j]
                    T, _ = shifted_contacts(geo, online.shape[0], np.random.default_rng([args.seed, 3, n]),
                                            C.se3_exp(tw * np.r_[[1e3] * 3, [1] * 3]))
                    T[:, :3, 3] *= 1e-3
                    shifted[(j, s)] = X_true @ T
            for kname in args.kernels:
                for (j, s), Zs in shifted.items():
                    xb, cb = estimate(obj, kerns["nominal"][kname], Zs, None, x0)
                    row["eps"][(kname, j, s)] = frame_err(X_true, C.se3_exp(xb[np.argmin(cb)]))
                row[f"L_{kname}"] = np.stack([(row["eps"][(kname, j, 1)] - row["eps"][(kname, j, -1)]) / (2 * delta[j])
                                              for j in range(6)], 1)
            rows.append(row)
            print(f"trial {n} ({time.perf_counter() - t0:.0f} s): L_jj " + "; ".join(
                f"{k} {np.diag(row[f'L_{k}']).round(2)}" for k in args.kernels), flush=True)
            np.savez(args.out, rows=np.array(rows, dtype=object), args=str(vars(args)))
            continue
        for cond in args.conditions:
            X_true, Z, _ = trial_inputs(online, cond, n, args.seed)
            Zf = free_path(d["online_start"][sl], d["online_twist"][sl], d["online_travel"][sl], X_true, online, Z) \
                if args.free else None
            xt = C.se3_log(X_true)
            # the search never sees the truth; the truth-started descent is a diagnostic only
            seeds = np.concatenate([seeds_rows.get((cond, n), np.zeros((0, 6))),
                                    rng.uniform(-2, 2, (args.n_random, 6)) * prior, xt[None]])
            row = dict(trial=n, condition=cond, X_true=X_true)
            for kname in args.kernels:
                xb, cb = estimate(obj, kerns[cond][kname], Z, Zf, seeds)
                g = int(np.argmin(cb[:-1]))
                gap = bool(cb[-1] < cb[g] - 1e-6 * max(1.0, abs(cb[g])) and
                           np.abs(frame_err(X_true, C.se3_exp(xb[g])) - frame_err(X_true, C.se3_exp(xb[-1]))).max() > 0.01)
                row[kname] = dict(err=frame_err(X_true, C.se3_exp(xb[g])), J=cb[g],
                                  err_truth=frame_err(X_true, C.se3_exp(xb[-1])), J_truth=cb[-1], gap=gap,
                                  bottoms=xb, costs=cb)
            rows.append(row)
            print(f"trial {n} {cond} ({time.perf_counter() - t0:.0f} s): " + "; ".join(
                f"{k} {row[k]['err'].round(3)}" for k in args.kernels), flush=True)
        np.savez(args.out, rows=np.array(rows, dtype=object), args=str(vars(args)),
                 kernels=np.array({c: {k: v.describe() for k, v in ks.items()} for c, ks in kerns.items()}))
    if args.leverage:
        for kname in args.kernels:
            L = np.stack([r[f"L_{kname}"] for r in rows])
            mL, se = L.mean(0), L.std(0) / np.sqrt(len(L))
            print(f"leverage, {kname}: L_jj " + ", ".join(f"{AXES[j]} {mL[j, j]:+.2f} +- {se[j, j]:.2f}" for j in keep))
        return
    for cond in args.conditions:
        rs = [r for r in rows if r["condition"] == cond]
        for kname in args.kernels:
            E = np.array([r[kname]["err"] for r in rs])[:, keep]
            Et = np.array([r[kname]["err_truth"] for r in rs])[:, keep]
            print(f"\n{cond}, {kname} (n {len(E)}; search gaps, a lower basin at the truth: "
                  f"{sum(r[kname]['gap'] for r in rs)})")
            print("| quantity | " + " | ".join(AXES[j] for j in keep) + " |")
            print("|---" * (len(keep) + 1) + "|")
            print("| X_g RMS | " + " | ".join(f"{v:.3f}" for v in np.sqrt(np.mean(E ** 2, 0))) + " |")
            print("| X_g mean | " + " | ".join(f"{v:+.3f}" for v in E.mean(0)) + " |")
            print("| X_g SD | " + " | ".join(f"{v:.3f}" for v in E.std(0)) + " |")
            print("| truth-started descent RMS (diagnostic) | " + " | ".join(f"{v:.3f}" for v in np.sqrt(np.mean(Et ** 2, 0))) + " |")


if __name__ == "__main__":
    main()

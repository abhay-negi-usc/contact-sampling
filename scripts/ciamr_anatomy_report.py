#!/usr/bin/env python3
"""Tables of ciamr_exhaustive.py runs (the anatomy of CIAMR's errors and a multi-basin uncertainty model), per set.
Everything about the posterior comes from its stored draws (THIN per temperature): the posterior mean is the
extrinsic mean (positions averaged, rotations by the chordal mean), since averaging twists over a turned part's free
spin mixes the spin into the translation; errors are in the truth's frame (mm; rotation vector, deg).

  temperature  per T the truth's HPD level (posterior mass with J below J(X*)) and its task level (the Gaussian
               credible level of the truth's task vector among the draws'; peg: lateral entry position and tilt,
               hook: the full pose); three choices, each fitted on even trials and tested on odd ones and vice
               versa: one T* (HPD), T = c J(X_g) (HPD), T = c J(X_g) (task level)
  basins       the draws split into basins (a Gaussian each in its mean's frame; copies a spin apart merged):
               CIAMR-full's estimate in the truth's basin (99.9% regions), a competitive second basin (share >= 0.1),
               the global minimum X_g in the truth's basin
  mixture      the basin mixture against the top basin's Gaussian alone: coverage, P(correct) of X_g
  budget       RMS per axis of CIAMR-full's error X* -> X_c, the objective's bias X* -> M (the posterior mean) and
               the estimator's offset M -> X_c; the posterior's SD
  identifiability  per-axis SDs from contact geometry alone (ciamr_information.py, --info) against the posterior
               and CIAMR-full's error, noise-free trials
  uncertainty  per temperature choice: HPD and task coverage; P(correct) of CIAMR-full's estimate, of M and of X_g
               (the draws' share within each tolerance of the estimate): AUC / ECE / mean against the rate
  calibration  (--classes) the truth's per-axis z under the posterior; widths scaled per axis, one scale for all
               axes against one per error class and one per axis (cross-fitted): coverage and P(correct)
  estimators   CIAMR-full, X_g, M and M with the prior (the posterior is the likelihood's; the draws reweighted
               by the bench's prior, CIAMR's): errors and success, paired Wilcoxon tests
  variants     other runs (label=RUN.npz: denser references, the isotropic metric, the exact model): bias RMS per
               axis and M's errors on the trials all runs share

    python scripts/ciamr_anatomy_report.py base=PEG.npz base=HOOK.npz [ref24k=...] --info peg=INFO.npz --out T.md
"""

import argparse
import math

import numpy as np
from scipy.stats import chi2, wilcoxon

import ciamr as C
from ciamr_bench import CONDITIONS, PRIOR_SD, errors, succeeded
from ciamr_uq import TOLS, errors_many
from ciamr_uq_report import auc, ece

U = np.r_[[1e3] * 3, [math.degrees(1)] * 3]
AX = ["x", "y", "z", "rx", "ry", "rz"]
LEVELS = (0.5, 0.9, 0.95)


def axis_of(sym):
    return int(np.argmax(np.abs(sym))) if np.any(sym) else None


def keep_axes(sym):
    a = axis_of(sym)
    return [i for i in range(6) if a is None or i != 3 + a]


def frame_err(A, B):
    """B (4, 4) or (n, 4, 4) relative to A in A's frame: (..., 6) mm and deg."""
    R = A[:3, :3].T
    t = np.einsum("ij,...j->...i", R, B[..., :3, 3] - A[:3, 3])
    return np.concatenate([t, C.so3_log(R @ B[..., :3, :3])], -1) * U


def extrinsic_mean(P, w=None):
    """Positions averaged, rotations by the chordal mean (weights w, default equal)."""
    w = np.full(len(P), 1 / len(P)) if w is None else w / w.sum()
    Uu, _, Vt = np.linalg.svd(np.einsum("n,nij->ij", w, P[:, :3, :3]))
    M = np.eye(4)
    M[:3, :3] = Uu @ np.diag([1, 1, np.linalg.det(Uu @ Vt)]) @ Vt
    M[:3, 3] = w @ P[:, :3, 3]
    return M


def prior_weights(P, sym, sd):
    """The bench's prior (CIAMR's; sd: m and rad) at poses P, normalised: the posterior is the likelihood's alone,
    so its draws reweighted by these are the posterior with the prior. Spin-invariant for a turned part: the
    position and the axis' tilt, not the twist (whose translation turns with the free spin)."""
    a = axis_of(sym)
    t = P[:, :3, 3] / sd[:3]
    if a is None:
        r = C.so3_log(P[:, :3, :3]) / sd[3:]
    else:
        lat = [i for i in range(3) if i != a]
        r = P[:, lat, a] / sd[3:][lat]
    lw = -0.5 * (np.sum(t ** 2, 1) + np.sum(r ** 2, 1))
    w = np.exp(lw - lw.max())
    return w / w.sum()


def compose(M, d):
    """Poses at deviations d (n, 6: mm, deg) from M in M's frame (the inverse of frame_err)."""
    d = d / U
    X = np.repeat(M[None], len(d), 0)
    X[:, :3, 3] = M[:3, 3] + d[:, :3] @ M[:3, :3].T
    X[:, :3, :3] = M[:3, :3] @ C.so3_exp(d[:, 3:])
    return X


class Draws:
    """A posterior's THIN draws at one temperature: poses, extrinsic mean, task vectors, tolerance mass."""

    def __init__(self, q, sym):
        self.P = C.se3_exp(q["sample"]["xi"].astype(float))
        self.M = extrinsic_mean(self.P)
        self.sym = sym
        v = self.task(self.P)
        self.mu, self.S = v.mean(0), np.cov(v.T) + 1e-9 * np.eye(v.shape[1])  # draws collapse at the coldest T

    def task(self, X):
        a = axis_of(self.sym)
        if a is None:
            return frame_err(self.M, X)
        lat = [i for i in range(3) if i != a]
        R = self.M[:3, :3].T
        t = np.einsum("ij,...j->...i", R, X[..., :3, 3] - self.M[:3, 3]) * 1e3
        tilt = np.degrees(np.einsum("ij,...j->...i", R, X[..., :3, a]))
        return np.concatenate([t[..., lat], tilt[..., lat]], -1)

    def level(self, X):
        d = self.task(X) - self.mu
        return float(chi2.cdf(d @ np.linalg.solve(self.S, d), len(d)))

    def sd(self):
        return frame_err(self.M, self.P).std(0)

    def p(self, E, tols):
        e = errors_many(self.P, E, self.sym)
        return {k: float(np.mean(f(e))) for k, f in tols.items()}


def rescale(M, P, k):
    """Poses P with their deviations from M (M's frame, mm and deg) scaled per axis by k (6,)."""
    return compose(M, frame_err(M, P) * k)


def basin_gaussians(q, P, keep, min_draws=20):
    """The draws P split by basin: each draw to the nearest basin Gaussian (twist chart), then, heaviest first, a
    basin merged into a heavier one whose 2 SD region (in its mean's frame) holds its mean, so that copies of a basin
    a spin apart are one. Per basin with min_draws or more: its share, extrinsic mean M_b and covariance of
    frame_err(M_b, .) on the keep axes; heaviest first."""
    d2 = []
    for mu, S in zip(q["means"], q["covs"]):
        eps = C.se3_log(C.se3_inv(C.se3_exp(mu.astype(float))) @ P)[:, keep]
        d2.append(np.einsum("ni,ij,nj->n", eps, np.linalg.inv(S.astype(float)[np.ix_(keep, keep)]), eps))
    lab = np.argmin(d2, 0)
    fit = lambda idx: (extrinsic_mean(P[idx]), np.cov(frame_err(extrinsic_mean(P[idx]), P[idx])[:, keep].T)
                       + 1e-9 * np.eye(len(keep)) if len(idx) > 1 else 1e-9 * np.eye(len(keep)))
    groups = []
    for b in sorted(set(lab.tolist()), key=lambda b: -np.sum(lab == b)):
        idx = np.flatnonzero(lab == b)
        M = extrinsic_mean(P[idx])
        for g in groups:
            v = frame_err(g[1], M[None])[0, keep]
            if v @ np.linalg.solve(g[2], v) <= 4:
                g[0] = np.r_[g[0], idx]
                g[1], g[2] = fit(g[0])
                break
        else:
            groups.append([idx, *fit(idx)])
    return sorted([(len(g[0]) / len(P), g[1], g[2]) for g in groups if len(g[0]) >= min_draws], key=lambda g: -g[0])


def member(G, X, keep, level=0.999):
    """The basin (index into basin_gaussians' list) whose Gaussian holds X best, or -1 if none within `level`."""
    d2 = []
    for _, M, S in G:
        v = frame_err(M, X[None])[0, keep]
        d2.append(float(v @ np.linalg.solve(S, v)))
    i = int(np.argmin(d2))
    return i if d2[i] <= chi2.ppf(level, len(keep)) else -1


def coverage(v):
    return " / ".join(f"{np.mean(v <= a):.2f}" for a in LEVELS)


def loss(v):
    return abs(np.mean(v <= 0.5) - 0.5) + abs(np.mean(v <= 0.9) - 0.9)


def choose(R, temps, lv, fold, scaled):
    """Per-trial temperature indices: one T per fold, or c J(X_g) snapped to the grid, fitted on the other fold."""
    Jg = np.array([r["minima"][0]["J"] for r in R])
    n = len(R)
    if not scaled:
        fit = {f: min(temps, key=lambda T: loss(lv[T][fold != f])) for f in (0, 1)}
        return [fit[f] for f in fold], fit
    snap = lambda c, i: min(temps, key=lambda T: abs(math.log(T / (c * Jg[i]))))
    cs = np.exp(np.linspace(math.log(1e-5), math.log(1.0), 150))
    fit = {f: min(cs, key=lambda c: loss(np.array([lv[snap(c, i)][i] for i in range(n) if fold[i] != f])))
           for f in (0, 1)}
    return [snap(fit[f], i) for i, f in enumerate(fold)], fit


def section(label, R, sym, geometry, out, info=None, classes=None):
    keep = keep_axes(sym)
    a = axis_of(sym)
    tols = TOLS[geometry]
    prior_sd = np.asarray(C.axial(PRIOR_SD, 2 if a is None else a))
    temps = sorted(R[0]["posterior"])
    fold = np.array([r["trial"] % 2 for r in R])
    D = [{T: Draws(r["posterior"][T], sym) for T in temps} for r in R]
    hpd = {T: np.array([r["posterior"][T]["hpd_truth"] for r in R]) for T in temps}
    tl = {T: np.array([D[i][T].level(r["X_true"]) for i, r in enumerate(R)]) for T in temps}
    out.append(f"\n## {R[0]['set']} [{label}]: {len(R)} trials\n\n### Temperature\n")
    out.append("| T | HPD coverage 50 / 90 / 95% | task coverage 50 / 90 / 95% |")
    out.append("|---|---|---|")
    for T in temps:
        out.append(f"| {T:g} | {coverage(hpd[T])} | {coverage(tl[T])} |")
    choices = {}
    out.append("\n| temperature | fitted (even / odd) | held-out HPD coverage | held-out task coverage |")
    out.append("|---|---|---|---|")
    for key, name, lv, scaled in (("fixed", "one T*, on the HPD level", hpd, False),
                                  ("scaled", "c J(X_g), on the HPD level", hpd, True),
                                  ("task", "c J(X_g), on the task level", tl, True)):
        Ts, fit = choose(R, temps, lv, fold, scaled)
        choices[key] = Ts
        h = np.array([hpd[T][i] for i, T in enumerate(Ts)])
        t = np.array([tl[T][i] for i, T in enumerate(Ts)])
        out.append(f"| {name} | {fit[0]:.3g} / {fit[1]:.3g} | {coverage(h)} | {coverage(t)} |")

    rows = []
    for i, r in enumerate(R):
        T = choices["scaled"][i]
        q, d = r["posterior"][T], D[i][T]
        G = basin_gaussians(q, d.P, keep)
        bt = member(G, r["X_true"], keep)
        Xg = C.se3_exp(r["minima"][0]["xi"].astype(float))
        Mp = extrinsic_mean(d.P, prior_weights(d.P, sym, prior_sd))
        e = dict(cond=r["condition"], trial=r["trial"], r=r, D=D[i], choice={k: v[i] for k, v in choices.items()},
                 bias=frame_err(r["X_true"], d.M), sd=d.sd(), err_M=errors(r["X_true"], d.M, sym),
                 err_g=errors(r["X_true"], Xg, sym), Xg=Xg, G=G, truth_in=bt >= 0, truth_basin=bt,
                 g_in=bt >= 0 and member(G, Xg, keep) == bt, multi=sum(g[0] >= 0.1 for g in G) >= 2,
                 err_Mp=errors(r["X_true"], Mp, sym))
        if "ciamr-full" in r["estimates"]:
            c = r["estimates"]["ciamr-full"]
            Xc = C.se3_exp(c["xi"].astype(float))
            e.update(Xc=Xc, err=frame_err(r["X_true"], Xc), off=frame_err(d.M, Xc), e_c=errors(r["X_true"], Xc, sym),
                     c_in=bt >= 0 and member(G, Xc, keep) == bt, c_gap=c["J"] - c["J_bottom"])
        rows.append(e)
    has_c = "err" in rows[0]
    groups = [(c, [e for e in rows if e["cond"] == c]) for c in CONDITIONS] + [("all", rows)]
    groups = [(c, E) for c, E in groups if E]

    out.append("\n### Basins (at T = c J(X_g))\n")
    out.append("| condition | truth inside a basin (99.9%) | CIAMR-full in the truth's basin | competitive 2nd basin | "
               "X_g in the truth's basin | J(X_c) - J(its bottom) | J(X*) - J(its bottom) |")
    out.append("|---|---|---|---|---|---|---|")
    for c, E in groups:
        f = lambda k: f"{np.mean([e[k] for e in E]):.2f}" if k in E[0] else "–"
        out.append(f"| {c} | {f('truth_in')} | {f('c_in')} | {f('multi')} | {f('g_in')} | "
                   + (f"{np.median([e['c_gap'] for e in E]):.2f}" if has_c else "–") + " | "
                   f"{np.median([e['r']['truth']['J'] - e['r']['truth']['J_bottom'] for e in E]):.2f} |")

    out.append("\n### Error budget, RMS per axis (mm, deg): X* -> X_c = bias X* -> M + offset M -> X_c\n")
    out.append("| condition | part | " + " | ".join(AX[i] for i in keep) + " |")
    out.append("|---|---|" + "---|" * len(keep))
    for c, E in groups:
        parts = (("CIAMR-full error", "err"), ("bias", "bias"), ("offset", "off")) if has_c else (("bias", "bias"),)
        for name, k in parts:
            v = np.array([e[k] for e in E])
            out.append(f"| {c} | {name} | " + " | ".join(f"{np.sqrt(np.mean(v[:, i] ** 2)):.3f}" for i in keep) + " |")
        sd = np.array([e["sd"] for e in E])
        out.append(f"| {c} | posterior SD (median) | " + " | ".join(f"{np.median(sd[:, i]):.3f}" for i in keep) + " |")

    if info:
        identifiability(info, rows, keep, a, out)

    for key, name in (("fixed", "one T*"), ("scaled", "T = c J(X_g), on the HPD level"),
                      ("task", "T = c J(X_g), on the task level")):
        uncertainty(rows, key, name, sym, tols, out)
    if classes:
        calibration(rows, keep, classes, sym, tols, out)
    mixture(rows, keep, sym, tols, out)

    out.append("\n### Estimators (mean e_p mm, " + ("lateral mm, e_R_perp" if a is not None else "e_R")
               + " deg, success %): CIAMR-full, the global minimum X_g, the posterior mean M, M with the prior\n")
    out.append("| condition | " + ("CIAMR-full | " if has_c else "") + "X_g | M | M with the prior | "
               "p, CIAMR vs M (per error) | p, CIAMR vs X_g | p, CIAMR vs M with the prior |")
    out.append("|---|" + ("---|" if has_c else "") + "---|---|---|---|---|---|")
    ri = 2 if a is not None else 1
    cols = lambda err: [err[0]] + ([err[3]] if a is not None else []) + [err[ri], succeeded(geometry, err)]
    cell = lambda v: " / ".join(f"{v[:, j].mean():.3f}" for j in range(v.shape[1] - 1)) + f" / {100 * v[:, -1].mean():.0f}"
    for c, E in groups:
        g = np.array([cols(e["err_g"]) for e in E])
        m = np.array([cols(e["err_M"]) for e in E])
        mp = np.array([cols(e["err_Mp"]) for e in E])
        line = f"| {c} | "
        if has_c:
            cc = np.array([cols(e["e_c"]) for e in E])
            pv = lambda o: ", ".join(f"{wilcoxon(cc[:, j], o[:, j]).pvalue:.2g}" for j in range(cc.shape[1] - 1))
            line += f"{cell(cc)} | {cell(g)} | {cell(m)} | {cell(mp)} | {pv(m)} | {pv(g)} | {pv(mp)} |"
        else:
            line += f"{cell(g)} | {cell(m)} | {cell(mp)} | – | – | – |"
        out.append(line)
    return rows


def identifiability(info, rows, keep, a, out, sigma=0.15):
    """Contact geometry alone (ciamr_information: per trial and pooled, at sigma mm of separation noise, with the
    bench's prior) next to the posterior and CIAMR-full's error, noise-free trials."""
    z = np.load(info, allow_pickle=True)
    prior = np.diag(1 / C.axial(PRIOR_SD, 2 if a is None else a) ** 2)
    sd = lambda I: np.sqrt(np.diag(np.linalg.inv(I * (0.01 / sigma) ** 2 + prior))) * U
    per = np.median([sd(t["info"]) for t in z["trials"]], 0)
    pool = sd(z["pool"].item()["info"])
    E = [e for e in rows if e["cond"] == "nominal"]
    if not E:
        return
    out.append(f"\n### Identifiability per axis (mm, deg), noise-free trials; contact geometry at {sigma} mm of "
               "separation noise\n")
    out.append("| quantity | " + " | ".join(AX[i] for i in keep) + " |")
    out.append("|---|" + "---|" * len(keep))
    for name, v in (("contact geometry, per trial (median SD)", per), ("contact geometry, all trials pooled (SD)", pool),
                    ("CIAMR objective's posterior (median SD)", np.median([e["sd"] for e in E], 0))):
        out.append(f"| {name} | " + " | ".join(f"{v[i]:.3f}" for i in keep) + " |")
    for name, k in (("CIAMR-full error (RMS)", "err"), ("the objective's bias (RMS)", "bias")):
        if k in E[0]:
            v = np.array([e[k] for e in E])
            out.append(f"| {name} | " + " | ".join(f"{np.sqrt(np.mean(v[:, i] ** 2)):.3f}" for i in keep) + " |")


def uncertainty(rows, key, name, sym, tols, out):
    out.append(f"\n### Uncertainty, {name}\n")
    T = [e["choice"][key] for e in rows]
    hp = np.array([e["r"]["posterior"][t]["hpd_truth"] for e, t in zip(rows, T)])
    tl = np.array([e["D"][t].level(e["r"]["X_true"]) for e, t in zip(rows, T)])
    out.append(f"Coverage 50 / 90 / 95%: HPD {coverage(hp)}; task {coverage(tl)}\n")
    out.append("| estimate | " + " | ".join(f"P({t}): AUC / ECE / mean P vs rate" for t in tols) + " |")
    out.append("|---|" + "---|" * len(tols))
    for k, label in (("Xc", "CIAMR-full"), ("M", "posterior mean M"), ("Xg", "global minimum X_g")):
        if k != "M" and k not in rows[0]:
            continue
        cells = []
        for t, f in tols.items():
            p, y = [], []
            for e, tt in zip(rows, T):
                d = e["D"][tt]
                E = d.M if k == "M" else e[k]
                p.append(d.p(E, {t: f})[t])
                y.append(bool(f(np.array(errors(e["r"]["X_true"], E, sym))[:, None])[0]))
            p, y = np.array(p), np.array(y, float)
            cells.append(f"{auc(p, y):.2f} / {ece(p, y):.2f} / {p.mean():.2f} vs {y.mean():.2f}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")


def calibration(rows, keep, classes, sym, tols, out, q=0.9):
    """Class-aware widths at T = c J(X_g): the truth's per-axis z under the draws (deviation from M over the draws'
    SD, M's frame), then the draws' deviations scaled per axis by k fitted on the other fold so that a share q of
    |z| falls within the normal q-quantile: one k for every axis, one per error class (classes: lists of axes),
    one per axis. Held out: the joint level of the truth (chi2 of its deviation under the scaled draws'
    covariance), each class's marginal coverage at q, and P(correct) from the scaled draws."""
    fold = np.array([e["trial"] % 2 for e in rows])
    D = [e["D"][e["choice"]["scaled"]] for e in rows]
    dev = [frame_err(d.M, d.P) for d in D]
    b = np.array([frame_err(d.M, e["r"]["X_true"][None])[0] for d, e in zip(D, rows)])
    z = b / np.array([v.std(0) for v in dev])
    zq = chi2.ppf(q, 1) ** 0.5
    out.append("\n### Per-axis z of the truth under the posterior (T = c J(X_g)): RMS z and the 90% quantile of |z| "
               f"over {zq:.3f} (1 = right width)\n")
    out.append("| statistic | " + " | ".join(AX[i] for i in keep) + " |")
    out.append("|---|" + "---|" * len(keep))
    out.append("| RMS z | " + " | ".join(f"{np.sqrt(np.mean(z[:, i] ** 2)):.2f}" for i in keep) + " |")
    out.append("| q90 |z| / 1.645 | " + " | ".join(f"{np.quantile(np.abs(z[:, i]), q) / zq:.2f}" for i in keep) + " |")
    models = {"none": None, "one scale": [keep], "per class": classes, "per axis": [[i] for i in keep]}
    out.append(f"\n### Class-aware widths (classes: {' | '.join(','.join(AX[i] for i in c) for c in classes)}), "
               "fitted on the other fold\n")
    out.append("| widths | k (even fold's fit) | joint coverage 50 / 90 / 95% | per class 90% coverage | "
               + " | ".join(f"M P({t}): AUC / ECE" for t in tols) + " | "
               + " | ".join(f"X_c P({t}): AUC / ECE" for t in tols if "Xc" in rows[0]) + " |")
    out.append("|---|---|---|---|" + "---|" * (len(tols) * (2 if "Xc" in rows[0] else 1)))
    for name, groups in models.items():
        K = np.ones((len(rows), 6))
        fits = {}
        for f in (0, 1):
            k = np.ones(6)
            for g in groups or []:
                k[g] = np.quantile(np.abs(z[fold != f][:, g]), q) / zq
            K[fold == f] = k
            fits[f] = k
        lv, inside = [], []
        for i, (d, v) in enumerate(zip(D, dev)):
            S = np.cov((v * K[i])[:, keep].T) + 1e-9 * np.eye(len(keep))
            lv.append(float(chi2.cdf(b[i, keep] @ np.linalg.solve(S, b[i, keep]), len(keep))))
            inside.append(np.abs(z[i] / K[i]) <= zq)
        inside = np.array(inside)
        cls = " / ".join(f"{inside[:, c].mean():.2f}" for c in classes)
        cells = []
        for k_est in ["M"] + (["Xc"] if "Xc" in rows[0] else []):
            for t, f in tols.items():
                p, y = [], []
                for i, (d, e) in enumerate(zip(D, rows)):
                    E = d.M if k_est == "M" else e["Xc"]
                    p.append(float(np.mean(f(errors_many(rescale(d.M, d.P, K[i]), E, sym)))))
                    y.append(bool(f(np.array(errors(e["r"]["X_true"], E, sym))[:, None])[0]))
                p, y = np.array(p), np.array(y, float)
                cells.append(f"{auc(p, y):.2f} / {ece(p, y):.2f}")
        ks = "–" if groups is None else " / ".join(
            f"{','.join(AX[i] for i in g)} {fits[0][g[0]]:.2f}" for g in groups)
        out.append(f"| {name} | {ks} | {coverage(np.array(lv))} | {cls} | " + " | ".join(cells) + " |")


def mixture(rows, keep, sym, tols, out, n=4000, seed=0):
    """At T = c J(X_g): the basin mixture (a Gaussian per basin in its mean's frame, fitted to the basin's draws,
    weighted by its share) against the heaviest basin's Gaussian alone. The truth's level (the mass denser than the
    truth, sampled) and P(correct) of X_g, on the trials with a competitive second basin and the rest."""
    rng = np.random.default_rng(seed)
    res = []
    for e in rows:
        G = e["G"]

        def logpdf(X, G):
            terms = []
            for w, M, S in G:
                v = frame_err(M, X)[:, keep]
                terms.append(math.log(w) - 0.5 * (np.einsum("ni,ij,nj->n", v, np.linalg.inv(S), v)
                                                  + np.linalg.slogdet(2 * np.pi * S)[1]))
            return np.logaddexp.reduce(np.stack(terms), 0)

        out_e = {}
        for name, GG in (("mixture", G), ("top basin", G[:1])):
            w = np.array([g[0] for g in GG])
            GG = [(g[0] / w.sum(), g[1], g[2]) for g in GG]
            X = []
            for (wb, M, S), c in zip(GG, rng.multinomial(n, w / w.sum())):
                dev = np.zeros((c, 6))
                dev[:, keep] = rng.multivariate_normal(np.zeros(len(keep)), S, c)
                X.append(compose(M, dev))
            X = np.concatenate(X)
            lv = float(np.mean(logpdf(X, GG) > logpdf(e["r"]["X_true"][None], GG)[0]))
            ev = errors_many(X, e["Xg"], sym)
            out_e[name] = (lv, {t: float(np.mean(f(ev))) for t, f in tols.items()})
        y = {t: bool(f(np.array(e["err_g"])[:, None])[0]) for t, f in tols.items()}
        res.append((e["multi"], out_e, y, e["truth_basin"] != 0))
    out.append("\n### Basin mixture against the top basin alone (T = c J(X_g)): truth's coverage, P(correct) of X_g\n")
    out.append("| trials | n | top basin is not the truth's | coverage 50 / 90 / 95%: mixture | top basin | "
               + " | ".join(f"P({t}) of X_g, AUC / ECE: mixture | top basin" for t in tols) + " |")
    out.append("|---|---|---|---|---|" + "---|---|" * len(tols))
    for label, sel in (("competitive 2nd basin", [r for r in res if r[0]]), ("one basin", [r for r in res if not r[0]]),
                       ("all", res)):
        if not sel:
            out.append(f"| {label} | 0 |" + " – |" * (3 + 2 * len(tols)))
            continue
        cov = {m: coverage(np.array([r[1][m][0] for r in sel])) for m in ("mixture", "top basin")}
        cells = []
        for t in tols:
            yy = np.array([r[2][t] for r in sel], float)
            for m in ("mixture", "top basin"):
                p = np.array([r[1][m][1][t] for r in sel])
                cells.append(f"{auc(p, yy):.2f} / {ece(p, yy):.2f}")
        out.append(f"| {label} | {len(sel)} | {np.mean([r[3] for r in sel]):.2f} | {cov['mixture']} | "
                   f"{cov['top basin']} | " + " | ".join(cells) + " |")


def variants(runs, out):
    """Per set and condition, every run's bias RMS per axis and its posterior mean's errors on the shared trials."""
    for s in sorted({r[1] for r in runs}):
        group = [r for r in runs if r[1] == s]
        if len(group) < 2:
            continue
        sym, geometry = group[0][3], group[0][4]
        keep = keep_axes(sym)
        a = axis_of(sym)
        ri = 2 if a is not None else 1
        out.append(f"\n## {s}: variants (bias RMS per axis, mm and deg; posterior mean M: e_p mm"
                   + (", lateral mm, e_R_perp deg" if a is not None else ", e_R deg") + ", success %)\n")
        out.append("| condition | run | trials | " + " | ".join(f"bias {AX[i]}" for i in keep) + " | M |")
        out.append("|---|---|---|" + "---|" * len(keep) + "---|")
        for c in CONDITIONS:
            have = [(lab, {e["trial"]: e for e in rows if e["cond"] == c}) for lab, _, rows, _, _ in group]
            have = [(lab, d) for lab, d in have if d]
            if len(have) < 2:
                continue
            common = sorted(set.intersection(*[set(d) for _, d in have]))
            for lab, d in have:
                E = [d[t] for t in common]
                b = np.array([e["bias"] for e in E])
                m = np.array([[e["err_M"][0]] + ([e["err_M"][3]] if a is not None else []) + [e["err_M"][ri],
                              succeeded(geometry, e["err_M"])] for e in E])
                out.append(f"| {c} | {lab} | {len(E)} | " + " | ".join(f"{np.sqrt(np.mean(b[:, i] ** 2)):.3f}"
                                                                       for i in keep)
                           + " | " + " / ".join(f"{m[:, j].mean():.3f}" for j in range(m.shape[1] - 1))
                           + f" / {100 * m[:, -1].mean():.0f} |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="label=RUN.npz")
    p.add_argument("--info", nargs="*", default=[], help="set=INFO.npz (ciamr_information.py)")
    p.add_argument("--detail", nargs="*", default=["base"], help="labels with full sections")
    p.add_argument("--classes", nargs="*", default=[],
                   help="set=AXES:AXES... error classes for the class-aware widths (e.g. peg=x,z,rx,rz:y)")
    p.add_argument("--out")
    args = p.parse_args()
    info = dict(a.split("=", 1) for a in args.info)
    classes = {s: [[AX.index(x) for x in c.split(",")] for c in v.split(":")]
               for s, v in (a.split("=", 1) for a in args.classes)}
    out, runs = [], []
    for spec in args.runs:
        label, path = spec.split("=", 1)
        z = np.load(path, allow_pickle=True)
        R = list(z["rows"])
        rows = section(label, R, z["sym_axis"], R[0]["geometry"], out if label in args.detail else [],
                       info=info.get(R[0]["set"]), classes=classes.get(R[0]["set"]))
        runs.append((label, R[0]["set"], rows, z["sym_axis"], R[0]["geometry"]))
    variants(runs, out)
    text = "\n".join(out)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()

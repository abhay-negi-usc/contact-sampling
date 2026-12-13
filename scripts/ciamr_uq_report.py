#!/usr/bin/env python3
"""Tables of ciamr_uq.py runs, per contact set and uncertainty source (pooled over conditions):

  calibration     NEES = eps^T Sigma^-1 eps over the observable DoF (peg: 5, the turn about the axis dropped);
                  its median against chi^2_d's (1 = right scale, > 1 overconfident), raw 90% coverage; the scale k
                  (median NEES / chi^2_d median) fitted on even trials and tested on odd ones and vice versa, with
                  the rescaled 50 / 90 / 95% coverage (is the shape right once the scale is)
  axes            RMS z per DoF after the scale fix (1 = right relative width)
  discrimination  Spearman rank correlation of the predicted SD with the error (translation; rotation without the
                  peg's turn); P(correct)'s AUC against the outcome, its ECE (10 bins) and mean against the rate,
                  per tolerance; the final residual's AUC (no uncertainty model) as the floor
  conditions      actual RMS error over predicted RMS SD per condition (constant = the source tracks the noise)

    python scripts/ciamr_uq_report.py RUN.npz [...] --out TABLES.md
"""

import argparse

import numpy as np
from scipy.stats import chi2, rankdata, spearmanr

from ciamr_bench import CONDITIONS

SOURCES = [("ciamr-full", "particles"), ("ciamr-full", "laplace"), ("ciamr-full", "search"),
           ("ciamr-isotropic", "particles"), ("ciamr-isotropic", "laplace"), ("pf", "particles"),
           ("negi-sp2p", "gauss-newton")]
LABEL = {"ciamr-full": "CIAMR-full", "ciamr-isotropic": "CIAMR-isotropic", "pf": "PF", "negi-sp2p": "Negi-SP2P"}
AXES = ["x", "y", "z", "rx", "ry", "rz"]
UNITS = np.r_[[1e3] * 3, [np.degrees(1)] * 3]


def auc(score, y):
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan
    r = rankdata(score)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def ece(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return sum(np.sum(b == i) / len(p) * abs(p[b == i].mean() - y[b == i].mean()) for i in range(bins) if np.any(b == i))


def dofs(sym):
    return [i for i in range(6) if not (np.any(sym) and i == 3 + int(np.argmax(np.abs(sym))))]


def analyse(R, sym):
    """Metrics of one source's rows R (each with eps, cov, p, truth)."""
    keep = dofs(sym)
    rot = [i for i in keep if i >= 3]
    eps = np.array([r["eps"] for r in R])[:, keep]
    cov = np.array([r["cov"] for r in R])[:, keep][:, :, keep]
    nees = np.einsum("na,na->n", eps, np.linalg.solve(cov, eps[..., None])[..., 0])
    d = len(keep)
    med = chi2.median(d)
    fold = np.array([r["trial"] % 2 for r in R])
    k = np.zeros(len(R))
    for f in (0, 1):
        k[fold == f] = np.median(nees[fold != f]) / med
    z = eps / np.sqrt(np.einsum("nii->ni", cov) * k[:, None])
    out = dict(n=len(R), d=d, ratio=np.median(nees) / med, cov90=np.mean(nees <= chi2.ppf(0.9, d)),
               scaled={q: np.mean(nees / k <= chi2.ppf(q, d)) for q in (0.5, 0.9, 0.95)},
               k=np.median(nees) / med, zrms=dict(zip([AXES[i] for i in keep], np.sqrt(np.mean(z ** 2, 0)))))
    full = np.array([r["cov"] for r in R])
    e6 = np.array([r["eps"] for r in R])
    sd_t = np.sqrt(np.einsum("nii->n", full[:, :3, :3]))
    sd_r = np.sqrt(sum(full[:, i, i] for i in rot))
    out["rho_t"] = spearmanr(sd_t, np.linalg.norm(e6[:, :3], axis=1))[0]
    out["rho_r"] = spearmanr(sd_r, np.linalg.norm(e6[:, rot], axis=1))[0]
    out["p"] = {}
    for tol in R[0]["p"]:
        p, y = np.array([r["p"][tol] for r in R]), np.array([r["truth"][tol] for r in R], float)
        out["p"][tol] = dict(auc=auc(p, y), ece=ece(p, y), mean=p.mean(), rate=y.mean())
    out["cond"] = {}
    for c in CONDITIONS:
        m = np.array([r["condition"] == c for r in R])
        if m.any():
            out["cond"][c] = (np.sqrt(np.mean(np.sum(e6[m][:, :3] ** 2, 1))) / np.sqrt(np.mean(sd_t[m] ** 2)),
                              np.sqrt(np.mean(np.sum(e6[m][:, rot] ** 2, 1))) / np.sqrt(np.mean(sd_r[m] ** 2)))
    return out


def tables(rows):
    out = []
    for s in sorted({r["set"] for r in rows}):
        S = [r for r in rows if r["set"] == s]
        sym = S[0]["sym"]
        res = {}
        for m, src in SOURCES:
            R = [dict(r, **r["sources"][src]) for r in S if r["method"] == m and src in r["sources"]]
            if R:
                res[(m, src)] = analyse(sorted(R, key=lambda r: (r["condition"], r["trial"])), sym)
        any_r = next(iter(res.values()))
        out.append(f"\n## {s}: {any_r['n']} trials, {any_r['d']} DoF\n\n### Calibration\n")
        out.append("| source | median NEES / chi2 median | 90% coverage (raw) | scale k | 50 / 90 / 95% coverage, "
                   "cross-fitted scale |")
        out.append("|---|---|---|---|---|")
        for (m, src), a in res.items():
            sc = a["scaled"]
            out.append(f"| {LABEL[m]} {src} | {a['ratio']:.3g} | {a['cov90']:.2f} | {a['k']:.3g} | "
                       f"{sc[0.5]:.2f} / {sc[0.9]:.2f} / {sc[0.95]:.2f} |")
        axes = list(any_r["zrms"])
        out.append("\n### RMS z per DoF after the scale fix (1 = right relative width)\n")
        out.append("| source | " + " | ".join(axes) + " |")
        out.append("|---|" + "---|" * len(axes))
        for (m, src), a in res.items():
            out.append(f"| {LABEL[m]} {src} | " + " | ".join(f"{a['zrms'][x]:.2f}" for x in axes) + " |")
        tols = list(any_r["p"])
        out.append("\n### Discrimination\n")
        out.append("| source | Spearman SD vs error: transl. / rot. | "
                   + " | ".join(f"P({t}): AUC / ECE / mean P vs rate" for t in tols) + " |")
        out.append("|---|---|" + "---|" * len(tols))
        for (m, src), a in res.items():
            cells = [f"{a['p'][t]['auc']:.2f} / {a['p'][t]['ece']:.2f} / {a['p'][t]['mean']:.2f} vs "
                     f"{a['p'][t]['rate']:.2f}" for t in tols]
            out.append(f"| {LABEL[m]} {src} | {a['rho_t']:.2f} / {a['rho_r']:.2f} | " + " | ".join(cells) + " |")
        out.append("\nResidual only (no uncertainty model), AUC of -residual: " + ", ".join(
            f"{LABEL[m]} " + " / ".join(f"{t} {auc(-np.array([r['resid'] for r in S if r['method'] == m]), [r['truth'][t] for r in S if r['method'] == m]):.2f}"
                                       for t in tols)
            for m in ("ciamr-full", "ciamr-isotropic", "negi-sp2p") if any(r["method"] == m for r in S)))
        out.append("\n### Actual RMS error / predicted RMS SD per condition: translation, rotation\n")
        conds = list(any_r["cond"])
        out.append("| source | " + " | ".join(conds) + " |")
        out.append("|---|" + "---|" * len(conds))
        for (m, src), a in res.items():
            out.append(f"| {LABEL[m]} {src} | " + " | ".join(f"{a['cond'][c][0]:.2f}, {a['cond'][c][1]:.2f}"
                                                           for c in conds) + " |")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--out")
    args = p.parse_args()
    rows = []
    for f in args.runs:
        z = np.load(f, allow_pickle=True)
        rows += [dict(r, sym=z["sym_axis"]) for r in z["rows"]]
    text = tables(rows)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()

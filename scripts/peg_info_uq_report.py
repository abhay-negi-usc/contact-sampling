#!/usr/bin/env python3
"""Tabulate peg_info_uq.py runs. Per noise level and point estimate (map, tol):
  sufficiency   each candidate metric's AUC for 'correct', pooled and within a probe budget (the mean over k, so the
                budget itself does not count), against the ceiling of a calibrated forecaster with the same P (outcomes
                drawn from P: if P is the posterior probability, no score computed from the data does better);
                P(correct)'s calibration (reliability bins, ECE, Brier), and the stop rule P >= --stop: share stopping,
                precision (correct among them), recall; the same after Platt recalibration cross-fitted over halves of
                the cases; by budget: correct, mean P, share stopping and precision
  uncertainty   coverage of the posterior's distance balls (pit <= a) and of the Laplace ellipsoids (nees <= chi^2_5
                quantile) at a = 0.5, 0.9, 0.95, overall and split by the number of posterior basins; SBC: per
                coordinate, the 90% central interval's coverage and the share of (strategy, k) cells whose ranks fail a
                chi^2 uniformity test at 1% (a cell holds one set per case; pooling the cells would reuse each truth
                once per cell, which a chi^2 test takes as independent)
  --fig         reliability of P(correct), within-budget AUC of each metric, and coverage of the posterior balls
                against the Laplace ellipsoids at the top noise level; for the tol estimate

    python scripts/peg_info_uq_report.py RUN.npz [RUN2.npz ...] [--fig FIG.png]
"""

import argparse
import ast

import numpy as np
from scipy.stats import chi2, chisquare
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

METRICS = [("p", 1), ("lap_p", 1), ("logdet", 1), ("mineig", 1), ("hits", 1), ("basins", -1), ("gap", 1),
           ("r90", -1), ("fit", -1)]  # (name, sign: larger means more likely correct)
METRIC_LABELS = {"p": "P(correct), posterior", "lap_p": "P(correct), Laplace", "logdet": "log det F",
                 "mineig": "min eigenvalue of F", "hits": "contacts", "basins": "basins (fewer)",
                 "gap": "gap to a far basin", "r90": "90% radius (smaller)", "fit": "misfit (smaller)"}
RANK_NAMES = ["x", "y", "z", "rx", "ry", "rz", "entry x", "entry y", "entry z", "axis x", "axis z"]
LEVELS = (0.5, 0.9, 0.95)
CEILING_DRAWS = 200


def value(r, est, name):
    v = r[name] if name in ("hits", "fit") else r[est][name]
    return min(float(v), 1e6)


def within_k_auc(ks, score, y):
    """Mean over budgets (with both outcomes and distinct scores) of the AUC; nan if none."""
    a = [roc_auc_score(y[ks == k], score[ks == k]) for k in np.unique(ks)
         if 0 < y[ks == k].mean() < 1 and np.ptp(score[ks == k]) > 0]
    return float(np.mean(a)) if a else float("nan")


def ceiling(ks, p, rng):
    """The within-budget AUC of p when the outcomes are drawn from p itself (a calibrated forecaster)."""
    return float(np.nanmean([within_k_auc(ks, p, rng.random(len(p)) < p) for _ in range(CEILING_DRAWS)]))


def calibration(p, y, bins=10):
    """(ECE, Brier, reliability rows (lo, hi, n, mean p, share correct))."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append((edges[b], edges[b + 1], int(m.sum()), p[m].mean(), y[m].mean()))
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return ece, float(np.mean((p - y) ** 2)), rows


def platt_crossfit(p, y, cases):
    """P recalibrated by a logistic fit on logit(p), fitted on the other half of the cases."""
    z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))[:, None]
    half = np.isin(cases, np.unique(cases)[::2])
    out = np.zeros_like(p)
    for train in (half, ~half):
        if not (~train).any():
            continue
        if len(np.unique(y[train])) < 2:
            out[~train] = p[~train]
            continue
        out[~train] = LogisticRegression().fit(z[train], y[train]).predict_proba(z[~train])[:, 1]
    return out


def stop_rule(p, y, thr):
    s = p >= thr
    return s.mean(), (y[s].mean() if s.any() else float("nan")), (s[y].mean() if y.any() else float("nan"))


def sequential_stop(R, est, thr):
    """Probe until P >= thr at one of the run's budgets (prefixes of one probe sequence), else stop at the last:
    (mean probes, correct at the stop, share stopped by P, correct among those)."""
    seqs = {}
    for r in R:
        seqs.setdefault((r["case"], r["strategy"]), []).append(r)
    out = []
    for S in seqs.values():
        S = sorted(S, key=lambda r: r["k"])
        hit = next((r for r in S if r[est]["p"] >= thr), None)
        r = hit or S[-1]
        out.append((r["k"], r[est]["correct"], hit is not None))
    k, c, h = (np.array(v) for v in zip(*out))
    return k.mean(), c.mean(), h.mean(), (c[h].mean() if h.any() else float("nan"))


def coverage(pit, nees, levels):
    return [np.mean(pit <= l) for l in levels], [np.mean(nees <= chi2.ppf(l, 5)) for l in levels]


def figure(F, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import pose_filter_plots as PP
    PP.style()
    colors = {n: c for n, c in zip(sorted(F["rel"]), (PP.S1, PP.S2))}
    label = lambda n: PP.NOISE_LABEL.get(n, f"noise {n}")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), gridspec_kw=dict(width_ratios=[1, 1.3, 1]))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=PP.AXIS, lw=1, zorder=1)
    for n, (ece, rows) in sorted(F["rel"].items()):
        mp = np.array([r[3] for r in rows])
        mc = np.array([r[4] for r in rows])
        lo, hi = PP.wilson(mc * np.array([r[2] for r in rows]), np.array([r[2] for r in rows]))
        ax.vlines(mp, lo, hi, color=colors[n], lw=1, alpha=0.45, zorder=2)
        ax.plot(mp, mc, "-o", color=colors[n], zorder=3, label=f"{label(n)}: ECE {ece:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("P(correct), bin mean (10 bins)")
    ax.set_ylabel("Share correct (95% interval)")
    ax.set_title("Calibration of P(correct)", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8.5, handlelength=1.5)

    ax = axes[1]
    names = sorted(METRIC_LABELS, key=lambda m: -F["auc"][max(F["auc"])][m])
    yy = np.arange(len(names))[::-1]
    ax.axvline(0.5, color=PP.AXIS, lw=1, zorder=1)
    for i, (n, A) in enumerate(sorted(F["auc"].items())):
        off = 0.14 * (1 - 2 * i)
        ax.hlines(yy + off, 0.5, [A[m] for m in names], color=colors[n], lw=2, alpha=0.35, zorder=2)
        ax.plot([A[m] for m in names], yy + off, "o", color=colors[n], zorder=3, label=label(n))
        ax.plot([F["ceiling"][n]] * 2, [yy[0] + off - 0.3, yy[0] + off + 0.3], color=colors[n], lw=1.5, zorder=3)
        ax.text(A[names[0]] + 0.012, yy[0] + off, f"{A[names[0]]:.2f}", va="center", fontsize=8.5, color=PP.INK2)
    ax.set_yticks(yy)
    ax.set_yticklabels([METRIC_LABELS[m] for m in names])
    ax.set_xlim(0.25, 1.0)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUC for 'correct' within a probe budget (0.5 chance)")
    ax.set_title("Which metric tells a correct estimate apart", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8.5, handlelength=1.2, title="tick: a calibrated\nforecaster's ceiling",
              title_fontsize=8, alignment="left")

    ax = axes[2]
    lv = F["levels"]
    ax.plot([0, 1], [0, 1], color=PP.AXIS, lw=1, zorder=1)
    for (name, curve, n), c, ls in zip(F["cover"], (PP.S1, PP.S1, PP.S2, PP.S2), ("-", "--", "-", "--")):
        ax.plot(lv, curve, ls, color=c, zorder=3, label=f"{name} ({n}): {np.interp(0.95, lv, curve):.2f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Nominal level")
    ax.set_ylabel("Share of sets whose truth is inside the region")
    ax.set_title(f"Credible regions, {label(F['top'])}", fontsize=10.5)
    ax.legend(loc="lower right", fontsize=8.5, handlelength=2.0, labelspacing=0.6,
              title="sets; coverage of the 95% region", title_fontsize=8, alignment="left")
    PP.headline(fig, "Peg/hole: the SMC posterior's P(correct) is calibrated and as sharp as the data allow; "
                     "Laplace fails where the posterior has several basins",
                F["sub"])
    fig.subplots_adjust(left=0.04, right=0.985, top=0.78, bottom=0.11, wspace=0.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("runs", nargs="+")
    a.add_argument("--stop", type=float, default=0.9)
    a.add_argument("--ks", type=int, nargs="+", help="only these budgets")
    a.add_argument("--reliability", action="store_true", help="print the reliability bins")
    a.add_argument("--fig")
    args = a.parse_args()
    rows = [r for f in args.runs for r in np.load(f, allow_pickle=True)["rows"] if not args.ks or r["k"] in args.ks]
    particles = {ast.literal_eval(str(np.load(f, allow_pickle=True)["args"]))["particles"] for f in args.runs}
    rng = np.random.default_rng(0)
    print(f"{len(rows)} observation sets, {len({r['case'] for r in rows})} cases")
    F = dict(rel={}, auc={}, ceiling={}, levels=np.linspace(0.01, 0.99, 99))
    for noise in sorted({r["noise"] for r in rows}):
        R = [r for r in rows if r["noise"] == noise]
        cases = np.array([r["case"] for r in R])
        ks = np.array([r["k"] for r in R])
        print(f"\n=== noise {noise} (sigma {R[0]['sigma']}), {len(R)} sets; median SMC + polish "
              f"{np.median([r['time'] for r in R]):.2f} s")
        for est in ("map", "tol"):
            y = np.array([r[est]["correct"] for r in R])
            print(f"\n  [{est}] correct {y.mean():.3f}")
            scores = {n: s * np.array([value(r, est, n) for r in R]) for n, s in METRICS}
            wk = {n: within_k_auc(ks, x, y) for n, x in scores.items()}
            p = np.array([r[est]["p"] for r in R])
            ceil = ceiling(ks, p, rng)
            print("    AUC for correct, pooled: " + ", ".join(f"{n} {roc_auc_score(y, x):.3f}" for n, x in scores.items()))
            print("    AUC within a budget: " + ", ".join(f"{n} {v:.3f}" for n, v in wk.items())
                  + f" | calibrated-forecaster ceiling for p {ceil:.3f}")
            for name in ("p", "lap_p"):
                q = np.array([r[est][name] for r in R])
                ece, brier, rel = calibration(q, y)
                pc = platt_crossfit(q, y, cases)
                ece2, brier2, _ = calibration(pc, y)
                sh, prec, rec = stop_rule(q, y, args.stop)
                sh2, prec2, rec2 = stop_rule(pc, y, args.stop)
                print(f"    {name:6s} mean {q.mean():.3f}: ECE {ece:.3f} Brier {brier:.3f}; P >= {args.stop}: stop "
                      f"{sh:.2f}, precision {prec:.3f}, recall {rec:.3f} | Platt (cross-fit): ECE {ece2:.3f} Brier "
                      f"{brier2:.3f}; stop {sh2:.2f}, precision {prec2:.3f}, recall {rec2:.3f}")
                if args.reliability:
                    for lo, hi, n, mp, mc in rel:
                        print(f"        {lo:.1f}-{hi:.1f}: n {n:4d}, mean P {mp:.3f}, correct {mc:.3f}")
                if est == "tol" and name == "p":
                    F["rel"][noise] = (ece, rel)
            print("    by budget (correct / mean P / stop share / precision): " + "; ".join(
                f"k {k}: {y[ks == k].mean():.2f} / {p[ks == k].mean():.2f} / {stop_rule(p[ks == k], y[ks == k], args.stop)[0]:.2f}"
                f" / {stop_rule(p[ks == k], y[ks == k], args.stop)[1]:.3f}" for k in np.unique(ks)))
            for strategy in sorted({r["strategy"] for r in R}):
                S = [r for r in R if r["strategy"] == strategy]
                print(f"    probe until P >= t, {strategy:8s} (mean probes / correct / share reaching t / correct among "
                      "them): " + "; ".join(f"t {t}: " + " / ".join(f"{v:.2f}" for v in sequential_stop(S, est, t))
                                            for t in (0.8, 0.9, 0.95)))
            pit = np.array([r[est]["pit"] for r in R])
            nees = np.array([r[est]["nees"] for r in R])
            one = np.array([r[est]["basins"] for r in R]) <= 1
            for part, m in (("all", np.ones_like(one)), ("one basin", one), ("several basins", ~one)):
                cb, cl = coverage(pit[m], nees[m], LEVELS)
                print(f"    coverage at {', '.join(f'{l:.2f}' for l in LEVELS)}, {part} ({m.sum()} sets): posterior balls "
                      + ", ".join(f"{c:.3f}" for c in cb) + "; Laplace ellipsoids " + ", ".join(f"{c:.3f}" for c in cl)
                      + f"; NEES mean {np.mean(nees[m]):.1f} (5 if right), median {np.median(nees[m]):.1f} (4.35)")
            print("    PIT histogram (10 bins): " + " ".join(f"{c:.2f}" for c in np.histogram(pit, 10, (0, 1))[0] / len(pit)))
            if est == "tol":
                F["auc"][noise], F["ceiling"][noise], F["top"] = wk, ceil, noise
                F["cover"] = [(f"{kind}, {part}", coverage(pit[m], nees[m], F["levels"])[j], int(m.sum()))
                              for j, kind in enumerate(("posterior", "Laplace"))
                              for part, m in (("1 basin", one), ("2+ basins", ~one))]
        ranks = np.array([r["ranks"] for r in R])
        cells = sorted({(r["strategy"], r["k"]) for r in R})
        pv = np.array([[chisquare(np.histogram([r["ranks"][j] for r in R if (r["strategy"], r["k"]) == c], 5, (0, 1))[0])
                        .pvalue for j in range(len(RANK_NAMES))] for c in cells])
        print(f"\n  SBC per coordinate: 90% interval coverage / share of the {len(cells)} (strategy, k) cells failing "
              f"chi^2 uniformity at 1% (5 bins; 0.01 expected)")
        print("    " + ", ".join(f"{n} {np.mean((ranks[:, j] >= 0.05) & (ranks[:, j] <= 0.95)):.2f}/"
                                 f"{np.mean(pv[:, j] < 0.01):.2f}" for j, n in enumerate(RANK_NAMES)))
    if args.fig:
        F["sub"] = (f"Bench replays: {len({r['case'] for r in rows})} hole poses (uniform within 5 mm and 5 deg) x 4 "
                    f"probing strategies x {min(r['k'] for r in rows)}-{max(r['k'] for r in rows)} probes.\nEstimate: "
                    f"tempered SMC ({' / '.join(map(str, sorted(particles)))} particles), the pose with the most posterior "
                    "mass within tolerance (0.5 mm at the bore entry, 1 deg on the axis).\nσ "
                    + " / ".join(f"{s}" for s in sorted({r['sigma'] for r in rows})) + " at noise "
                    + " / ".join(f"{n}" for n in sorted({r['noise'] for r in rows}))
                    + ". Right: the truth's twist under the Laplace Fisher information at the estimate (NEES vs χ²₅) "
                    "and its distance rank in the SMC posterior; basins: distinct minima within the χ² gap.")
        figure(F, args.fig)
        print(f"\nfigure: {args.fig}")


if __name__ == "__main__":
    main()

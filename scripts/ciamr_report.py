#!/usr/bin/env python3
"""Tables and figures of ciamr_bench.py runs in T-ASE-2026-5673's layout, per contact set:
  Table II   method comparison (SE(3)-ICP, PF, Negi-SP2P, CIAMR-full): e_p, e_R (peg: e_R_perp) mean +- SD, success
  Table III  CIAMR ablations: the same plus S_N, the particle-evaluation saving against a fixed N_0
  claims     the paper's comparisons, paired over trials: Wilcoxon signed-rank on the errors, McNemar on success
  figures    error boxplots by condition (Fig. 4) and errors against mean particle evaluations (Fig. 6b)

    python scripts/ciamr_report.py RUN.npz [...] --out REPORT.md --fig-dir DIR
"""

import argparse

import numpy as np
from scipy.stats import binomtest, wilcoxon

from ciamr_bench import CONDITIONS, METHODS

EXTERNAL = ["se3-icp", "pf", "negi-sp2p", "ciamr-full"]
ABLATIONS = [m for m in METHODS if m.startswith("ciamr-")]
LABEL = {"se3-icp": "SE(3)-ICP", "pf": "PF", "negi-sp2p": "Negi-SP2P", "ciamr-full": "CIAMR-full",
         "ciamr-isotropic": "CIAMR-isotropic", "ciamr-fixed-likelihood": "CIAMR-fixed-likelihood",
         "ciamr-posterior": "CIAMR-posterior", "ciamr-random": "CIAMR-random", "ciamr-no-budget": "CIAMR-no-budget"}
COND_LABEL = {"nominal": "Nominal", "uniform-noise": "Uniform noise", "large-offset": "Large initial-pose offset",
              "heteroscedastic": "Heteroscedastic noise"}


def rot_key(rows):
    return "e_R_perp" if rows[0]["geometry"] == "peg" else "e_R"


def cell(R, m, key):
    v = np.array([r[key] for r in R if r["method"] == m])
    return v


def mcnemar(a, b):
    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))
    return 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10).pvalue


def paired(R, a, b, key):
    x, y = cell(R, a, key), cell(R, b, key)
    return wilcoxon(x, y).pvalue if np.any(x != y) else 1.0


def tables(rows):
    out = []
    for s in sorted({r["set"] for r in rows}):
        S = [r for r in rows if r["set"] == s]
        rk = rot_key(S)
        rname = "e_R⊥ (deg)" if rk == "e_R_perp" else "e_R (deg)"
        n = len({r["trial"] for r in S})
        out.append(f"\n## {s}: {n} trials per condition\n\n### Method comparison (Table II layout)\n")
        out.append(f"| condition | method | e_p (mm) | {rname} | success (%) | median s |")
        out.append("|---|---|---|---|---|---|")
        for c in CONDITIONS:
            R = [r for r in S if r["condition"] == c]
            if not R:
                continue
            for m in EXTERNAL:
                ep, er, sc = cell(R, m, "e_p"), cell(R, m, rk), cell(R, m, "success")
                if len(ep):
                    out.append(f"| {COND_LABEL[c]} | {LABEL[m]} | {ep.mean():.3f} ± {ep.std(ddof=1):.3f} | "
                               f"{er.mean():.3f} ± {er.std(ddof=1):.3f} | {100 * sc.mean():.0f} | "
                               f"{np.median(cell(R, m, 'time')):.2f} |")
        out.append("\n### CIAMR ablations (Table III layout)\n")
        out.append(f"| condition | method | e_p (mm) | {rname} | success (%) | S_N (%) |")
        out.append("|---|---|---|---|---|---|")
        for c in CONDITIONS:
            R = [r for r in S if r["condition"] == c]
            for m in ABLATIONS:
                ep, er, sc = cell(R, m, "e_p"), cell(R, m, rk), cell(R, m, "success")
                if len(ep):
                    out.append(f"| {COND_LABEL[c]} | {LABEL[m]} | {ep.mean():.3f} ± {ep.std(ddof=1):.3f} | "
                               f"{er.mean():.3f} ± {er.std(ddof=1):.3f} | {100 * sc.mean():.0f} | "
                               f"{np.mean(cell(R, m, 'S_N')):.1f} |")
        out.append("\n### The paper's claims, paired over trials (Wilcoxon on errors, McNemar on success)\n")
        out.append("| condition | comparison | e_p: means, p | rotation: means, p | success: rates, p |")
        out.append("|---|---|---|---|---|")
        for c in CONDITIONS:
            R = [r for r in S if r["condition"] == c]
            for b in ["pf", "negi-sp2p", "se3-icp"] + ABLATIONS[1:]:
                a = "ciamr-full"
                if not len(cell(R, b, "e_p")):
                    continue
                f = lambda k: f"{cell(R, a, k).mean():.3f} vs {cell(R, b, k).mean():.3f}, {paired(R, a, b, k):.2g}"
                sa, sb = cell(R, a, "success").astype(bool), cell(R, b, "success").astype(bool)
                out.append(f"| {COND_LABEL[c]} | full vs {LABEL[b]} | {f('e_p')} | {f(rk)} | "
                           f"{sa.mean():.2f} vs {sb.mean():.2f}, {mcnemar(sa, sb):.2g} |")
    return "\n".join(out)


def figures(rows, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import pose_filter_plots as PP
    PP.style()
    colors = dict(zip(EXTERNAL, (PP.MUTED, PP.S1, PP.S2, PP.S3)))
    for s in sorted({r["set"] for r in rows}):
        S = [r for r in rows if r["set"] == s]
        rk = rot_key(S)
        conds = [c for c in CONDITIONS if any(r["condition"] == c for r in S)]
        fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
        for ax, key, lab in zip(axes, ("e_p", rk), ("Translation error e_p (mm)",
                                                     "Rotation error e_R⊥ (deg)" if rk == "e_R_perp" else
                                                     "Rotation error e_R (deg)")):
            for i, c in enumerate(conds):
                R = [r for r in S if r["condition"] == c]
                for j, m in enumerate(EXTERNAL):
                    v = cell(R, m, key)
                    bp = ax.boxplot([v], positions=[i + (j - 1.5) * 0.19], widths=0.15, patch_artist=True,
                                    showfliers=False, medianprops=dict(color=PP.INK, lw=1.2),
                                    whiskerprops=dict(color=PP.INK2, lw=1), capprops=dict(color=PP.INK2, lw=1))
                    bp["boxes"][0].set(facecolor=colors[m], edgecolor=PP.INK2, lw=0.8, alpha=0.85)
            ax.set_ylabel(lab)
            ax.set_ylim(bottom=0)
            ax.grid(axis="x", visible=False)
            top = max(np.percentile(cell([r for r in S if r["condition"] == c], m, key), 90)
                      for c in conds for m in EXTERNAL[1:])
            ax.set_ylim(0, 1.15 * top)
        axes[1].set_xticks(range(len(conds)))
        axes[1].set_xticklabels([COND_LABEL[c] for c in conds])
        handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colors[m], edgecolor=PP.INK2, lw=0.8) for m in EXTERNAL]
        axes[0].legend(handles, [LABEL[m] for m in EXTERNAL], ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
        PP.headline(fig, f"CIAMR against the baselines, {s} (simulation)",
                    "Boxes: quartiles, whiskers 1.5 IQR, outliers hidden; the axis clips at 1.15 x the 90th percentile "
                    "of the three best methods. 50 trials per condition.")
        fig.subplots_adjust(left=0.08, right=0.98, top=0.85, bottom=0.07, hspace=0.12)
        fig.savefig(f"{fig_dir}/ciamr_{s}_errors.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        for ax, key, lab in zip(axes, ("e_p", rk), ("e_p (mm)", "e_R⊥ (deg)" if rk == "e_R_perp" else "e_R (deg)")):
            for m, c, mk in zip(ABLATIONS, (PP.S1, PP.S2, PP.S3, PP.S4, PP.MUTED, PP.INK2), "osD^vP"):
                ev = np.mean([r["evals"] for r in S if r["method"] == m])
                v = cell(S, m, key)
                ax.errorbar(ev, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt=mk, color=c, ms=8, capsize=3,
                            label=LABEL[m], mfc=c if m == "ciamr-full" else "none", mew=1.8)
            ax.set_xlabel("Mean particle evaluations per trial (all conditions)")
            ax.set_ylabel(f"Mean {lab} (± s.e.)")
            ax.set_ylim(bottom=0)
        axes[0].legend(fontsize=8.5, loc="lower left")
        PP.headline(fig, f"Accuracy against particle evaluations, CIAMR ablations, {s}",
                    "The fixed budget evaluates 30 x 250 = 7500 particles per trial.")
        fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.13, wspace=0.25)
        fig.savefig(f"{fig_dir}/ciamr_{s}_tradeoff.png", dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--out")
    p.add_argument("--fig-dir")
    args = p.parse_args()
    rows = [r for f in args.runs for r in np.load(f, allow_pickle=True)["rows"]]
    text = tables(rows)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")
    if args.fig_dir:
        figures(rows, args.fig_dir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Report of peg_probe_bench.py records (and peg_probe_rl.py score records): per noise level, strategy and probe
count, the SMC estimate's accuracy, P(correct) (mean, AUC, ECE), the exhaustive grid search's accuracy and its
agreement with the SMC, the posterior modes it finds, the weakest Fisher eigenvalue at the truth and contacts; and a
figure of accuracy against probes.

    python scripts/peg_probe_report.py --records BENCH.npz [RL.npz ...] --out REPORT.md --fig FIG.png
"""

import argparse

import numpy as np

import peg_probe as P
from uq_analysis import auc, ece

STRATEGIES = [("random", "random probes"), ("fixed", "fixed plan, believed pose"), ("robust", "fixed plan, over the prior"),
              ("adaptive", "re-planned at each SMC estimate"), ("rl", "RL policy")]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # categorical slots 1-5, in this order


def table(recs):
    L = ["| noise | strategy | probes | cases | correct | P(correct) mean | AUC | ECE | grid correct | grid = SMC | "
         "grid modes (median) | lam1 median | lam1 > 3.84 | contacts |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for noise in sorted({r["noise"] for r in recs}):
        for s, _ in STRATEGIES:
            for k in sorted({r["k"] for r in recs if r["strategy"] == s}):
                R = [r for r in recs if r["noise"] == noise and r["strategy"] == s and r["k"] == k]
                if not R:
                    continue
                y = np.array([r["correct"] for r in R], float)
                pc = np.array([r["p_correct"] for r in R])
                G = [r for r in R if "grid_correct" in r and "grid_est" in r]
                gc = f"{np.mean([r['grid_correct'] for r in G]):.2f}" if G else ""
                agree = f"{np.mean([P.within(r['grid_vs_smc']) for r in G]):.2f}" if G else ""
                modes = f"{np.median([r['grid_modes'] for r in G]):.0f}" if G else ""
                lam = np.array([r["lam"][0] for r in R])
                a = f"{auc(pc, y):.2f}" if 0 < y.mean() < 1 else ""
                L.append(f"| {noise} | {s} | {k} | {len(R)} | {y.mean():.2f} | {pc.mean():.2f} | {a} | {ece(pc, y):.3f} | "
                         f"{gc} | {agree} | {modes} | {np.median(lam):.3g} | {np.mean(lam > 3.84):.2f} | "
                         f"{np.mean([r['hits'] for r in R]):.1f} |")
    return L


def mode_table(recs):
    """Share of each strategy's contacts (all its probes, noise-free, at the truth) by contact mode."""
    from peg_probe_bench import probe
    from peg_warp_model import PegWarpModel
    model = PegWarpModel()
    L = ["| noise | strategy | probes | contacts | " + " | ".join(P.MODES) + " | outer walls |",
         "|---|---|---|---|" + "---|" * (len(P.MODES) + 1)]
    for noise in sorted({r["noise"] for r in recs}):
        for s, _ in STRATEGIES:
            R = [r for r in recs if r["noise"] == noise and r["strategy"] == s]
            if not R:
                continue
            k = max(r["k"] for r in R)
            modes = []
            for r in R:
                if r["k"] == k:
                    _, clean, hit = probe(model, r["truth"], r["actions"])
                    modes.append(P.contact_modes(clean[hit], r["truth"]))
            m = np.concatenate(modes)
            L.append(f"| {noise} | {s} | {k} | {len(m)} | " + " | ".join(f"{np.mean(m == i):.2f}" for i in range(len(P.MODES)))
                     + f" | {np.isin(m, [P.MODES.index(x) for x in P.SIDE_MODES]).mean():.2f} |")
    return L


def figure(recs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pose_filter_plots as PP
    PP.style()
    noises = sorted({r["noise"] for r in recs})
    fig, axes = plt.subplots(1, len(noises) + 1, figsize=(14, 4.9))
    ticks = [1, 2, 4, 5, 6, 8, 12]

    def series(s, noise, value):
        ks = sorted({r["k"] for r in recs if r["strategy"] == s and r["noise"] == noise})
        return ks, [value([r for r in recs if r["strategy"] == s and r["noise"] == noise and r["k"] == k]) for k in ks]

    for ax, noise in zip(axes, noises):
        ends = []
        for (s, label), c in zip(STRATEGIES, COLORS):
            ks, y = series(s, noise, lambda R: np.mean([r["correct"] for r in R]))
            if ks:
                ax.plot(ks, y, "-o", color=c, label=label, zorder=3, markersize=5)
                ends.append((y[-1], ks[-1]))
        placed = []
        for y, k in sorted(ends, reverse=True):  # end values, one label per distinct value
            if all(abs(y - q) > 0.04 for q in placed):
                ax.text(k + 0.3, y, f"{y:.2f}", va="center", fontsize=8.5, color=PP.INK2)
                placed.append(y)
        ax.axvline(5, color=PP.AXIS, lw=1, zorder=1)
        ax.set_xlim(0.5, 13.6)
        ax.set_ylim(0, 1.03)
        ax.set_xticks(ticks)
        ax.set_xlabel("Probes")
        ax.set_title(PP.NOISE_LABEL[noise].capitalize(), fontsize=10.5)
    axes[0].set_ylabel("SMC estimate correct (0.5 mm, 1 deg)")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncol=5, handlelength=1.6, columnspacing=1.2)
    ax = axes[-1]
    noise = noises[-1]
    for (s, label), c in zip(STRATEGIES, COLORS):
        ks, y = series(s, noise, lambda R: np.median([np.sum(np.log(np.maximum(r["lam"], 0) + 0.05)) for r in R]))
        if ks:
            ax.plot(ks, y, "-o", color=c, zorder=3, markersize=5)
    ax.set_xlim(0.5, 13.6)
    ax.set_xticks(ticks)
    ax.set_xlabel("Probes")
    ax.set_ylabel("log det of the Fisher information (median)")
    ax.set_title(f"Information at the truth, {PP.NOISE_LABEL[noise]}", fontsize=10.5)
    PP.headline(fig, "Probing the hole with the peg: a learned policy against designed plans",
                "Hole pose uniform within 5 mm and 5 deg per axis; each probe a guarded move of the upright peg; batch "
                "SMC on the contacts. Grey line: 5 probes, one per identifiable direction (the turn about the axis is not).")
    fig.subplots_adjust(left=0.05, right=0.985, top=0.72, bottom=0.12, wspace=0.25)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fig")
    args = p.parse_args()
    recs = [r for f in args.records for r in np.load(f, allow_pickle=True)["records"]]
    for r in recs:
        if r["strategy"].startswith("rl"):
            r["strategy"] = "rl"
    common = set.intersection(*({(r["case"], r["noise"]) for r in recs if r["strategy"] == s}
                                for s in {r["strategy"] for r in recs}))
    recs = [r for r in recs if (r["case"], r["noise"]) in common]  # the cases every strategy has
    G = [r for r in recs if "grid_time" in r]
    L = ["# Probing the hole with the peg\n",
         "Correct: the bore entry within 0.5 mm per axis and the axis within 1 deg (the turn about the axis is "
         "unobservable). lam1: the weakest identifiable Fisher eigenvalue at the truth (tolerance units). grid = SMC: "
         "the exhaustive 1 mm / 1 deg grid search plus Gauss-Newton lands within tolerance of the SMC estimate.\n"]
    L += table(recs)
    L += ["\n## Contact modes (share of contacts, all probes, at the truth)\n",
          "Outer walls: the peg beside the part, pressing on the tube's, base's or plate's outer wall.\n"]
    L += mode_table(recs)
    if G:
        L.append(f"\nGrid search: median {np.median([r['grid_time'] for r in G]):.1f} s per case (11^6 poses); SMC "
                 f"median {np.median([r['smc_time'] for r in recs if 'smc_time' in r]):.2f} s.")
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    if args.fig:
        figure(recs, args.fig)


if __name__ == "__main__":
    main()

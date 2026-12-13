#!/usr/bin/env python3
"""Tables for the closed-loop estimator arms (rlest_run.py) at one bench condition: per arm, assembled (declared while
seated + pull test) with a Wilson interval, false and missing declarations, paired McNemar tests against the
no-update control, RL4 (the policy without exploration or estimate) and smc; per estimator, its offline accuracy
(rlest_estimate.py) and how accepted right and wrong estimates did against no update on the same cases. Arms on a
case subset (splat) are compared on that subset.

    python scripts/rlest_report.py --dir BENCH/rlest/T30z --rl4 BENCH/T30z_stop/RL4 > REPORT_TABLES.md
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

TOL = (5.0, 5.0)


def outcomes(path):
    with open(Path(path) / "episodes.csv") as f:
        rows = list(csv.DictReader(f))
    return {int(r["episode"]): r for r in rows}


def ok(r):
    return r["pull_ok"] == "True"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a, b, cases):
    only_a = sum(ok(a[c]) and not ok(b[c]) for c in cases)
    only_b = sum(ok(b[c]) and not ok(a[c]) for c in cases)
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--rl4", required=True)
    ap.add_argument("--arms", nargs="+", default=["noupdate", "oracle", "mpf", "ciamr", "smc", "smc_g90", "prims",
                                                  "prims_g90", "splat", "splat_g90"])
    args = ap.parse_args()
    d = Path(args.dir)
    arms = {"RL4": outcomes(args.rl4)}
    for a in args.arms:
        if (d / a / "episodes.csv").exists():
            arms[a] = outcomes(d / a)
    subset = {"splat": lambda c: c % 5 == 0, "splat_g90": lambda c: c % 5 == 0}
    print("| arm | cases | assembled | 95% CI | false done | never declared | vs no update (only arm / only no "
          "update, p) | vs RL4 | vs smc |")
    print("|---|---|---|---|---|---|---|---|---|")
    for a, rec in arms.items():
        cases = sorted(c for c in rec if subset.get(a, lambda c: True)(c))
        k = sum(ok(rec[c]) for c in cases)
        lo, hi = wilson(k, len(cases))
        fd = np.mean([rec[c]["stopped"] == "True" and not ok(rec[c]) for c in cases])
        nd = np.mean([rec[c]["stopped"] != "True" and not ok(rec[c]) for c in cases])
        cells = []
        for ref in ("noupdate", "RL4", "smc"):
            if ref == a or ref not in arms:
                cells.append("-")
                continue
            x, y, p = mcnemar(rec, arms[ref], cases)
            cells.append(f"{x} / {y}, p {p:.2g}")
        print(f"| {a} | {len(cases)} | {100 * k / len(cases):.1f}% | {100 * lo:.1f}-{100 * hi:.1f} | "
              f"{100 * fd:.1f}% | {100 * nd:.1f}% | " + " | ".join(cells) + " |")

    print("\nOffline accuracy (true pose in the estimate's frame; cases with contact). Within: 5 mm and 5 deg. "
          "Closed loop by estimate: assembled when the estimate is right / wrong, against no update on the same "
          "cases.\n")
    print("| estimator | cases | within 5 / 5 | median e_p mm | median e_R deg | p90 e_R deg | P >= 0.9 share | "
          "within among P >= 0.9 | right: arm vs no update | wrong: arm vs no update |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    nu = arms.get("noupdate")
    for m in ("mpf", "ciamr", "smc", "prims", "splat"):
        f = d / "est" / f"{m}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        ep, er = np.linalg.norm(z["err"][:, :3], axis=1), np.linalg.norm(z["err"][:, 3:], axis=1)
        w = (ep <= TOL[0]) & (er <= TOL[1])
        P = z["p_correct"]
        hp = np.nan_to_num(P, nan=-1) >= 0.9
        gate = f"{hp.mean():.2f}" if np.isfinite(P).any() else "-"
        prec = f"{w[hp].mean():.2f}" if hp.any() else "-"
        cl = []
        arm = arms.get(m)
        for sel in (w, ~w):
            cs = [int(c) for c in z["case"][sel]]
            if arm is None or nu is None or not cs:
                cl.append("-")
                continue
            cl.append(f"{np.mean([ok(arm[c]) for c in cs]):.2f} vs {np.mean([ok(nu[c]) for c in cs]):.2f} "
                      f"(n {len(cs)})")
        print(f"| {m} | {len(w)} | {w.mean():.3f} | {np.median(ep):.2f} | {np.median(er):.2f} | "
              f"{np.percentile(er, 90):.1f} | {gate} | {prec} | " + " | ".join(cl) + " |")


if __name__ == "__main__":
    main()

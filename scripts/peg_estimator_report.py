#!/usr/bin/env python3
"""Tabulate peg_estimator_bench.py runs: per noise, each estimator's correct rate (paired McNemar against the bench's
SMC), its search and identifiability failures, time; the truth's-basin ceiling; and the per-contact sigmas.

    python scripts/peg_estimator_report.py RUN.npz [RUN2.npz ...]
"""

import sys

import numpy as np
from scipy.stats import binomtest

from peg_estimator_bench import ESTIMATORS, SEARCH_GAP
import peg_probe as P


DECISIONS = ("smc-mean", "smc-tol", "smc-tol4k", "smc-tol-sig.4", "smc-tol-sig.2")


def mcnemar(a, b):
    """Exact McNemar p of paired booleans a, b."""
    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))
    return 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10).pvalue


def main():
    rows = [r for f in sys.argv[1:] for r in np.load(f, allow_pickle=True)["rows"] if "res" in r]
    print(f"{len(rows)} observation sets, {len({r['case'] for r in rows})} cases")
    for noise in sorted({r["noise"] for r in rows}):
        R = [r for r in rows if r["noise"] == noise]
        tm = np.array([P.within(r["err_tm"]) for r in R])
        agree = np.mean([r["res"]["smc"]["correct"] == r["bench_correct"] for r in R])
        print(f"\nnoise {noise}: {len(R)} sets; the truth's own basin within tolerance {tm.mean():.3f} (ceiling for a "
              f"MAP estimator); smc reproduces the bench's verdict in {agree:.3f}")
        base = np.array([r["res"]["smc"]["correct"] for r in R])
        print(f"  {'estimator':13s} {'correct':>8s} {'vs smc':>7s} {'McNemar p':>9s} {'search fail':>11s} "
              f"{'ambiguous':>9s} {'median s':>8s}")
        for name in ESTIMATORS:
            S = [r for r in R if name in r["res"]]
            if not S:
                continue
            c = np.array([r["res"][name]["correct"] for r in S])
            b = np.array([r["res"]["smc"]["correct"] for r in S])
            t = np.median([r["res"][name]["time"] for r in S])
            if name in DECISIONS:  # not a cost minimum: no search failure to tell
                print(f"  {name:13s} {c.mean():8.3f} {c.mean() - b.mean():+7.3f} {mcnemar(b, c):9.3g} {'-':>11s} "
                      f"{'-':>9s} {t:8.2f}")
                continue
            fail = np.array([r["res"][name]["L"] > r["L_tm"] + SEARCH_GAP for r in S])
            amb = ~c & ~fail
            print(f"  {name:13s} {c.mean():8.3f} {c.mean() - b.mean():+7.3f} {mcnemar(b, c):9.3g} {fail.mean():11.3f} "
                  f"{amb.mean():9.3f} {t:8.2f}")
        cols = [n for n in ("smc", "grid") + DECISIONS[1:] if any(n in r["res"] for r in R)]
        print(f"  by strategy and probes (correct: {' / '.join(cols)} / truth's basin)")
        for strategy in ("random", "fixed", "robust", "adaptive"):
            for k in sorted({r["k"] for r in R}):
                S = [r for r in R if r["strategy"] == strategy and r["k"] == k]
                if S:
                    f = lambda n: np.mean([r["res"][n]["correct"] for r in S if n in r["res"]])
                    print(f"    {strategy:8s} k {k:2d} (n {len(S):3d}): " + " / ".join(f"{f(n):.2f}" for n in cols)
                          + f" / {np.mean([P.within(r['err_tm']) for r in S]):.2f}")
        sig = np.concatenate([r["res"]["smc-sig-i"]["sigmas"] for r in R if "smc-sig-i" in r["res"]] or [np.zeros(0)])
        if len(sig):
            q = np.percentile(sig, [5, 25, 50, 75, 95])
            print(f"  per-contact sigma (mm) 5/25/50/75/95%: {np.round(q, 3)}")
        for name in DECISIONS[1:]:
            m = np.array([r["res"][name]["mass"] for r in R if name in r["res"]])
            c = np.array([r["res"][name]["correct"] for r in R if name in r["res"]])
            if len(m):
                print(f"  {name}: mean posterior mass within tolerance {m.mean():.3f}, correct {c.mean():.3f}")


if __name__ == "__main__":
    main()

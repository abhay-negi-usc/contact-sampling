#!/usr/bin/env python3
"""Tables of fg_bench.py's runs: per geometry, condition, method and init, X's per-axis RMS and mean error (mm,
deg; the peg without its spin), success, how often the local solve ends at the truth-started descent's optimum
(same) or above a lower one it missed (gap), and the Laplace covariance's calibration (NEES, 90% coverage).

    python scripts/fg_report.py /media/rp/Elements1/abhay_ws/contact-sampling/factor_graph/*.npz
"""

import sys

import numpy as np
from scipy.stats import chi2

AXES = ["x", "y", "z", "rx", "ry", "rz"]


def main():
    rows = []
    for f in sys.argv[1:]:
        rows += list(np.load(f, allow_pickle=True)["rows"])
    keys = []
    for r in rows:
        k = (r["geometry"], r["condition"], r["method"], r["init"])
        if k not in keys:
            keys.append(k)
    for geo in dict.fromkeys(k[0] for k in keys):
        keep = [0, 1, 2, 3, 5] if geo == "peg" else list(range(6))
        names = [AXES[j] if not (geo == "peg" and j == 1) else "depth" for j in keep]
        for cond in dict.fromkeys(k[1] for k in keys if k[0] == geo):
            print(f"\n### {geo}, {cond}\n")
            print("| method | init | RMS " + " / ".join(names) + " | mean " + " / ".join(names)
                  + " | success | same as truth's | gap | NEES median (dof) | 90% cover |")
            print("|---" * 8 + "|")
            for k in keys:
                if k[0] != geo or k[1] != cond:
                    continue
                rs = [r for r in rows if (r["geometry"], r["condition"], r["method"], r["init"]) == k]
                E = np.array([r["err"] for r in rs])[:, keep]
                nees = np.array([r["nees"] for r in rs])
                same = [r.get("same_as_truth") for r in rs]
                gap = [r.get("gap") for r in rs]
                fmt = lambda v: f"{np.mean(v):.2f}" if v[0] is not None else "-"
                print(f"| {k[2]} | {k[3]} | " + " / ".join(f"{v:.3f}" for v in np.sqrt(np.mean(E ** 2, 0))) + " | "
                      + " / ".join(f"{v:+.3f}" for v in E.mean(0)) + f" | {np.mean([r['success'] for r in rs]):.2f} | "
                      f"{fmt(same)} | {fmt(gap)} | {np.median(nees):.1f} ({len(keep)}) | "
                      f"{np.mean(nees < chi2.ppf(0.9, len(keep))):.2f} |")


if __name__ == "__main__":
    main()

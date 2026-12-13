#!/usr/bin/env python3
"""Score the paired explicit (paper pipeline) vs implicit (RL policy, no estimator) runs on ONE criterion, 2026-12-12.

    python compare_explicit_implicit.py --paper RESULTS_DIR [...] --rl CAMPAIGN_DIR [...] [--pairs paired_paper_40.csv]

Both are scored with the paper's success criteria (assembly_config.json success_criteria; hook: |x|, |y| <= 5, |z| <= 10 mm,
|a|, |b|, |c| <= 15 deg) applied to the FINAL hook pose in the TRUE eyelet frame (x, y, z mm, KUKA ABC deg):
  paper : results/<run>/trial_*/metadata.json results.final_pose_error_mm_deg (the true final pose vs the success pose)
  RL    : campaign_v7/<run>/episode_NNN.npz: inv(T_true) T_bf[last policy step] T_fh (the pose it declared at, before the pull
          test); also its own outcome (declared + pull test) from summary.json
Cases are paired by their initial offset (paper initialization.initial_error_base_to_hole_mm_deg, RL belief) against the
--pairs CSV; reported: per-method success, the 2x2 paired table and an exact McNemar test, times, final errors.
"""
import argparse
import glob
import json
import os
from math import comb

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

A0 = "/home/rp/abhay_ws/sunrise-wrapper-a0"


def abc(Rm):
    a, b, c = R.from_matrix(Rm).as_euler("ZYX", degrees=True)
    return np.array([a, b, c])


def ok(e, sc):
    lim = np.array([sc["final_pos_error_max_mm_x"], sc["final_pos_error_max_mm_y"], sc["final_pos_error_max_mm_z"],
                    sc["final_rot_error_max_deg_a"], sc["final_rot_error_max_deg_b"], sc["final_rot_error_max_deg_c"]])
    return bool(np.all(np.abs(np.asarray(e, float)) <= lim))


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", nargs="+", required=True)
    ap.add_argument("--rl", nargs="+", required=True)
    ap.add_argument("--pairs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "paired_paper_40.csv"))
    ap.add_argument("--assembly", default="hook_v6")
    ap.add_argument("--out", help="per-case CSV")
    a = ap.parse_args()
    sc = json.load(open(os.path.join(A0, "config", "assembly_config.json")))[a.assembly]["success_criteria"]
    P = pd.read_csv(a.pairs)
    B = P[[f"init_error_{c}" for c in ("x_mm", "y_mm", "z_mm", "a_deg", "b_deg", "c_deg")]].values

    def case_of(bias):
        d = np.abs(B - np.asarray(bias, float)).max(1)
        i = int(np.argmin(d))
        return i if d[i] < 0.05 else None

    rows = {}
    for rd in a.paper:
        for f in sorted(glob.glob(os.path.join(rd, "trial_*/metadata.json"))):
            m = json.load(open(f)); r = m.get("results") or {}
            if not r or r.get("final_pose_error_mm_deg") is None:
                continue
            k = case_of(np.asarray(m["initialization"]["initial_error_base_to_hole_mm_deg"], float).reshape(-1))
            if k is None:
                continue
            e = np.asarray(r["final_pose_error_mm_deg"], float).reshape(-1)
            rows.setdefault(k, {}).update(paper_ok=ok(e, sc), paper_own=bool(r.get("actual_success_end")),
                                          paper_s=float(r.get("trial_duration_s") or np.nan),
                                          paper_err=np.round(e, 2).tolist(), paper_cause=r.get("failure_cause"))
    for rd in a.rl:
        S = json.load(open(os.path.join(rd, "summary.json")))
        for t in S.get("trials", []):
            f = os.path.join(rd, f"episode_{int(t['trial']):03d}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f, allow_pickle=True)
            if len(z["T_bf"]) == 0:
                continue
            H = np.linalg.inv(z["T_true"]) @ z["T_bf"][-1] @ z["T_fh"]
            e = np.r_[H[:3, 3] * 1e3, abc(H[:3, :3])]
            k = int(t["case"])
            rows.setdefault(k, {}).update(rl_ok=ok(e, sc), rl_own=bool(t.get("success")),
                                          rl_s=float((t.get("wall_end") or np.nan) - (t.get("wall_start") or np.nan)),
                                          rl_err=np.round(e, 2).tolist(), rl_outcome=t.get("outcome"))
    D = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    both = D.dropna(subset=["paper_ok", "rl_ok"]) if {"paper_ok", "rl_ok"} <= set(D.columns) else D.iloc[:0]
    if a.out:
        D.to_csv(a.out)
    print(f"criterion (paper success_criteria, {a.assembly}): {sc}")
    for name, col, own, tcol in (("explicit (paper pipeline)", "paper_ok", "paper_own", "paper_s"), ("implicit (RL policy, no estimator)", "rl_ok", "rl_own", "rl_s")):
        if col in D:
            d = D.dropna(subset=[col])
            print(f"{name:36s}: {int(d[col].sum())}/{len(d)} by the criterion | own success {int(d[own].sum())}/{len(d)} | "
                  f"median trial {np.nanmedian(d[tcol]):.0f} s")
    if len(both):
        n11 = int((both.paper_ok & both.rl_ok).sum()); n10 = int((both.paper_ok & ~both.rl_ok.astype(bool)).sum())
        n01 = int((~both.paper_ok.astype(bool) & both.rl_ok).sum()); n00 = len(both) - n11 - n10 - n01
        print(f"paired ({len(both)} cases run by both): both {n11}, explicit only {n10}, implicit only {n01}, neither {n00} | "
              f"exact McNemar p = {mcnemar(n10, n01):.3f}")


if __name__ == "__main__":
    main()

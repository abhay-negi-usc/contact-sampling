#!/usr/bin/env python3
"""Fit the GRAVITY CORRECTION of the hook wrench (kuka_hook_deploy.WrenchModel.gcorr) from campaign episodes.

Under impedance control the iiwa's free-space reading of the v7 hook drifts with orientation after the start tare
(Dec 9 2026: |F| median 3.4 N, p99 7.2 N with the hook > 8 mm from the eyelet; 21 % of the >= 6 N contact samples).
Model (hook frame, relative to the tare pose):
    w_hook(corrected) = w_hook - [g_h - g_h0, 1] @ A        A (4, 6): N and N m per unit change of the gravity direction
g_h the unit gravity direction (base -z) in the hook frame, g_h0 at the tare pose. Fitted by least squares on the SETTLED
samples (each chunk's last --settled s, the samples the SMC labels) whose hook is > --sep-min mm clear of the eyelet
CAD at the calibrated true pose (T_true), i.e. it needs runs whose eyelet calibration is valid. Wrenches are rebuilt from
chunk_raw and the tare (uncorrected, also for runs recorded with a correction). Reports a held-out check (fit on even
trials, test on odd ones, through WrenchModel.hook_correction: the robot's own code path) and writes the fit on all.

    python fit_hook_gcorr.py RUN_DIR [RUN_DIR ...] --exclude 20261209_043958_paper_edge/episode_011 --out gcorr.json
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kuka_hook_deploy as D  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("runs", nargs="+")
ap.add_argument("--exclude", nargs="*", default=[], help="episodes to leave out (substring of the path)")
ap.add_argument("--sep-min", type=float, default=8.0, help="free space: hook this far (mm) from the CAD at truth")
ap.add_argument("--settled", type=float, default=0.1, help="each chunk's last s (the SMC's contact samples)")
ap.add_argument("--contact-n", type=float, default=6.0, help="the SMC's contact threshold, for the report")
ap.add_argument("--out", required=True)
a = ap.parse_args()

torch.zeros(1, device="cuda")                               # CUDA before the model (driver init order)
import kuka_hook_smc as S  # noqa: E402
import rlest_estimate as R  # noqa: E402
M = R.model()

files = sorted(f for r in a.runs for f in glob.glob(os.path.join(r, "episode_*.npz")))
files = [f for f in files if not any(x in f for x in a.exclude)]
E = []
for f in files:
    z = np.load(f)
    if "chunk_T" not in z.files or "T_true" not in z.files or not len(z["chunk_t"]):
        continue
    T, t, st, Tfh = z["chunk_T"], z["chunk_t"], z["chunk_step"], z["T_fh"]
    k = np.zeros(len(T), bool)
    for s in np.unique(st):
        i = np.flatnonzero(st == s)
        k[i[t[i] >= t[i][-1] - a.settled - 1e-9]] = True
    P = S.bel_poses(T[k], z["T_true"], Tfh)
    with torch.no_grad():
        pts = M.hook_points(np.asarray(P, dtype=np.float64))
        sep = np.concatenate([M.fast_separations(torch.zeros(1, 6, device=pts.device), pts[i:i + 4000])[0].cpu().numpy()
                              for i in range(0, len(P), 4000)])
    w = D.hook_wrench_from_flange(z["chunk_raw"][k] - z["tare"], Tfh)          # uncorrected (campaign: theta = 0)
    gF0 = D.WrenchModel.gravity_dir_flange(z["T_bf"][0][:3, :3])               # the tare pose (step 0)
    E.append(dict(f=f, sep=sep, R=T[k][:, :3, :3], w=w, Tfh=Tfh, gF0=gF0))
print(f"{len(E)} episodes ({len(files)} files after --exclude)", flush=True)


def design(e, m):
    dg = (D.WrenchModel.gravity_dir_flange(e["R"][m]) - e["gF0"]) @ e["Tfh"][:3, :3]
    return np.c_[dg, np.ones(len(dg))]


def fit(es):
    X = np.concatenate([design(e, e["sep"] > a.sep_min) for e in es])
    Y = np.concatenate([e["w"][e["sep"] > a.sep_min] for e in es])
    return np.linalg.lstsq(X, Y, rcond=None)[0], len(Y)


def report(es, A, name):
    """Free-space |F| and the share of >= contact-n samples that are free space, before / after (robot code path)."""
    F0, F1, C0, C1 = [], [], [], []
    for e in es:
        wm = D.WrenchModel()
        wm.gcorr, wm.g0_F = A, e["gF0"]
        w1 = e["w"] - wm.hook_correction(e["R"], e["Tfh"])
        fr, at = e["sep"] > a.sep_min, np.abs(e["sep"]) <= 3.0
        f0, f1 = np.linalg.norm(e["w"][:, :3], axis=1), np.linalg.norm(w1[:, :3], axis=1)
        F0.append(f0[fr]); F1.append(f1[fr]); C0.append(f0[at]); C1.append(f1[at])
    F0, F1, C0, C1 = map(np.concatenate, (F0, F1, C0, C1))
    c = a.contact_n
    false0 = np.sum(F0 >= c) / max(np.sum(F0 >= c) + np.sum(C0 >= c), 1)
    false1 = np.sum(F1 >= c) / max(np.sum(F1 >= c) + np.sum(C1 >= c), 1)
    r = dict(free_n=int(len(F0)), free_F_median=[float(np.median(F0)), float(np.median(F1))],
             free_F_p99=[float(np.percentile(F0, 99)), float(np.percentile(F1, 99))],
             free_ge_contact=[float(np.mean(F0 >= c)), float(np.mean(F1 >= c))],
             false_share_of_contacts=[float(false0), float(false1)],
             surface_ge_contact=[float(np.mean(C0 >= c)), float(np.mean(C1 >= c))])
    print(f"{name}: free-space samples {r['free_n']}: |F| median {r['free_F_median'][0]:.2f} -> {r['free_F_median'][1]:.2f} N, "
          f"p99 {r['free_F_p99'][0]:.2f} -> {r['free_F_p99'][1]:.2f}; >= {c:g} N {r['free_ge_contact'][0]:.1%} -> "
          f"{r['free_ge_contact'][1]:.1%}; false share of >= {c:g} N samples {false0:.1%} -> {false1:.1%}; "
          f"surface samples >= {c:g} N {r['surface_ge_contact'][0]:.0%} -> {r['surface_ge_contact'][1]:.0%}", flush=True)
    return r


A_tr, n_tr = fit(E[0::2])
tr = report(E[0::2], A_tr, "train (even)")
te = report(E[1::2], A_tr, "TEST (odd)")
A, n = fit(E)
allr = report(E, A, "all (final fit)")
np.set_printoptions(precision=3, suppress=True)
print("A (rows: dg_x, dg_y, dg_z, constant; columns: Fx Fy Fz N, Tx Ty Tz N m):\n", A)
json.dump(dict(A=A.tolist(), model="w_hook -= [g_h - g_h0, 1] @ A (hook frame; g_h0 at the tare pose)",
               source=[os.path.abspath(r) for r in a.runs], exclude=a.exclude, episodes=len(E), samples=n,
               sep_min=a.sep_min, settled=a.settled, fitted=time.strftime("%Y-%m-%d %H:%M"),
               test_false_contacts=te["false_share_of_contacts"], test_free_F_median=te["free_F_median"],
               heldout=te, train=tr, all=allr), open(a.out, "w"), indent=1)
print("wrote", a.out)

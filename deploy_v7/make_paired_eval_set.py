#!/usr/bin/env python3
"""Paired offsets for an explicit (paper pipeline) vs implicit (RL policy, no estimator) comparison, 2026-12-12.

One list of initial belief errors, written for both methods so every case is run with the SAME offset and the SAME start:
  OUT.npz  the RL campaign's eval set (kuka_hook_campaign.py --eval-set, --error-scale 1): pos (mm) / quat (wxyz) = the start
           pose in the BELIEVED eyelet frame = the nominal path's waypoint at --start (the paper's start_traj_fraction), err =
           (mm, rotation vector deg) = the true eyelet in the believed frame
  OUT.csv  the paper pipeline's replay list (experiment.failure_replay: true, failure_replay_csv): init_error_{x,y,z}_mm,
           init_error_{a,b,c}_deg (KUKA ABC) = hole_observation_bias, success False (replay mode runs those rows)
Conventions: paper observed = true * bias (complex_assembly_motion: init_error = inv(T_true) T_observed = bias); RL belief =
true * inv(E) (kuka_hook_campaign / e2e_sim: E = the true eyelet in the belief frame) -> E = inv(bias): identical beliefs.

Offsets: --n cases uniform within --bounds (the paper's hole_observation_bias, uniform interior: x 5, y 15, z 0 mm, ABC 5 deg),
seeded; or --from-runs paper result dirs (each trial's initial_error_base_to_hole_mm_deg, in order).
Or --corners N: the paper's range-bound test (hole_observation_bias_boundary_sample): every dim with a non-zero bound at
+-bound (hook: 2^5 = 32 corners), in seeded cycles that each visit every corner once, reshuffled per cycle as the paper's
permutation schedule; N cases.
    python make_paired_eval_set.py --n 40 --seed 20261212 --out paired_paper_40
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

TRAJ = "/home/rp/abhay_ws/sim_local/auto_traj/deploy_hook/hook_auto_assembly_dsat8.csv"   # same first rows as the hand path


def abc_to_T(b):
    """(x, y, z mm, a, b, c deg KUKA: a about z, b about y, c about x; R = Rz(a) Ry(b) Rx(c)) -> 4x4 (mm)."""
    T = np.eye(4)
    T[:3, :3] = R.from_euler("ZYX", b[3:], degrees=True).as_matrix()
    T[:3, 3] = b[:3]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--bounds", type=float, nargs=6, default=[5, 15, 0, 5, 5, 5], help="mm x3, deg ABC x3 (uniform +-)")
    ap.add_argument("--from-runs", nargs="*", help="paper result dirs: take their trials' initial errors instead")
    ap.add_argument("--corners", type=int, help="N cases at the corners of --bounds (the paper's boundary sampling)")
    ap.add_argument("--traj", default=TRAJ)
    ap.add_argument("--start", type=float, default=0.1, help="start_traj_fraction (the paper's)")
    ap.add_argument("--out", required=True, help="output prefix: PREFIX.npz (RL) and PREFIX.csv (paper replay)")
    a = ap.parse_args()

    if a.from_runs:
        B = []
        for rd in a.from_runs:
            for f in sorted(glob.glob(os.path.join(rd, "trial_*/metadata.json"))):
                ini = (json.load(open(f)).get("initialization") or {}).get("initial_error_base_to_hole_mm_deg")
                if ini is not None:
                    B.append(np.asarray(ini, float).reshape(-1))
        B = np.array(B)
        src = "paper runs: " + ", ".join(os.path.basename(r.rstrip("/")) for r in a.from_runs)
    elif a.corners:
        import itertools
        bnd = np.asarray(a.bounds, float)
        nz = np.flatnonzero(bnd)
        C = []
        for signs in itertools.product((-1.0, 1.0), repeat=len(nz)):
            b = np.zeros(6)
            b[nz] = np.asarray(signs) * bnd[nz]
            C.append(b)
        C = np.array(C)
        rng = np.random.default_rng(a.seed)
        B = np.concatenate([C[rng.permutation(len(C))] for _ in range(-(-a.corners // len(C)))])[:a.corners]
        src = f"corners of +-{a.bounds} ({len(C)} corners, seeded cycles, seed {a.seed}; the paper's boundary sampling)"
    else:
        rng = np.random.default_rng(a.seed)
        B = rng.uniform(-1, 1, (a.n, 6)) * np.asarray(a.bounds)
        src = f"uniform within +-{a.bounds} (paper hole_observation_bias, interior), seed {a.seed}"

    d = pd.read_csv(a.traj)
    k = int(round(a.start * (len(d) - 1)))
    p0 = d[["x", "y", "z"]].values[k] * 1e3
    q_xyzw = d[["qx", "qy", "qz", "qw"]].values[k]
    q_wxyz = np.r_[q_xyzw[3], q_xyzw[:3]]

    err = []
    for b in B:
        E = np.linalg.inv(abc_to_T(b))
        err.append(np.r_[E[:3, 3], R.from_matrix(E[:3, :3]).as_rotvec(degrees=True)])
    err = np.array(err)
    n = len(B)
    np.savez(a.out + ".npz", pos=np.repeat(p0[None], n, 0), quat=np.repeat(q_wxyz[None], n, 0), err=err, seed=a.seed,
             bounds=np.asarray(a.bounds, float), start_clear_mm=np.full(n, np.nan), source=src,
             note=f"paired with {os.path.basename(a.out)}.csv (paper replay); start = {os.path.basename(a.traj)} at {a.start}")
    pd.DataFrame({"trial": np.arange(n), "success": False,
                  "init_error_x_mm": B[:, 0], "init_error_y_mm": B[:, 1], "init_error_z_mm": B[:, 2],
                  "init_error_a_deg": B[:, 3], "init_error_b_deg": B[:, 4], "init_error_c_deg": B[:, 5]}).to_csv(a.out + ".csv", index=False)
    # self-check: the believed eyelet (in the true frame) is the same under both conventions
    worst = max(np.abs(abc_to_T(b) - np.linalg.inv(np.r_[np.c_[R.from_rotvec(e[3:], degrees=True).as_matrix(), e[:3]], [[0, 0, 0, 1]]])).max()
                for b, e in zip(B, err))
    print(f"{n} paired cases ({src}); start {np.round(p0, 1)} mm at progress {a.start}; convention check max |diff| {worst:.1e}")
    print(f"  RL eval set   : {a.out}.npz   (kuka_hook_campaign.py --eval-set ... --cases 0-{n - 1} --error-scale 1)")
    print(f"  paper replay  : {a.out}.csv   (experiment.failure_replay: true, failure_replay_csv)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The CAD SMC (kuka_hook_smc.estimate_local, unchanged) on the RCIM paper's hook_v1 hardware observations
(sunrise-wrapper results/hook_v1_20260528_153208: 70 trials x 7 chunks, belief error x +-5, y +-15 mm, a/b/c +-5 deg),
paired with the paper's own estimator (MIP / ICP on the hook_v1 map) at every chunk (observations.npz chunk_errors).

Frames: contact-sampling's hook / eyelet frames are sunrise's peg / hole frames; poses x y z (m) a b c (deg, ZYX).
Contacts: samples of chunks 0..k with |F| >= --contact-n (the iiwa's estimate reads ~4 N in free space on hook_v1,
so no free-space evidence by default). Estimate in the belief (initial observed hole) frame, scored against the true hole.

    python smc_paper_hook_v1.py RUN_DIR --out paper_smc.json [--axes xyz|6dof] [--bound ...]
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import kuka_hook_smc as S


def tf(p):
    p = np.asarray(p, float).reshape(-1, 6)
    T = np.tile(np.eye(4), (len(p), 1, 1))
    T[:, :3, :3] = Rotation.from_euler("ZYX", p[:, 3:], degrees=True).as_matrix()
    T[:, :3, 3] = p[:, :3]
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--axes", choices=["xyz", "6dof"], default="xyz")
    ap.add_argument("--bound", type=float, nargs=6, default=[10, 22, 6, 5, 5, 5])
    ap.add_argument("--contact-n", type=float, default=8.0)
    ap.add_argument("--free-n", type=float, default=0.0)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--robust", type=float, default=4.0)
    ap.add_argument("--particles", type=int, default=1024)
    ap.add_argument("--max-samples", type=int, default=150)
    ap.add_argument("--trials", type=int, nargs="+")
    ap.add_argument("--hook-yaw", type=float, default=0.0, help="deg: the hook turned about its own z (v1 vs v3+ mount)")
    ap.add_argument("--eyelet-yaw", type=float, default=0.0, help="deg: the eyelet turned about its z")
    ap.add_argument("--center", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    help="mm, belief frame: the box's centre (a CAD-to-real offset)")
    a = ap.parse_args()
    bound = np.asarray(a.bound, float)
    out = []
    for d in sorted(glob.glob(str(Path(a.run) / "trial_*"))):
        t = int(d[-3:])
        if a.trials is not None and t not in a.trials:
            continue
        m = json.load(open(Path(d) / "metadata.json"))
        z = np.load(Path(d) / "observations.npz", allow_pickle=True)
        T_true = tf(m["setup"]["true_base_to_hole_pose_m_deg"])[0]
        T_bel = tf(m["initialization"]["observed_base_to_hole_pose_m_deg"])[0]
        T_bel = T_bel @ tf(np.r_[np.asarray(a.center) * 1e-3, 0, 0, 0])[0]  # the box around the centre
        P, W = [], []
        rows = []
        for k in range(len(z["chunk_base_to_peg_obs"])):
            P.append(np.asarray(z["chunk_base_to_peg_obs"][k], float))
            W.append(np.asarray(z["chunk_wrench"][k], float))
            Pc, Wc = np.concatenate(P), np.concatenate(W)
            H = np.einsum("ij,njk->nik", np.linalg.inv(T_bel), tf(Pc))  # peg (hook) in the belief frame
            H = np.einsum("ij,njk,kl->nil", tf([0, 0, 0, a.eyelet_yaw, 0, 0])[0], H, tf([0, 0, 0, a.hook_yaw, 0, 0])[0])
            poses = np.c_[H[:, :3, 3] * 1e3, Rotation.from_matrix(H[:, :3, :3]).as_quat(scalar_first=True)]
            f = np.linalg.norm(Wc[:, :3], axis=1)
            c = S.thin(poses[f >= a.contact_n], a.max_samples)
            free = S.thin(poses[f < a.free_n], 200) if a.free_n > 0 else None
            if len(c) < 3:
                continue
            info, t0 = {}, time.perf_counter()
            g, pc = S.estimate_local(c, bound, t * 100 + k, a.sigma, a.robust or None, a.particles, a.axes, free,
                                     3.0, 0.5, 200, info, True)
            Tg = T_bel @ tf(np.r_[g[:3] * 1e-3, 0, 0, 0])[0]
            Tg[:3, :3] = T_bel[:3, :3] @ Rotation.from_rotvec(np.radians(g[3:])).as_matrix()
            E = np.linalg.inv(T_true) @ Tg  # estimate in the true hole frame
            e6 = np.r_[E[:3, 3] * 1e3, Rotation.from_matrix(E[:3, :3]).as_euler("ZYX", degrees=True)]
            pe = np.asarray(z["chunk_errors"][k], float)
            rows.append({"chunk": k, "k": len(c), "g": g, "p": pc, "s": time.perf_counter() - t0,
                         "edge": bool(np.any(np.abs(g[:3]) >= 0.95 * bound[:3])),
                         "err6": e6, "paper_err6": np.r_[pe[:3] * 1e3, pe[3:]],
                         **{key: info.get(key) for key in ("fit", "free_pen", "rival_dll", "rival_g")}})
        e0 = np.linalg.inv(T_true) @ T_bel
        out.append({"trial": t, "bias": m["initialization"]["initial_error_base_to_hole_mm_deg"][0],
                    "prior6": np.r_[e0[:3, 3] * 1e3, Rotation.from_matrix(e0[:3, :3]).as_euler("ZYX", degrees=True)],
                    "success": (m.get("results") or {}).get("success"), "rows": rows})
        r = rows[-1] if rows else None
        if r:
            print(f"trial {t}: SMC err xy {np.round(r['err6'][:2], 1)} p {r['p']:.2f} | paper xy "
                  f"{np.round(r['paper_err6'][:2], 1)} abc {np.round(r['paper_err6'][3:], 1)}", flush=True)
        Path(a.out).write_text(json.dumps(out, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)))


if __name__ == "__main__":
    main()

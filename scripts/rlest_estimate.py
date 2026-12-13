#!/usr/bin/env python3
"""Offline estimates of the eyelet pose for rlest_run.py's lookup arms, from its record arm's inputs
(INPUTS/case*.npz: robot-frame hook poses at contact, hook-frame wrenches, the belief = the identity). Every method
sees the same evenly thinned samples (at most --max-samples) and never the truth, which only scores the result.

  smc     the exact (CAD) objective searched globally: tempered SMC (pose_filters.smc) on the GPU separation model
          (contact_gpu), uniform prior +-bound per axis about the belief, Gaussian residuals sigma; the point
          estimate is the tolerance-mass pose (uq_analysis.max_mass over the particles and the polished modes),
          P(correct) its posterior mass within --tol
  splat   the same SMC with the splat field (splat_map.SplatField, built from the reference map's contacts and
          their wrench normals; no CAD) as the objective
  ciamr   CIAMR-full (ciamr.py) against a reference set from the map, Gaussian prior with the uniform's SD
  prims   fg_assoc.Prims (prims+p: the wrench's contact point vs the eyelet's surface, plus the separation), a
          local LM started at smc's estimate; P(correct) is smc's
  mpf     the earlier manifold particle filter, translation-only (contact_estimators, est_T30z_trans-style)

Writes OUT/<method>.npz: case, pos (mm), quat (wxyz), p_correct (nan if none), err (the true pose in the
estimate's frame: x, y, z mm, rotation vector deg), time_s, k (samples recorded), used.

    python scripts/rlest_estimate.py --inputs DIR/inputs --out DIR/est --methods smc
"""

import argparse
import glob
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import pose_filters as PF
import uq_analysis as UQ

TOL = (5.0, 5.0)  # mm, deg: P(correct)'s tolerance


def g_of(pos, quat):
    return np.r_[pos, Rotation.from_quat(quat, scalar_first=True).as_rotvec(degrees=True)]


def pose_of(g):
    return np.asarray(g[:3], float), Rotation.from_rotvec(g[3:], degrees=True).as_quat(scalar_first=True)


def load(inputs):
    cases = []
    for f in sorted(glob.glob(f"{inputs}/case*.npz")):
        z = np.load(f)
        cases.append({k: z[k] for k in z.files})
    return cases


def thin(c, n):
    idx = np.unique(np.linspace(0, c["k"] - 1, min(int(c["k"]), n)).astype(int))
    return c["poses"][idx], c["wrench"][idx]


_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        import contact_gpu as G
        _MODEL = G.GpuContactModel()
    return _MODEL


def smc_estimate(prob, seed, n, tol):
    out = PF.smc(prob, n=n, seed=seed)
    best, _, modes, mcost = PF.polish(prob, out)
    w = PF.normalise(out["logw"]).cpu().numpy()
    x = out["x"].cpu().numpy().astype(np.float64)
    draw = x[np.random.default_rng(seed).choice(len(x), 2048, p=w / w.sum())]
    est, mass = UQ.max_mass(draw, tol, extra=modes.cpu().numpy())
    return est, mass, best.cpu().numpy().astype(np.float64)


def run_smc(cases, args):
    rows = []
    for c in cases:
        poses, _ = thin(c, args.max_samples)
        t0 = time.perf_counter()
        prob = PF.Problem(model(), poses, args.sigma, args.bound)
        est, mass, _ = smc_estimate(prob, int(c["case"]), args.particles, TOL)
        rows.append(row(c, est, mass, time.perf_counter() - t0, len(poses)))
        log(rows[-1])
    return rows


def row(c, est, p, dt, used):
    truth = g_of(c["truth_pos"], c["truth_quat"])
    e = UQ.relative_many(truth[None], np.asarray(est, float))[0]
    pos, quat = pose_of(est)
    return {"case": int(c["case"]), "pos": pos, "quat": quat, "g": np.asarray(est, float), "p_correct": p,
            "err": e, "time_s": dt, "k": int(c["k"]), "used": used}


def log(r):
    e = r["err"]
    print(f"case {r['case']:3d} k {r['k']:5d}: |e_p| {np.linalg.norm(e[:3]):6.2f} mm, |e_R| "
          f"{np.linalg.norm(e[3:]):6.2f} deg, P {r['p_correct']:.2f}, {r['time_s']:.1f} s", flush=True)


MAP = "/media/rp/Elements1/abhay_ws/contact-sampling/hook_rl/bench_nominal/map/hook_sim_map_T30.csv"
EST_MPF = "/media/rp/Elements1/abhay_ws/contact-sampling/hook_rl/bench_nominal/est_T30z_trans.json"


def mat_of(poses):
    """(k, 7: mm, wxyz) -> (k, 4, 4) mm."""
    T = np.zeros((len(poses), 4, 4))
    T[:, :3, :3] = Rotation.from_quat(poses[:, 3:], scalar_first=True).as_matrix()
    T[:, :3, 3], T[:, 3, 3] = poses[:, :3], 1.0
    return T


def g_of_mat(X):
    """(4, 4) mm -> g (mm, rotation vector deg)."""
    return np.r_[X[:3, 3], Rotation.from_matrix(X[:3, :3]).as_rotvec(degrees=True)]


def mat_of_g(g):
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = Rotation.from_rotvec(g[3:], degrees=True).as_matrix(), g[:3]
    return X


def ref_map(n, seed, cache_dir, source=None):
    """n reference contacts (true eyelet frame): poses (n, 4, 4) mm, wrenches (n, 6: N, N m, hook frame), drawn
    from the MPF's map (other policies' episodes; source None) or from a mapping run of this protocol (source: its
    record directory, other cases). Cached."""
    tag = "" if source is None else "_proto"
    path = Path(cache_dir) / f"map{tag}_{n}_{seed}.npz"
    if path.exists():
        z = np.load(path)
        return z["T"], z["W"]
    if source is None:
        import pandas as pd
        a = pd.read_csv(MAP).values
    else:
        parts = [np.load(f) for f in sorted(glob.glob(f"{source}/case*.npz"))]
        a = np.concatenate([np.c_[z["true_poses"][:, :3], z["true_poses"][:, [4, 5, 6, 3]], z["wrench"]]
                            for z in parts if z["k"] > 0])
    a = a[np.random.default_rng(seed).choice(len(a), n, replace=False)]
    T = np.zeros((n, 4, 4))
    T[:, :3, :3] = Rotation.from_quat(a[:, 3:7]).as_matrix()  # x, y, z, w
    T[:, :3, 3], T[:, 3, 3] = a[:, :3], 1.0
    np.savez(path, T=T, W=a[:, 7:13])
    return T, a[:, 7:13]


def to_m(T):
    T = np.array(T, float, copy=True)
    T[..., :3, 3] *= 1e-3
    return T


def run_ciamr(cases, args):
    import ciamr as C
    Tref, _ = ref_map(args.n_ref, 1, args.out, args.mapping)
    solver = C.make(to_m(Tref), "full", axis=2)
    s = args.bound / math.sqrt(3)  # the uniform prior's SD
    sd = np.r_[[s * 1e-3] * 3, [math.radians(s)] * 3]
    rows = []
    for c in cases:
        poses, _ = thin(c, args.max_samples)
        t0 = time.perf_counter()
        X, _ = solver.run(to_m(mat_of(poses)), np.eye(4), sd, np.random.default_rng([int(c["case"]), 5]))
        X = np.array(X, float)
        X[:3, 3] *= 1e3
        rows.append(row(c, g_of_mat(X), math.nan, time.perf_counter() - t0, len(poses)))
        log(rows[-1])
    return rows


def run_mpf(cases, args):
    import json
    from contact_estimators import ContactEstimator
    cfg = json.loads(Path(EST_MPF).read_text())
    est = ContactEstimator(cfg.pop("kind"), MAP, **cfg)
    rows = []
    for c in cases:
        poses, wr = thin(c, args.max_samples)
        t0 = time.perf_counter()
        pos, quat = est.estimate(poses, wr, c["prior_pos"], c["prior_quat"])
        rows.append(row(c, g_of(pos, quat), math.nan, time.perf_counter() - t0, len(poses)))
        log(rows[-1])
    return rows


def calibrate_prims_real(A, sep, T, W, sdn, sdp, sdw):
    """fg_assoc.calibrate_prims with recorded MuJoCo wrenches instead of synthetic ones: the RMS of Prims' point
    and normal rows at the truth (X = I) on reference contacts from other episodes, floored at 1."""
    import fg_contact as F
    Z = torch.as_tensor(T[None], dtype=F.F64, device=F.DEV)
    Wt = torch.as_tensor(W[None], dtype=F.F64, device=F.DEV)
    obj = A.Prims(sep, Z, Wt, sdn, sdp, sdw)
    r = obj._block(torch.eye(4, dtype=F.F64, device=F.DEV)[None])
    cst = torch.where(obj.ok[..., None], (r ** 2).sum(-1), torch.full_like(r[..., 0], math.inf))
    B, K, Cn, M = cst.shape
    k = cst.view(B, K, Cn * M).argmin(-1)
    best = r.view(B, K, Cn * M, 5).gather(2, k[..., None, None].expand(B, K, 1, 5))[:, :, 0][obj.ok.any(-1)]
    sd = float(best[:, 0].pow(2).mean().sqrt())
    sn = float(best[:, 1:4].pow(2).mean().sqrt() * math.sqrt(3 / 2))
    return max(sd, 1.0), max(sn, 1.0)


NM = np.r_[1, 1, 1, 1e3, 1e3, 1e3]  # (N, N m) -> (N, N mm)


def run_prims(cases, args):
    import fg_assoc as A
    import fg_bench as FB
    import fg_contact as F
    z = np.load(Path(args.out) / "smc.npz")
    seed_g = {int(c): (g, p) for c, g, p in zip(z["case"], z["g"], z["p_correct"])}
    sep = F.Separation("hook")
    s = args.bound / math.sqrt(3)
    sdn, sdp = FB.noise_sd("nominal"), np.r_[[s] * 3, [math.radians(s)] * 3]
    sdw = np.r_[[FB.WRENCH_NOISE["ft"][0]] * 3, [FB.WRENCH_NOISE["ft"][1]] * 3]
    Th, Wh = ref_map(2000, 2, args.out)
    phi = sep(torch.as_tensor(Th, dtype=F.F64, device=F.DEV)).cpu().numpy()
    sphi = max(float(np.sqrt(np.mean(phi ** 2))), 0.005)
    scale = calibrate_prims_real(A, sep, Th, Wh * NM, sdn, sdp, sdw)
    print(f"prims: sigma_phi {sphi:.3f} mm, scales {scale[0]:.2f} / {scale[1]:.2f}", flush=True)
    rows = []
    for c in cases:
        g0, p = seed_g[int(c["case"])]
        poses, wr = thin(c, args.max_samples)
        t0 = time.perf_counter()
        Z = torch.as_tensor(mat_of(poses)[None], dtype=F.F64, device=F.DEV)
        W = torch.as_tensor((wr * NM)[None], dtype=F.F64, device=F.DEV)
        obj = A.Prims(sep, Z, W, sdn, sdp, sdw, sigma_phi=sphi, scale=scale)
        fit = F.lm(obj, torch.as_tensor(mat_of_g(g0)[None], dtype=F.F64, device=F.DEV), iters=200)
        rows.append(row(c, g_of_mat(fit["X"][0].cpu().numpy()), p, time.perf_counter() - t0, len(poses)))
        log(rows[-1])
    return rows


def run_splat(cases, args):
    """SMC on the exact splat field (rlest_splat), Cauchy at the held-out scale; no CAD."""
    import rlest_splat as RS
    path = Path(args.out) / f"splat_map{'_proto' if args.mapping else ''}_{args.n_map}.npz"
    if path.exists():
        m = dict(np.load(path))
    else:
        T, W = ref_map(args.n_map, 1, args.out, args.mapping)
        m = RS.build_map(T, W)
        np.savez(path, **m)
    field = RS.ExactField(m)
    Th, _ = ref_map(2000, 2, args.out, args.mapping)  # held-out map contacts at the truth: the kernel's scale
    f = field.residuals(torch.zeros(1, 6, device=RS.DEV), torch.as_tensor(Th, dtype=torch.float32, device=RS.DEV))
    f = f[0].cpu().numpy().astype(float)
    s = 1.4826 * float(np.median(np.abs(f - np.median(f))))
    print(f"splat: {len(m['mu'])} splats, Cauchy scale {s:.4f} mm-eq", flush=True)
    rows = []
    for c in cases:
        poses, _ = thin(c, args.max_samples)
        t0 = time.perf_counter()
        prob = RS.SplatProblem(field, poses, s, args.bound)
        est, mass, _ = smc_estimate(prob, int(c["case"]), args.particles, TOL)
        rows.append(row(c, est, mass, time.perf_counter() - t0, len(poses)))
        log(rows[-1])
    return rows


METHODS = {"smc": run_smc, "ciamr": run_ciamr, "mpf": run_mpf, "prims": run_prims, "splat": run_splat}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="+", required=True, choices=list(METHODS))
    ap.add_argument("--max-samples", type=int, default=300)
    ap.add_argument("--particles", type=int, default=4096)
    ap.add_argument("--sigma", type=float, default=0.05, help="residual SD, mm (pose_filter_bench at noise 0)")
    ap.add_argument("--bound", type=float, default=30.0, help="uniform prior half-width per axis (mm, deg)")
    ap.add_argument("--cases", type=int, nargs="+", help="only these case indices")
    ap.add_argument("--n-ref", type=int, default=24000, help="ciamr's reference contacts from the map")
    ap.add_argument("--tag", default="", help="suffix of the output file")
    ap.add_argument("--n-map", type=int, default=48000, help="splat's map contacts")
    ap.add_argument("--every", type=int, default=1, help="only cases whose index is a multiple of this")
    ap.add_argument("--mapping", help="splat / ciamr reference from this mapping run's record directory (default: "
                    "the MPF's map)")
    args = ap.parse_args()
    cases = [c for c in load(args.inputs) if c["k"] >= 3 and (args.cases is None or int(c["case"]) in args.cases)
             and int(c["case"]) % args.every == 0]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for m in args.methods:
        rows = METHODS[m](cases, args)
        np.savez(out / f"{m}{args.tag}.npz", **{k: np.array([r[k] for r in rows]) for k in rows[0]})
        e = np.array([r["err"] for r in rows])
        ok = UQ.within(e, TOL)
        print(f"{m}: {len(rows)} cases, within {TOL}: {ok.mean():.3f}; median |e_p| "
              f"{np.median(np.linalg.norm(e[:, :3], axis=1)):.2f} mm, |e_R| {np.median(np.linalg.norm(e[:, 3:], axis=1)):.2f} deg")


if __name__ == "__main__":
    main()

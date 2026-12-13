#!/usr/bin/env python3
"""Fit the hook mount (flange -> hook) and the taught success pose to contact probes (kuka_hook_probe.py).

Parameters (12): dh, the mount's correction (hook frame: mm, rotation vector deg), T_fh' = T_fh se3(dh); ds, how the
hook sat on the bar when the success pose was taught (eyelet frame), the true eyelet T_e' = T_succ T_fh' se3(ds). A
probe step's measured flange pose T_m puts the hook at H = T_e'^-1 T_m T_fh' in the eyelet frame, and
hook_warp_contact.WarpContact gives its separation s(H) (exact near contact; inside the eyelet only its sign).

Residuals: every measured pose, max(0, -s) / SIGMA_FREE (the robot was there, so the hook was not inside the
eyelet); a confident contact, also s / SIGMA_CONTACT (on the surface): a probe stopped for contact whose last step
the hook followed by less than CONTACT_ADVANCE of the step (on the robot, Sunrise's force reading and the arm's
friction also stop probes in free space, and a sliding contact keeps advancing: those count as clear only); priors
ds / SEAT_SIGMA and dh / MOUNT_SIGMA. scipy least_squares (soft_l1) from the
nominal and from random starts; the best is reported with standard deviations (Gauss-Newton at the optimum), the
residuals before and after, and the corrected --flange-to-hook and --success-flange (the flange pose that puts the
hook at the eyelet frame, the sim's seated pose). Sim probes (--sim) carry their true errors: those are compared.

    conda run -n mujoco_env python scripts/kuka_hook_calib_fit.py PROBES.npz [PROBES2.npz ...] [--out FIT.json]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import kuka_hook_deploy as D
from kuka_hook_probe import kuka_pose, se3

SIGMA_CONTACT, SIGMA_FREE = 0.5, 0.25  # mm
CONTACT_ADVANCE = 0.35
SEAT_SIGMA = np.array([2.0, 4.0, 1.5, 6.0, 6.0, 10.0])  # across the bar, along it, up (mm); rotations (deg)
MOUNT_SIGMA = np.array([6.0, 6.0, 6.0, 8.0, 8.0, 8.0])
NAMES = [f"{g} {a}" for g in ("mount", "seat") for a in ("x mm", "y mm", "z mm", "rx deg", "ry deg", "rz deg")]


def last_advance(z, meta, pr, T_bel, T_fh):
    """How much of its last step the hook followed (measured travel along the probe / the step)."""
    idx = np.where(z["probe"] == pr["probe"])[0]
    d, r = np.array(pr["d"]), np.array(pr["r"])
    S = D.inv_tf(T_bel) @ np.array(pr["start"]) @ T_fh
    H = D.inv_tf(T_bel) @ z["T_meas"][idx[-2:]] @ T_fh
    if len(idx) == 1:
        H = np.stack([S, H[0]])
    if d.any():
        step = meta["step_mm"] if meta["set"] == "threaded" else meta.get("step_outside_mm", meta["step_mm"])
        return float((H[1, :3, 3] - H[0, :3, 3]) * 1e3 @ d / step)
    turn = Rotation.from_matrix(H[1, :3, :3] @ H[0, :3, :3].T).as_rotvec()
    return float(np.degrees(turn) @ r / meta["step_deg"])


def load(paths, contact_advance=CONTACT_ADVANCE):
    """(measured flange poses (n, 4, 4), confident contact (n,) bool, used (n,) bool, meta of the first file)."""
    T, contact, used, metas = [], [], [], []
    for path in paths:
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        if metas and (meta["flange_to_hook"] != metas[0]["flange_to_hook"]
                      or meta["success_flange"] != metas[0]["success_flange"]):
            raise SystemExit(f"{path}: probed with another mount or success pose than {paths[0]}")
        T_fh = D.kuka_tf(np.asarray(meta["flange_to_hook"][:3]) * 1e-3, meta["flange_to_hook"][3:])
        T_bel = D.kuka_tf(np.asarray(meta["success_flange"][:3]) * 1e-3, meta["success_flange"][3:]) @ T_fh
        probes = json.loads(str(z["probes"]))
        stops = {p["probe"]: p["stop"] for p in probes}
        sure = {p["probe"] for p in probes if p["stop"] == "contact" and p["n"]
                and last_advance(z, meta, p, T_bel, T_fh) < contact_advance}
        probe = z["probe"]
        c = z["contact"].astype(bool) & np.isin(probe, list(sure))
        ok = np.array([stops[int(j)] != "abort force" for j in probe])
        print(f"{path}: {len(probes)} probes, {int(z['contact'].sum())} stopped for contact, {len(sure)} confident")
        T.append(z["T_meas"]), contact.append(c), used.append(ok), metas.append(meta)
    return np.concatenate(T), np.concatenate(contact), np.concatenate(used), metas[0]


def hook_poses(theta, T_m, T_fh, T_succ):
    """The hook in the eyelet frame for parameters theta: (n, 6) mm, rotation vector deg."""
    T_fh2 = T_fh @ se3(theta[:6])
    H = D.inv_tf(T_succ @ T_fh2 @ se3(theta[6:])) @ T_m @ T_fh2
    return np.hstack([H[:, :3, 3] * 1e3, np.degrees(Rotation.from_matrix(H[:, :3, :3]).as_rotvec())])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("probes", type=Path, nargs="+")
    p.add_argument("--starts", type=int, default=12, help="random starts besides the nominal")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--contact-advance", type=float, default=CONTACT_ADVANCE)
    p.add_argument("--mount-sigma", type=float, nargs=6, default=MOUNT_SIGMA.tolist(), help="prior, mm and deg")
    p.add_argument("--seat-sigma", type=float, nargs=6, default=SEAT_SIGMA.tolist(), help="prior, mm and deg")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    from hook_warp_contact import WarpContact

    T_m, contact, used, meta = load(args.probes, args.contact_advance)
    T_fh = D.kuka_tf(np.asarray(meta["flange_to_hook"][:3]) * 1e-3, meta["flange_to_hook"][3:])
    T_succ = D.kuka_tf(np.asarray(meta["success_flange"][:3]) * 1e-3, meta["success_flange"][3:])
    c_idx, f_idx = np.where(used & contact)[0], np.where(used)[0]
    print(f"{len(T_m)} probe steps from {len(args.probes)} file(s): {len(c_idx)} confident contacts; all must be clear")
    geo = WarpContact(verbose=False)
    mount_sigma, seat_sigma = np.asarray(args.mount_sigma), np.asarray(args.seat_sigma)

    def sep(theta):
        return geo.separation(hook_poses(theta, T_m, T_fh, T_succ))

    def residuals(theta):
        s = sep(theta)
        return np.concatenate([s[c_idx] / SIGMA_CONTACT, np.maximum(0.0, -s[f_idx]) / SIGMA_FREE,
                               theta[6:] / seat_sigma, theta[:6] / mount_sigma])

    def report(theta, name):
        s = sep(theta)
        sc, sf = s[c_idx], s[f_idx]
        print(f"  {name}: contacts |s| median {np.median(np.abs(sc)):.2f} mm, p90 {np.percentile(np.abs(sc), 90):.2f}, "
              f"inside >0.5 mm {np.sum(sc < -0.5)}, clear >1 mm {np.sum(sc > 1)}; poses inside >0.5 mm "
              f"{np.sum(sf < -0.5)} of {len(sf)} (min {sf.min():.1f})")
        return {"contact_abs_median_mm": float(np.median(np.abs(sc))), "contact_abs_p90_mm": float(np.percentile(np.abs(sc), 90)),
                "free_inside": int(np.sum(sf < -0.5))}

    rng = np.random.default_rng(args.seed)
    x0s = [np.zeros(12)] + [rng.uniform(-1, 1, 12) * np.concatenate([mount_sigma, seat_sigma]) / 2
                            for _ in range(args.starts)]
    best = None
    for x0 in x0s:
        r = least_squares(residuals, x0, loss="soft_l1", f_scale=1.0, diff_step=1e-3, max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    th = best.x
    J = best.jac
    cov = np.linalg.pinv(J.T @ J) * max(1.0, 2 * best.cost / max(len(best.fun) - 12, 1))
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    print("residuals")
    before = report(np.zeros(12), "nominal")
    after = report(th, "fitted ")
    print("parameters (fitted +- sd)")
    for k in range(12):
        print(f"  {NAMES[k]:14s} {th[k]:+7.2f} +- {sd[k]:.2f}")
    strong = [(NAMES[i], NAMES[j], corr[i, j]) for i in range(12) for j in range(i + 1, 12) if abs(corr[i, j]) > 0.9]
    if strong:
        print("poorly separated (|correlation| > 0.9): " + "; ".join(f"{a} / {b} {c:+.2f}" for a, b, c in strong))
    T_fh2 = T_fh @ se3(th[:6])
    T_e2 = T_succ @ T_fh2 @ se3(th[6:])
    mount = kuka_pose(T_fh2, meta["flange_to_hook"])
    success = kuka_pose(T_e2 @ D.inv_tf(T_fh2), meta["success_flange"])
    print(f"--flange-to-hook {' '.join(f'{v:.2f}' for v in mount)}")
    print(f"--success-flange {' '.join(f'{v:.2f}' for v in success)}")
    out = {"probes": [str(x) for x in args.probes], "theta": th.tolist(), "sd": sd.tolist(), "names": NAMES,
           "flange_to_hook": mount, "success_flange": success, "before": before, "after": after,
           "contacts": len(c_idx), "free": len(f_idx)}
    if meta.get("sim"):
        true = np.concatenate([meta["sim_mount_error"], meta["sim_seat_error"]])
        print("sim truth: " + " ".join(f"{n.split()[0][0]}{n.split()[1]} {t:+.1f}" for n, t in zip(NAMES, true)))
        print("  fit - truth: " + " ".join(f"{d:+.2f}" for d in th - true))
        out["truth"] = true.tolist()
    path = args.out or args.probes[0].parent / "calib_fit.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Offline tests of estimator ideas on recorded hook v7 campaign trials (2026-12-10). Nothing here is used live:
kuka_hook_smc is imported unchanged.

Every live estimate of each trial (all phases) is re-run from the contacts / free space up to the step it was asked
at (as kuka_hook_smc replay does, wrenches rebuilt gravity-corrected), with --bound / --axes / --robust as given.
With --ideas, two more things per estimate:

  probe  the belief the robot would hold at that moment (the last estimate this replay accepted under the live rule:
         P >= gate, not on the box edge, fit >= 0.75, free-space penalty <= 10; the prior, g = 0, before any) is
         scored on the current contacts: its fit, free-space penalty and loglik margin to the new estimate. Tests
         BELIEF REVOCATION (drop an accepted belief the later contacts contradict) and the PRIOR CHECK (the prior
         itself contradicted: no assembly in it).
  trim   when the estimate is on the box edge or misfits (fit < 0.75: contacts the CAD does not explain, e.g. the
         fixture), Gauss-Newton from a grid over the box, the best interior optimum's inliers (contacts within
         3 mm of the CAD there) and the SMC again on the inliers only. Tests INLIER RE-ESTIMATION against x-edge
         pinning.

    python smc_ideas.py RUN_DIR... --gcorr G.json --out ideas_A.json --ideas
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import kuka_hook_smc as S
from kuka_hook_smc import D

INLIER_MM = 3.0


def build(poses, bound, a, free):
    """The estimator's problem for these samples (as estimate_local builds it, xyz: rotations held at zero)."""
    import torch
    import pose_filters as PF
    import rlest_estimate as R
    prob = PF.Problem(R.model(), np.asarray(poses, dtype=np.float64), a.sigma, bound, robust=a.robust or None)
    if free is not None and len(free):
        S.add_free(prob, free, bound, a.axes, a.free_margin, a.free_sigma, a.free_max, True)
    if a.axes == "xyz":
        full = prob.residuals
        prob.residuals = lambda g: full(torch.cat([g[:, :3], torch.zeros_like(g[:, 3:])], 1))
    return prob


def ll_at(prob, g):
    import torch
    with torch.no_grad():
        return float(prob.loglik(torch.as_tensor(np.asarray(g, dtype=np.float64)[None], dtype=torch.float32,
                                                 device=prob.dev))[0])


def probe(prob, g_bel, g_est, a):
    st = {}
    S.fit_stats(prob, g_bel, a.sigma, st)
    return {"bel_fit": st["fit"], "bel_pen": st["free_pen"], "bel_dll": ll_at(prob, g_est) - ll_at(prob, g_bel)}


def trim(prob, poses, free, bound, a, seed):
    """Inlier re-estimate (module docstring): dict or None."""
    import torch
    import pose_filters as PF
    b = bound
    seeds = np.array([[x, y, z, 0, 0, 0] for x in np.linspace(-0.8, 0.8, 5) * b[0]
                      for y in np.linspace(-0.9, 0.9, 9) * b[1] for z in (-0.5 * b[2], 0.0, 0.5 * b[2])], float)
    x = torch.as_tensor(seeds, dtype=torch.float32, device=prob.dev)
    xg, _, _ = PF.gauss_newton(prob, x, iters=30, held=(3, 4, 5) if a.axes == "xyz" else ())
    with torch.no_grad():
        ll = prob.loglik(xg).cpu().numpy().astype(np.float64)
        r = (prob.residuals(xg)[:, :prob.k] * a.sigma).abs().cpu().numpy()
    xg = xg.cpu().numpy().astype(np.float64)
    inner = np.all(np.abs(xg[:, :3]) < 0.9 * b[:3], axis=1)
    if not inner.any():
        return None
    j = int(np.argmax(np.where(inner, ll, -np.inf)))
    keep = r[j] < INLIER_MM
    n_in = int(keep.sum())
    out = {"g0": xg[j].round(3).tolist(), "n_in": n_in, "inlier_frac": n_in / max(prob.k, 1)}
    if n_in < 10:
        return out
    info = {}
    g, pc = S.estimate_local(poses[keep], bound, seed, a.sigma, a.robust or None, a.particles, a.axes, free,
                             a.free_margin, a.free_sigma, a.free_max, info, True)
    out.update({"g": g, "p": pc, "edge": bool(np.any(np.abs(g[:3]) >= 0.95 * bound[:3])),
                **{k: info.get(k) for k in ("fit", "free_pen", "rival_dll")}})
    return out


def accept(e, gate):
    return (e["p"] >= gate and not e["edge"] and (e.get("fit") is None or e["fit"] >= 0.75)
            and (e.get("free_pen") is None or e["free_pen"] <= 10.0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--gcorr", type=Path, required=True)
    p.add_argument("--axes", choices=["6dof", "xyz"], default="xyz")
    p.add_argument("--bound", type=float, nargs=6, default=[10, 22, 6, 5, 5, 5])
    p.add_argument("--robust", type=float, default=4.0)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--particles", type=int, default=1024)
    p.add_argument("--max-samples", type=int, default=150)
    p.add_argument("--free-max", type=int, default=200)
    p.add_argument("--free-n", type=float, default=1.5)
    p.add_argument("--free-margin", type=float, default=3.0)
    p.add_argument("--free-sigma", type=float, default=0.5)
    p.add_argument("--contact-n", type=float, default=6.0)
    p.add_argument("--rest-s", type=float, default=0.1)
    p.add_argument("--gate", type=float, default=0.8)
    p.add_argument("--every", type=int, default=1, help="assembly-phase estimates: only every n-th")
    p.add_argument("--ideas", action="store_true")
    p.add_argument("--trials", type=int, nargs="+", help="only these trial numbers")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    bound = np.asarray(a.bound, float)
    out = []
    done = set()
    if Path(a.out).exists():  # resume
        out = json.loads(Path(a.out).read_text())
        done = {(r["run"], r["trial"]) for r in out}
    for run in a.runs:
        run = Path(run)
        trials = {}
        for line in open(run / "trials.jsonl"):
            if line.strip():
                r = json.loads(line)
                if "wall_end" in r:
                    trials[r["trial"]] = r
        for t, r in sorted(trials.items()):
            if a.trials is not None and t not in a.trials:
                continue
            if (run.name, t) in done or not (run / f"episode_{t:03d}.npz").exists():
                continue
            z = np.load(run / f"episode_{t:03d}.npz")
            st = z["chunk_step"]
            T_c, T_true, T_fh = z["T_base_bel"], z["T_true"], z["T_fh"]
            wm = D.WrenchModel()
            wm.load_gcorr(a.gcorr)
            wm.g0_F = D.WrenchModel.gravity_dir_flange(z["T_bf"][0][:3, :3])
            W = D.hook_wrench_from_flange(z["chunk_raw"] - z["tare"], T_fh) - wm.hook_correction(
                z["chunk_T"][:, :3, :3], T_fh)
            steps = np.unique(st)
            chunks = [{"t": z["chunk_t"][st == k], "T": z["chunk_T"][st == k], "w_hook": W[st == k]} for k in steps]
            rf, af = r.get("retrace_from") or 10 ** 9, r.get("assemble_from") or 10 ** 9
            g_bel = np.zeros(6)
            new, n2 = [], 0
            for i, e in enumerate(r.get("est_list") or []):
                ph = 0 if e["step"] < rf else (1 if e["step"] < af else 2)
                if ph == 2:
                    n2 += 1
                    if (n2 - 1) % a.every:
                        continue
                ch = [c for k, c in zip(steps, chunks) if k <= e["step"]]
                poses = S.contact_poses(ch, T_c, T_fh, a.contact_n, a.rest_s)
                if len(poses) < 3:
                    continue
                poses = S.thin(poses, a.max_samples)
                free = S.free_poses(ch, T_c, T_fh, a.free_n)
                info, t0 = {}, time.perf_counter()
                seed = t * 1000 + i
                g, pc = S.estimate_local(poses, bound, seed, a.sigma, a.robust or None, a.particles, a.axes, free,
                                         a.free_margin, a.free_sigma, a.free_max, info, True)
                ax = slice(0, 3) if a.axes == "xyz" else slice(0, 6)
                T_g = T_c @ D.pose_tf(g[:3], g[3:])
                rec = {"i": i, "step": e["step"], "phase": ph, "k": len(poses), "free": info.get("free", 0),
                       "g": g, "p": pc, "edge": bool(np.any(np.abs(g[ax]) >= 0.95 * bound[ax])),
                       "err": S.pose_err(T_g, T_true)[0], "err_deg": S.pose_err(T_g, T_true)[1],
                       "err6": S.err6_of(D.inv_tf(T_true) @ T_g),
                       **{k: info.get(k) for k in ("fit", "free_pen", "rival_dll", "rival_g", "best_dll")},
                       "live_p": e["p"], "live_err": e["err_mm"], "live_used": e.get("used_as_belief")}
                rec["s"] = time.perf_counter() - t0
                if a.ideas:
                    prob = build(poses, bound, a, free)
                    rec["bel_g"] = g_bel.round(3).tolist()
                    rec["bel_err"] = S.pose_err(T_c @ D.pose_tf(g_bel[:3], g_bel[3:]), T_true)[0]
                    rec.update(probe(prob, g_bel, g, a))
                    if rec["edge"] or (rec["fit"] is not None and rec["fit"] < 0.75):
                        tr = trim(prob, poses, free, bound, a, seed)
                        if tr is not None and "g" in tr:
                            tr["err"] = S.pose_err(T_c @ D.pose_tf(tr["g"][:3], tr["g"][3:]), T_true)[0]
                        rec["trim"] = tr
                    rec["s_all"] = time.perf_counter() - t0
                if accept(rec, a.gate):
                    g_bel = np.asarray(g, float).copy()
                new.append(rec)
            e0 = D.inv_tf(T_c) @ T_true
            out.append({"run": run.name, "trial": t, "case": r["case"], "wall_start": r.get("wall_start"),
                        "outcome": r["outcome"], "success": r["success"], "seated": r.get("seated"),
                        "true6": S.err6_of(e0), "prior": S.pose_err(T_c, T_true)[0], "rf": rf, "af": af,
                        "new": new})
            ts = [x["s"] for x in new]
            print(f"{run.name} t{t} case {r['case']}: {len(new)} estimates, {np.median(ts) if ts else 0:.1f} s each",
                  flush=True)
            Path(a.out).write_text(json.dumps(out, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)))


if __name__ == "__main__":
    main()

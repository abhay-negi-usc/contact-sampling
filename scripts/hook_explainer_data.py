#!/usr/bin/env python3
"""Data for the 3Blue1Brown-style explainer (hook_explainer_manim.py): 2-D toy geometry, a toy tempered SMC run,
and the real hook numbers it quotes. Plain numpy, scipy and scikit-image (the system python3).

The toys, in Manim units:
- a disk of radius R_DISK beside a square: its C-obstacle is the square grown by the radius (analytic, in Manim);
- a rod (half-length ROD_HALF, radius ROD_RAD) beside the same square: one C-obstacle slice per rod angle;
- a cup (a U of three boxes) and the same disk: the C-obstacle's boundary, cut into contact modes by the cup feature
  the disk touches (an edge or a corner), and an assembly path that slides along it into the seated corner;
- blind estimation: the cup at an unknown offset g, explored by the disk along a commanded path (pushed out of the
  cup where it presses on it). Every sample is a point: a touch (on the true cup's contact manifold, with noise) or a
  free pose (outside it). The touches alone fit two placements of the cup (the left wall's top or the right wall's);
  the free poses rule the wrong one out (it would put the cup's bottom where the disk moved freely). Score maps over
  g: the touches' cumulative score, the free poses' (a one-sided penalty where a placement puts the disk inside the
  cup, as kuka_hook_smc.add_free); and an adaptive tempered SMC on both (as pose_filters.smc: resample on L^dbeta
  keeping ESS at half, random-walk Metropolis moves) with its particles at every stage.

    python3 scripts/hook_explainer_data.py --out DIR
"""

import argparse
import json
from pathlib import Path

import numpy as np
from skimage import measure

R_DISK = 0.25
SQUARE = (0.0, 0.0, 0.6)  # centre x, y, half size
ROD_HALF, ROD_RAD = 0.6, 0.06
CUP = [(-0.85, 0.15, 0.15, 0.85), (0.85, 0.15, 0.15, 0.85), (0.0, -0.55, 1.0, 0.15)]  # boxes: cx, cy, hx, hy
G_TRUE = np.array([0.62, -0.2])
G_ALT = G_TRUE - np.array([1.7, 0.0])  # the other placement the touches fit: the right wall's top where the left's is
PRIOR = 1.5  # the offset's prior: uniform in +-PRIOR (both placements inside)
# the exploration: commanded waypoints (x, y, pressing); down the left of the cup, under where its bottom would be if
# the touched top were the right wall's, up beside it, then onto the left wall's top and across it, rounding its corners
EXPLORE = [(-1.45, 1.55, 0), (-1.45, -0.75, 0), (-0.72, -0.75, 0), (-0.72, 1.35, 0), (-0.5, 1.35, 0), (-0.5, 0.95, 1),
           (0.04, 0.95, 1), (0.04, 1.6, 0)]
STEP = 0.05  # sample spacing along the commanded path
SIGMA = 0.05  # visible bands; the toy is an illustration


def sdf_box(p, cx, cy, hx, hy):
    q = np.abs(p - np.array([cx, cy])) - np.array([hx, hy])
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(np.max(q, axis=-1), 0)


def sdf_cup(p):
    return np.min([sdf_box(p, *b) for b in CUP], axis=0)


def contours(f, xs, ys, level=0.0):
    """Zero-level curves of f on the grid (xs, ys), as (n, 2) point lists in the plane."""
    out = []
    for c in measure.find_contours(f, level):
        out.append(np.c_[np.interp(c[:, 1], np.arange(len(xs)), xs), np.interp(c[:, 0], np.arange(len(ys)), ys)])
    return out


def cup_closest(p):
    """The closest point on the cup to p (2,)."""
    best = None
    for cx, cy, hx, hy in CUP:
        q = np.clip(p, [cx - hx, cy - hy], [cx + hx, cy + hy])
        d = np.linalg.norm(p - q)
        if best is None or d < best[0]:
            best = (d, q)
    return best[1]


def physical_feature(p):
    """The cup's physical feature the disk at p touches: ('face', direction, line) for a face (coplanar box faces are
    one face) or ('corner', x, y) for a corner, from the closest point on the cup."""
    q = cup_closest(p)
    n = p - q
    n /= np.linalg.norm(n)
    if abs(n[0]) > 1 - 1e-6 or abs(n[1]) > 1 - 1e-6:  # a face: the normal is an axis
        ax = 0 if abs(n[0]) > 0.5 else 1
        return ("face", ax, int(np.sign(n[ax])), round(float(q[ax]), 4))
    return ("corner", round(float(q[0]), 4), round(float(q[1]), 4))


def feature_name(f):
    """A plain name for a physical feature of the cup."""
    if f[0] == "corner":
        x, y = f[1], f[2]
        if y < 0:
            return f"{'left' if x < 0 else 'right'} bottom corner"
        wall = "left" if x < 0 else "right"
        outer = abs(x) > 0.85
        return f"{wall} wall, {'outer' if outer else 'inner'} top corner"
    _, ax, sign, line = f
    if ax == 1:
        return "underside" if sign < 0 else ("floor" if line < 0 else None)
    wall = "left" if line < 0 else "right"
    return f"{wall} wall, {'outside' if (sign < 0) == (line < 0) else 'inside'} face"


def cup_feature(p):
    """The cup feature closest to point p: (box, 'edge' index 0-3 or 'corner' index 4-7)."""
    best = None
    for b, (cx, cy, hx, hy) in enumerate(CUP):
        q = np.clip(p, [cx - hx, cy - hy], [cx + hx, cy + hy])  # closest point on the box
        d = np.linalg.norm(p - q)
        on_x = np.isclose(abs(q[0] - cx), hx, atol=1e-6)
        on_y = np.isclose(abs(q[1] - cy), hy, atol=1e-6)
        kind = 4 + 2 * (q[1] > cy) + (q[0] > cx) if (on_x and on_y) else (
            0 if (on_y and q[1] < cy) else 1 if (on_x and q[0] > cx) else 2 if on_y else 3)
        if best is None or d < best[0] - 1e-9:
            best = (d, b, int(kind))
    return best[1], best[2]


def toy_smc(loglik, n=500, seed=0, ess_frac=0.5, moves=4):
    """Adaptive tempered SMC on [-PRIOR, PRIOR]^2: the particles (and beta) after every stage."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-PRIOR, PRIOR, (n, 2))
    ll = loglik(x)
    beta, stages = 0.0, [(0.0, x.copy())]

    def ess(lw):
        w = np.exp(lw - lw.max())
        return w.sum() ** 2 / (w ** 2).sum()

    while beta < 1.0:
        lo, hi = 0.0, 1.0 - beta
        if ess(hi * ll) < ess_frac * n:
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if ess(mid * ll) >= ess_frac * n else (lo, mid)
            d = max(lo, 1e-12)
        else:
            d = hi
        beta = min(1.0, beta + d)
        w = np.exp(d * ll - (d * ll).max())
        idx = rng.choice(n, n, p=w / w.sum())
        x, ll = x[idx], ll[idx]
        scale = 0.5 * x.std(0) + 1e-4
        for _ in range(moves):
            y = x + rng.normal(size=x.shape) * scale
            inside = np.all(np.abs(y) <= PRIOR, axis=1)
            ly = np.where(inside, loglik(y), -np.inf)
            acc = np.log(rng.random(n)) < beta * (ly - ll)
            x[acc], ll[acc] = y[acc], ly[acc]
        stages.append((beta, x.copy()))
    return stages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", type=Path, default=Path("/media/rp/Elements1/abhay_ws/contact-sampling/hook_rl/"
                                                     "run_20261106_collage"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    xs = ys = np.linspace(-2.2, 2.2, 700)
    P = np.stack(np.meshgrid(xs, ys), -1)

    # the rod beside the square: one C-obstacle slice per angle
    cx, cy, h = SQUARE
    t = np.linspace(-1, 1, 25)
    rod = {}
    for k, th in enumerate(np.linspace(0, np.pi, 33)[:-1]):
        u = np.array([np.cos(th), np.sin(th)])
        f = np.min([sdf_box(P + s * ROD_HALF * u, cx, cy, h, h) for s in t], axis=0) - ROD_RAD
        rod[f"slice_{k:02d}"] = max(contours(f, xs, ys), key=len)
        rod[f"theta_{k:02d}"] = np.array(th)
    np.savez(a.out / "toy_rod.npz", **rod)

    # the cup: its C-obstacle boundary, cut into contact modes
    f = sdf_cup(P) - R_DISK
    outline = max(contours(f, xs, ys), key=len)
    # one contact mode per physical feature touched (a face or a corner), numbered in order along the boundary
    feats = [physical_feature(p) for p in outline]
    contact_pts = np.array([cup_closest(p) for p in outline])
    normals = (outline - contact_pts) / np.linalg.norm(outline - contact_pts, axis=1, keepdims=True)
    run = np.r_[0, np.cumsum([feats[i] != feats[i - 1] for i in range(1, len(feats))])]  # connected runs
    if feats[0] == feats[-1]:
        run[run == run[-1]] = 0  # the run that wraps around the start
    keys, labels = [], np.zeros(len(feats), int)
    for r_ in dict.fromkeys(run.tolist()):
        labels[run == r_] = len(keys)
        keys.append(feats[int(np.flatnonzero(run == r_)[0])])

    names = []
    for ft in keys:
        nm = feature_name(ft)
        if nm is None:  # a face facing up above the floor: a wall's top
            xs_ = contact_pts[labels == len(names), 0]
            nm = f"{'left' if xs_.mean() < 0 else 'right'} wall, top"
        names.append(nm)
    # two-contact points: where two faces meet at a concave junction of the boundary (no corner piece between)
    cut = np.flatnonzero(np.diff(np.r_[labels, labels[0]]) != 0)
    two = []
    for i in cut:
        fa, fb = keys[labels[i]], keys[labels[(i + 1) % len(labels)]]
        if fa[0] == "face" and fb[0] == "face" and fa[1] != fb[1]:
            two.append(0.5 * (outline[i] + outline[(i + 1) % len(outline)]))
    # an assembly path: from above the right wall, onto its top, over its inner corner, down the inner wall, along
    # the bottom into the seated corner (touching the bottom and the left wall's inner face)
    inner_left = -0.85 + 0.15 + R_DISK
    bottom = -0.55 + 0.15 + R_DISK
    top = 0.15 + 0.85 + R_DISK
    path = np.vstack([np.c_[np.linspace(1.5, 0.95, 30), np.linspace(1.9, top + 0.12, 30)],
                      np.c_[np.linspace(0.95, 0.85, 8), np.linspace(top + 0.12, top, 8)],
                      np.c_[np.linspace(0.85, 0.70, 12), np.full(12, top)],
                      [[0.70 - R_DISK * np.sin(a_), 1.0 + R_DISK * np.cos(a_)] for a_ in np.linspace(0, np.pi / 2, 14)],
                      np.c_[np.full(30, 0.70 - R_DISK), np.linspace(1.0, bottom, 30)],
                      np.c_[np.linspace(0.70 - R_DISK, inner_left, 30), np.full(30, bottom)]])
    levels = {f"level_{k}": np.vstack([np.r_[c, [[np.nan, np.nan]]] for c in contours(f, xs, ys, lv)])
              for k, lv in enumerate((-0.12, 0.15, 0.32, 0.55))}  # s at -0.12, 0.15, 0.32, 0.55 (NaN-separated)
    np.savez(a.out / "toy_cup.npz", outline=outline, labels=labels, n_modes=len(keys), **levels,
             level_values=np.array([-0.12, 0.15, 0.32, 0.55]), names=np.array(names), contact_pts=contact_pts,
             normals=normals, kinds=np.array([f[0] for f in keys]), two_contact=np.array(two), path=path,
             seat=np.array([inner_left, bottom]), boxes=np.array(CUP), r=R_DISK)
    print("cup modes: " + "; ".join(f"{k}: {nm} ({np.sum(labels == k)})" for k, nm in enumerate(names))
          + f"; two-contact points {np.round(two, 2).tolist()}")

    # blind estimation: the disk explores the cup at G_TRUE; touches and free poses; score maps over g; SMC
    def s_true(p):
        return sdf_cup(np.atleast_2d(p) - G_TRUE) - R_DISK

    def project(p):  # out of the true cup along the separation's gradient: where a pressing disk ends up
        p = np.array(p, float)
        for _ in range(60):
            s0 = s_true(p)[0]
            if s0 >= 0:
                break
            gr = np.array([(s_true(p + e)[0] - s_true(p - e)[0]) / 2e-4 for e in (np.array([1e-4, 0]),
                                                                                  np.array([0, 1e-4]))])
            p = p - s0 * gr / max(np.linalg.norm(gr) ** 2, 1e-9)
        return p

    cmd = []
    for (x0, y0, _), (x1, y1, _) in zip(EXPLORE[:-1], EXPLORE[1:]):
        n = max(2, int(np.hypot(x1 - x0, y1 - y0) / STEP))
        cmd += [(x0 + t * (x1 - x0), y0 + t * (y1 - y0)) for t in np.linspace(0, 1, n, endpoint=False)]
    cmd = np.array(cmd)
    pos = np.array([project(c) for c in cmd])  # the disk's centre at every sample
    contact = s_true(cmd) < -1e-3  # pressing: the disk sits on the cup
    rng = np.random.default_rng(3)
    obs = pos.copy()
    obs[contact] += rng.normal(0, SIGMA / 2, (contact.sum(), 2))  # touches read with noise; free poses need none
    touches, free = obs[contact], obs[~contact]
    gs = np.linspace(-PRIOR, PRIOR, 300)
    G = np.stack(np.meshgrid(gs, gs), -1)
    st = np.stack([sdf_cup(tp[None, None] - G) - R_DISK for tp in touches])  # (k, n, n)
    ll_touch_cum = -np.cumsum(st ** 2, axis=0) / (2 * SIGMA ** 2)
    sf = np.stack([sdf_cup(fp[None, None] - G) - R_DISK for fp in free])
    ll_free = -(np.minimum(sf, 0) ** 2).sum(0) / (2 * SIGMA ** 2)  # one-sided: only placements that overlap the disk

    def loglik(x):
        s_t = np.stack([sdf_cup(tp[None] - x) - R_DISK for tp in touches])
        s_f = np.stack([sdf_cup(fp[None] - x) - R_DISK for fp in free])
        return -((s_t ** 2).sum(0) + (np.minimum(s_f, 0) ** 2).sum(0)) / (2 * SIGMA ** 2)

    stages = toy_smc(loglik)
    np.savez(a.out / "toy_estimation.npz", pos=pos, obs=obs, contact=contact, touches=touches, free=free,
             g_true=G_TRUE, g_alt=G_ALT, prior=PRIOR, sigma=SIGMA, grid=gs,
             ll_touch_cum=ll_touch_cum.astype(np.float32), ll_free=ll_free.astype(np.float32),
             betas=np.array([b for b, _ in stages]), particles=np.array([x for _, x in stages]).astype(np.float32))
    est = stages[-1][1].mean(0)
    lt = ll_touch_cum[-1]
    i_alt = np.unravel_index(np.argmin(np.linalg.norm(G - G_ALT, axis=-1)), lt.shape)
    i_tru = np.unravel_index(np.argmin(np.linalg.norm(G - G_TRUE, axis=-1)), lt.shape)
    print(f"toy estimation: {len(touches)} touches, {len(free)} free poses; touches only: score at the other "
          f"placement {lt[i_alt] - lt[i_tru]:+.1f} vs the truth, with the free poses "
          f"{(lt + ll_free)[i_alt] - (lt + ll_free)[i_tru]:+.1f}; {len(stages)} SMC stages, estimate {est.round(3)} vs "
          f"truth {G_TRUE} (error {np.linalg.norm(est - G_TRUE):.3f})")

    # the real hook numbers
    roll = {int(p.stem[2:]): np.load(p) for p in sorted((a.run / "video/rollouts").glob("it*.npz"))}
    log = [json.loads(l) for l in open(a.run / "log.jsonl")]
    lv = {r["iteration"] + 1: r["level"] for r in log}
    z = np.load(a.run / "video/estimation/estimation_case010.npz")
    ev = json.load(open(a.run / "eval_1000/summary.json"))
    real = {"iterations": sorted(roll), "success": [float(roll[i]["success"].mean()) for i in sorted(roll)],
            "levels": [[i, lv.get(i, 0)] for i in range(0, len(log) + 1, 5)],
            "steps_M": log[-1]["steps"] / 1e6, "minutes": log[-1]["hours"] * 60,
            "est_checks": z["checks"].tolist(), "est_errors": z["errors"].tolist(),
            "est_prior": [float(np.linalg.norm(z["err"][:3])), float(np.linalg.norm(z["err"][3:]))],
            "final_eval": [round(ev["success"] * ev["episodes"]), ev["episodes"]], "median_s": ev["time_to_success_s"][1],
            "n_contact_poses": 1348453, "n_modes": 85, "rlest_no_update": 64.0, "rlest_smc": 87.8}
    (a.out / "real.json").write_text(json.dumps(real, indent=1))
    print(f"wrote {a.out}: cup boundary {len(outline)} points in {len(keys)} modes")


if __name__ == "__main__":
    main()

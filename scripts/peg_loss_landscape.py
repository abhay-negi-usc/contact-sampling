#!/usr/bin/env python3
"""The residual loss landscape of a peg_probe_bench.py case around the true hole pose.

The loss is the SMC's: L(g) = sum_i (s_i(g) / sigma)^2, the -2 log likelihood of the recorded contacts, s_i the signed
separation (peg_warp_model) of recorded peg pose i from the hole at pose g (x, y, z mm and rotation vector deg about
the hole frame's origin, the plate's base centre, 75 mm below the bore entry: a tilt of 1 deg moves the entry 1.3 mm;
ry is close to the turn about the axis, which no contact sees). Plotted as dL = L - min L. Observation sets (--sets):
  strategy:k   a bench strategy's first k probes (random, fixed, robust, adaptive): the case's contacts replayed with
               the bench's seeds and checked against its SMC estimate
  kind:k       not in the bench: the k most informative contacts of one kind at the true pose (greedy D-optimal from
               the prior's precision, as the bench's fixed plan but at the truth: an oracle, showing what such contacts
               can determine), recorded with the bench's noise and estimated by its SMC. Kinds (peg_probe.MODES):
                 bore      the peg inserted: in the bore, its tip at least INSERTED below the entry, from probes
                           aimed within 1 mm of the true bore entry
                 outside   anywhere outside the hole: the rim, step and plate faces, their edges, the outer walls
                 walls     on the outer walls only (beside the tube, base or plate), the contact at least
                           WALL_MARGIN from the wall's ends (an edge contact also sees the height along the axis)
               outside and walls from the bench's candidate probes.
Per observation set:
  profile   per coordinate, L minimised over the other five (every pose of their 1 mm / 1 deg grid, then Gauss-Newton
            with the coordinate held, from the --starts best distinct, then from the neighbouring values' minimisers):
            a competing basin shows as a second dip, and the dip's width below 3.84 is the 95% profile interval
  slice     per coordinate, and for coupled pairs, the other coordinates held at the truth
1D over the whole prior box and within --zoom of the truth; 2D within --pair-zoom of the truth (both clipped to the
box). The landscapes are also written next to the figure (.npz).

The model's penetration depths are approximate: where the peg already overlaps the part by mm, a side-on-side term
can report the lateral overlap instead (isolated spikes, ~3e-4 of peg-hole pairs, never within 0.2 mm of contact).

    python scripts/peg_loss_landscape.py --case 117 --noise 0 --sets fixed:6 robust:6 --fig FIG.png
    python scripts/peg_loss_landscape.py --case 117 --noise 0 --sets bore:6 outside:6 walls:6 --fig FIG.png
"""

import argparse
import ast
import itertools
import math
import time
from collections import Counter

import matplotlib.colors
import numpy as np
import torch
from scipy.spatial.transform import Rotation

import peg_probe as P
import pose_filters as PF
from peg_probe_bench import PRIOR_PRECISION, evaluate, greedy, probe, rows_at
from peg_probe_report import COLORS, STRATEGIES
from peg_warp_model import PegWarpModel

BENCH = "/media/rp/Elements1/abhay_ws/contact-sampling/peg_probe/bench.npz"
AXES = ("x", "y", "z", "rx", "ry", "rz")
UNITS = ("mm", "mm", "mm", "deg", "deg", "deg")
PAIRS = [(0, 5), (2, 3), (0, 2), (1, 4)]  # entry x against rz and z against rx (coupled by the 75 mm lever), x-z, y-ry
CHI2_1, CHI2_2 = 3.84, 5.99  # 95%, one and two dof
LABELS = {"random": "random probes", "fixed": "plan at the believed pose", "robust": "robust plan (over the prior)",
          "adaptive": "re-planned at each SMC estimate"}
KIND_LABELS = {"bore": "peg inserted in the bore", "outside": "outside the hole", "walls": "outer walls only"}
KIND_COLORS = dict(zip(KIND_LABELS, COLORS))
BORE_PROBES = 20000
INSERTED = 1.0  # mm below the bore entry, the tip-face centre
WALL_MARGIN = 1.0  # mm from a wall's ends, its contacts


def replay(model, recs, bench_args, case, noise, strategy):
    """The case's truth, all the strategy's recorded peg poses (K, 7) and contacts (K,), and its records by probe
    count, the bench's noise draws repeated (peg_probe_bench.main)."""
    R = {r["k"]: r for r in recs if r["case"] == case and r["noise"] == noise and r["strategy"] == strategy}
    truth, actions = R[max(R)]["truth"], R[max(R)]["actions"]
    rng = np.random.default_rng(1000 * case + int(round(noise * 10)) + 17)
    if strategy == "adaptive":  # one probe at a time, as planned
        out = [probe(model, truth, actions[i:i + 1], noise, rng) for i in range(len(actions))]
        return truth, np.concatenate([o[0] for o in out]), np.concatenate([o[2] for o in out]), R
    if strategy == "random":
        acts = np.random.default_rng(bench_args["seed"]).uniform(-1, 1, (bench_args["candidates"], 4))
        acts = acts[probe(model, np.zeros(6), acts)[2]]
        assert np.allclose(acts[rng.choice(len(acts), bench_args["probes"], replace=False)], actions)
    rec, _, hit = probe(model, truth, actions, noise, rng)
    return truth, rec, hit, R


def bore_actions(truth, n, rng):
    """n actions (n, 4) aiming the tip within 1 mm of the true bore entry's centre, 35 mm below it to 15 above, from
    60-90 deg elevation."""
    E = Rotation.from_rotvec(np.deg2rad(truth[3:])).apply(P.ENTRY) + truth[:3]
    r, a = np.sqrt(rng.uniform(0, 1, n)), rng.uniform(-math.pi, math.pi, n)
    x, z = E[0] + r * np.cos(a), E[2] + r * np.sin(a)
    raw = np.stack([np.hypot(x, z), np.arctan2(z, x), E[1] + rng.uniform(-35, 15, n),
                    np.deg2rad(rng.uniform(60, 90, n))], 1)
    return (raw - P.ACTION_LO) / (P.ACTION_HI - P.ACTION_LO) * 2 - 1


def contact_kinds(clean, truth):
    """Contacts (k, 7) at the true pose -> (modes (k,), on a wall away from its ends (k,) bool, inserted (k,) bool)."""
    modes, _, yy = P.contact_modes(clean, truth, points=True)
    lo, hi = np.array([s[:2] for s in P.HOLE_SIDES]).T[:, np.clip(modes - 4, 0, 2)]
    wall = (modes >= 4) & (yy >= lo + WALL_MARGIN) & (yy <= hi - WALL_MARGIN)
    tip = Rotation.from_rotvec(np.deg2rad(truth[3:])).inv().apply(clean[:, :3] - truth[:3])
    return modes, wall, (modes == 0) & (tip[:, 1] <= P.Y_TOP - INSERTED)


def kind_set(model, bench_args, truth, case, noise, sigma, kind, k):
    """The k most informative contacts of a kind at the true pose (module docstring): (recorded poses (k, 7), clean
    (k, 7), contact (k,), contact_kinds() of them, the SMC's evaluate() record)."""
    if kind == "bore":
        acts = bore_actions(truth, BORE_PROBES, np.random.default_rng(case))
    else:
        acts = np.random.default_rng(bench_args["seed"]).uniform(-1, 1, (bench_args["candidates"], 4))
        acts = acts[probe(model, np.zeros(6), acts)[2]]
    _, clean, hit = probe(model, truth, acts)
    acts, clean = acts[hit], clean[hit]
    modes, wall, inserted = contact_kinds(clean, truth)
    ok = np.flatnonzero({"bore": inserted, "outside": modes >= 1, "walls": wall}[kind])
    F0 = torch.diag(torch.as_tensor(PRIOR_PRECISION, dtype=torch.float32, device=model.device))
    print(f"  {len(ok)} contacts of that kind to choose from", flush=True)
    pick = ok[greedy(F0, rows_at(model, truth, clean[ok], sigma), k)]
    seed = 1000 * case + int(round(noise * 10))
    rec, clean, hit = probe(model, truth, acts[pick], noise, np.random.default_rng(seed + 17))
    return (rec, clean, hit, (modes[pick], wall[pick], inserted[pick]),
            evaluate(model, truth, rec, clean, hit, sigma, seed, 0, 0))


def loss(prob, g):
    """L (N,) at hole poses g (N, 6)."""
    g = torch.as_tensor(g, dtype=torch.float32, device=prob.dev)
    return torch.cat([(prob.residuals(g[a:a + 2 ** 18]).double() ** 2).sum(-1) for a in range(0, len(g), 2 ** 18)])


def profile(prob, a, values, starts, iters, sweeps=3):
    """L minimised over the other five coordinates with coordinate a at each of values (sorted): (L (V,), minimisers
    (V, 6)). Then sweeps of continuation: each value again from its neighbours' minimisers, which mends the values
    whose starts all missed a narrow valley."""
    others = [np.arange(-b, b + 1e-9, 1.0) for i, b in enumerate(P.PRIOR_BOUND) if i != a]
    grid = torch.as_tensor(np.array(list(itertools.product(*others))), dtype=torch.float32, device=prob.dev)
    x0 = []
    for v in values:
        G = torch.cat([grid[:, :a], torch.full((len(grid), 1), float(v), device=prob.dev), grid[:, a:]], 1)
        x0.append(G[PF.distinct_best(G, -loss(prob, G), starts)])
    n = [len(x) for x in x0]
    x, cost, _ = PF.gauss_newton(prob, torch.cat(x0), iters=iters, held=(a,))
    best = [int(torch.argmin(c)) for c in torch.split(cost, n)]
    L = np.array([c[b].item() for c, b in zip(torch.split(cost, n), best)])
    X = np.array([xs[b].cpu().numpy() for xs, b in zip(torch.split(x, n), best)])
    V = len(values)
    for _ in range(sweeps):
        nb = np.stack([X[np.r_[0, :V - 1]], X[np.r_[1:V, V - 1]]], 1)  # (V, 2, 6): the left and right neighbours'
        nb[..., a] = np.asarray(values)[:, None]
        x, cost, _ = PF.gauss_newton(prob, torch.as_tensor(nb.reshape(-1, 6), dtype=torch.float32, device=prob.dev),
                                     iters=iters, held=(a,))
        cost, x = cost.view(V, 2).cpu().numpy(), x.view(V, 2, 6).cpu().numpy()
        j = cost.argmin(1)
        better = cost[np.arange(V), j] < L
        L[better], X[better] = cost[better, j[better]], x[better, j[better]]
    return L, X


def landscape(model, rec, hit, truth, est, sigma, args):
    """The landscapes of one observation set (module docstring)."""
    prob = PF.Problem(model, rec[hit], sigma, P.PRIOR_BOUND)
    _, c_est, _ = PF.gauss_newton(prob, torch.as_tensor(est[None], dtype=torch.float32, device=prob.dev), iters=30)
    L_est = loss(prob, est[None]).item()  # by cost, not position: along a flat valley Gauss-Newton may slide
    assert L_est - c_est.item() < 1.0, (f"the SMC estimate is no minimum of the loss (Gauss-Newton lowers it from "
                                        f"{L_est:.3g} to {c_est.item():.3g})")
    out = {"truth": truth, "est": est, "contacts": int(hit.sum()), "L_truth": loss(prob, truth[None]).item()}
    best = c_est.item()
    t0 = time.perf_counter()
    for a in range(6):
        b = P.PRIOR_BOUND[a]
        lo, hi = max(-b, truth[a] - args.zoom), min(b, truth[a] + args.zoom)
        vals = np.unique(np.r_[np.linspace(-b, b, args.profile_points), np.linspace(lo, hi, args.zoom_points),
                               truth[a], est[a]])
        out[f"profile_{a}"] = (vals, *profile(prob, a, vals, args.starts, args.iters))
        best = min(best, out[f"profile_{a}"][1].min())
        vals = np.unique(np.r_[np.linspace(-b, b, args.slice_points), np.linspace(lo, hi, args.zoom_points),
                               truth[a]])
        G = np.tile(truth, (len(vals), 1))
        G[:, a] = vals
        out[f"slice_{a}"] = (vals, loss(prob, G).cpu().numpy())
    for a, c in PAIRS:
        u, v = (np.linspace(max(-P.PRIOR_BOUND[i], truth[i] - args.pair_zoom),
                            min(P.PRIOR_BOUND[i], truth[i] + args.pair_zoom), args.pair_points) for i in (a, c))
        G = np.tile(truth, (len(u) * len(v), 1))
        G[:, a], G[:, c] = np.repeat(u, len(v)), np.tile(v, len(u))
        out[f"pair_{a}{c}"] = (u, v, loss(prob, G).cpu().numpy().reshape(len(u), len(v)))
    out["L_best"] = best
    print(f"  {out['contacts']} contacts: min L {best:.3g}, L at the truth {out['L_truth']:.3g} "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)
    return out


def figure(sets, case, noise, zoom, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from matplotlib.lines import Line2D
    import pose_filter_plots as PP
    PP.style()
    n = len(sets)
    head = 1.5 + 0.24 * max(n, 3)  # inches: the title, subtitle and legend rows
    height = head + 2 * 2.9 + 3.3 * n
    fig = plt.figure(figsize=(16, height))
    gs = fig.add_gridspec(2 + n, 13, height_ratios=[1, 1] + [1.12] * n, hspace=0.75, wspace=1.4,
                          left=0.045, right=0.985, top=1 - head / height, bottom=0.65 / height)
    truth = sets[0]["truth"]
    for row, title in enumerate(["Whole prior box", f"Within {zoom:g} mm / deg of the truth"]):
        for a in range(6):
            ax = fig.add_subplot(gs[row, 2 * a:2 * a + 2] if a < 5 else gs[row, 10:12])
            b = P.PRIOR_BOUND[a]
            lo, hi = (-b, b) if row == 0 else (max(-b, truth[a] - zoom), min(b, truth[a] + zoom))
            top = 10.0
            for s in sets:
                for (x, L), style in (((s["slice"][a][0], s["slice"][a][1]), dict(ls="--", lw=1.1, zorder=2)),
                                      (s["profile"][a][:2], dict(ls="-", lw=2, zorder=3))):
                    ax.plot(x, L - s["L_best"], color=s["color"], **style)
                    top = max(top, np.max((L - s["L_best"])[(x >= lo) & (x <= hi)]))
                if lo <= s["est"][a] <= hi:
                    ax.plot([s["est"][a]], [0], "^", color=s["color"], markersize=8, clip_on=False, zorder=4)
            ax.axvline(truth[a], color=PP.INK, lw=1, ls=":", zorder=1)
            ax.axhline(CHI2_1, color=PP.MUTED, lw=1, zorder=1)
            ax.set_yscale("symlog", linthresh=10, linscale=0.8)
            ax.set_ylim(0, top * 1.6)
            ax.set_xlim(lo, hi)
            ax.set_xlabel(f"{AXES[a]} ({UNITS[a]})")
            if a == 0:
                ax.set_ylabel("dL (symlog)")
                ax.set_title(title, fontsize=10)
    fig.legend(handles=[Line2D([], [], color=s["color"], lw=2, label=s["label"]) for s in sets], loc="upper left",
               bbox_to_anchor=(0.045, 1 - 1.1 / height), handlelength=2.2)
    fig.legend(handles=[Line2D([], [], color=PP.INK2, lw=2, label="profile: other five minimised"),
                        Line2D([], [], color=PP.INK2, lw=1.1, ls="--", label="slice: other five at the truth"),
                        Line2D([], [], color=PP.INK2, marker="^", ls="", markersize=8, label="SMC estimate"),
                        Line2D([], [], color=PP.INK, lw=1, ls=":", label="true value"),
                        Line2D([], [], color=PP.MUTED, lw=1, label="dL = 3.84 (95%, one coordinate)")],
               loc="upper right", bbox_to_anchor=(0.985, 1 - 1.1 / height), ncol=2, handlelength=2.2,
               columnspacing=1.6)
    for i, s in enumerate(sets):
        axes = [fig.add_subplot(gs[2 + i, 3 * j:3 * j + 3]) for j in range(4)]
        vmax = max(np.max(s["pair"][p][2] - s["L_best"]) for p in PAIRS)
        norm = SymLogNorm(linthresh=1, vmin=0, vmax=vmax)
        for ax, (a, c) in zip(axes, PAIRS):
            u, v, L = s["pair"][(a, c)]
            im = ax.pcolormesh(u, v, (L - s["L_best"]).T, norm=norm, cmap="Blues_r", shading="nearest",
                               rasterized=True)
            ax.contour(u, v, (L - s["L_best"]).T, levels=[CHI2_2], colors=[PP.INK], linewidths=0.8)
            ax.plot(*s["truth"][[a, c]], "X", color=PP.SURFACE, markeredgecolor=PP.INK, markersize=10, mew=1.2,
                    zorder=4)
            ax.plot(*s["est"][[a, c]], "^", color=s["color"], markersize=8, zorder=4)
            ax.set_xlim(u[0], u[-1])
            ax.set_ylim(v[0], v[-1])
            ax.set_xlabel(f"{AXES[a]} ({UNITS[a]})")
            ax.set_ylabel(f"{AXES[c]} ({UNITS[c]})")
            ax.grid(False)
        axes[0].set_title(f"{s['label']}: slices through the truth", loc="left", fontsize=10)
        cb = fig.colorbar(im, ax=axes, pad=0.012, fraction=0.02)
        cb.set_label("dL")
        cb.outline.set_visible(False)
    fig.text(0.01, 1 - 0.2 / height, f"Residual loss around the true hole pose: case {case}, {PP.NOISE_LABEL[noise]}",
             fontsize=13, fontweight="semibold", color=PP.INK, va="top")
    fig.text(0.01, 1 - 0.52 / height, "L(g) = sum (s_i(g) / sigma)^2 over the recorded contacts (the SMC's -2 log "
             "likelihood), dL = L - min L. Rotation vector about the plate's base, 75 mm below the bore entry; ry is "
             f"close to the turn about the axis.\n2D slices: X the true pose, triangle the estimate projected, contour "
             f"dL = {CHI2_2} (95%, two coordinates).", fontsize=9.5, color=PP.INK2, va="top")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", default=BENCH)
    p.add_argument("--case", type=int, required=True)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--sets", nargs="+", default=["fixed:6", "robust:6"], help="strategy:probes")
    p.add_argument("--profile-points", type=int, default=101, help="over the prior box, per coordinate")
    p.add_argument("--slice-points", type=int, default=801)
    p.add_argument("--zoom", type=float, default=1.0, help="mm / deg about the truth")
    p.add_argument("--zoom-points", type=int, default=81)
    p.add_argument("--pair-zoom", type=float, default=2.0, help="mm / deg about the truth")
    p.add_argument("--pair-points", type=int, default=241)
    p.add_argument("--starts", type=int, default=16)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--fig", required=True)
    args = p.parse_args()
    d = np.load(args.records, allow_pickle=True)
    recs, bench_args = d["records"], ast.literal_eval(str(d["args"]))
    sigma = dict(zip(bench_args["noise"], bench_args["sigma"]))[args.noise]
    model = PegWarpModel()
    strategies = [s.split(":")[0] for s in args.sets]
    colors = []  # the strategy's or kind's colour, darker for each later set of the same one
    for i, s in enumerate(strategies):
        base = np.array(matplotlib.colors.to_rgb(KIND_COLORS[s] if s in KIND_COLORS
                                                 else COLORS[[k for k, _ in STRATEGIES].index(s)]))
        t = 0.55 * strategies[:i].count(s) / max(1, strategies.count(s) - 1)
        colors.append(tuple((1 - t) * base + t * np.array(matplotlib.colors.to_rgb("#0b0b0b"))))
    sets, save = [], {}
    for spec, color in zip(args.sets, colors):
        strategy, k = spec.split(":")[0], int(spec.split(":")[1])
        if strategy in KIND_LABELS:
            truth = next(r["truth"] for r in recs if r["case"] == args.case)
            rec, _, hit, (modes, wall, _), r = kind_set(model, bench_args, truth, args.case, args.noise, sigma,
                                                        strategy, k)
            n = Counter(P.MODES[m] for m in modes)
            edges = int(np.sum((modes >= 4) & ~wall))
            what = {"bore": "",
                    "outside": f": {sum(n[m] for m in P.MODES[1:4])} on the rim, step or plate, {int(wall.sum())} "
                               f"on outer walls" + (f", {edges} on their edges" if edges else ""),
                    "walls": ": " + ", ".join(f"{n[m]} {m}" for m in P.SIDE_MODES if n[m])}[strategy]
            label = f"{KIND_LABELS[strategy]}, {k} contacts{what}"
        else:
            truth, rec, hit, R = replay(model, recs, bench_args, args.case, args.noise, strategy)
            rec, hit, r = rec[:k], hit[:k], R[k]
            label = f"{LABELS[strategy]}, {k} probes"
        verdict = "estimate correct" if r["correct"] else "estimate wrong"
        print(f"{spec}: {verdict}, P(correct) {r['p_correct']:.2f}", flush=True)
        out = landscape(model, rec, hit, truth, r["est"], sigma, args)
        out.update(color=color, label=f"{label} ({verdict})",
                   profile={a: out.pop(f"profile_{a}") for a in range(6)},
                   slice={a: out.pop(f"slice_{a}") for a in range(6)},
                   pair={(a, c): out.pop(f"pair_{a}{c}") for a, c in PAIRS})
        sets.append(out)
        save[spec] = out
    np.savez(args.fig.rsplit(".", 1)[0] + ".npz", sets=np.array(save, dtype=object), args=str(vars(args)))
    figure(sets, args.case, args.noise, args.zoom, args.fig)


if __name__ == "__main__":
    main()

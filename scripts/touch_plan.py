#!/usr/bin/env python3
"""Adaptive, minimally invasive contact sampling for the eyelet pose: which touch to make next, from the current
belief, to reach a good-enough estimate with the least motion, time and contact.

STAGES
  noise   the robot's measurement model, from recorded robot episodes (campaign_v7 runs): every 10 ms sample's
          exact hook-eyelet separation at the calibrated true eyelet (hook_warp_contact) against its force reading:
          false contacts (force over a threshold, the hook > 3 mm from the eyelet) by threshold, speed and trial;
          missed contacts; the travel between first touch and the force crossing a threshold (a guarded touch's
          reading); the free-space force while moving and at rest.

  bench   touch-selection strategies compared on the same cases and noise. The belief is translation only (the
          robot's estimator, --est-axes xyz; y15 / xyz20 errors are translation only), so it is EXACT on a grid of
          eyelet positions g (the true eyelet in the belief frame) at --grid-mm over the prior box: no sampler. A
          touch is a GUARDED MOVE of the hook at the case's start orientation: from its position p along a unit
          direction d until the force against the motion, tared at the move's start, passes ~5 N, then a 2 mm
          retract (or the full length L with no contact). Its outcome for every hypothesis is the first contact
          distance s*(g) along the ray: a separation field f(u) = separation(hook at u, start orientation) on a 3-D
          grid (hook_warp_contact, exact CAD) ray-marched on the GPU (u = p + s d - g). The reading is s* + mu +
          N(0, sigma), a false trigger with probability eps (uniform before the contact), or no contact; the TRUE
          readings come from a heavier-tailed model than the estimator assumes (a glancing delay U(0, 4 mm) 10% of
          the time; --truth-eps). The table is a hard constraint (the hook's lowest point >= --table-clear-mm).
          Strategies (each re-planned after every reading from the current posterior, except fixed / robust):
            toward   probe toward the believed eyelet (the posterior mean): goal-directed, not information-seeking
            random   a random direction
            fixed    the eig plan made once at the believed (nominal) eyelet, then run open loop
            robust   the plan made once over the PRIOR (greedy on P_tol averaged over sampled truths), open loop
            eig      max expected information gain (bits) per mm of motion (re-planned)
            task     max expected gain in P_tol (the posterior mass within the policy's tolerance of the estimate)
                     per mm of motion (re-planned): only the uncertainty that matters for the task
          All stop when P_tol >= --stop-p (or the touch / travel budget runs out); the estimate is the tolerance-
          mass one (the box of +-tol holding the most posterior mass).

Units: mm, deg; hook poses (x, y, z mm, rotation vector deg) in the eyelet frame, as hook_warp_contact.

    /home/rp/miniconda3/envs/mujoco_env/bin/python scripts/touch_plan.py noise [--runs RUN_DIR ...]
    /home/rp/miniconda3/envs/mujoco_env/bin/python scripts/touch_plan.py bench --cases 40 [--truths y15 uniform]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

BULK = Path("/media/rp/Elements1/abhay_ws/contact-sampling/touch_plan")
CAMPAIGNS = Path("/media/rp/Elements1/abhay_ws/contact-sampling/hook_rl/deploy/campaign_v7")
DEPLOY = Path("/media/rp/Elements1/abhay_ws/contact-sampling/hook_rl/deploy")
TABLE_Z_MM = 33.0  # the table's top in the robot base frame (hardware_v7.sh --table-mm)


def poses6(T):
    """(n, 4, 4) metres -> (n, 6) x, y, z mm, rotation vector deg."""
    return np.c_[T[:, :3, 3] * 1e3, Rotation.from_matrix(T[:, :3, :3]).as_rotvec(degrees=True)]


def episode_samples(path):
    """One robot episode's 10 ms samples: hook pose in the TRUE eyelet frame, hook-frame force |F|, hook speed
    (mm/s, base frame), settled flag (the chunk's last 0.1 s), step, phase, time."""
    e = np.load(path, allow_pickle=True)
    if "chunk_T" not in e.files or "T_true" not in e.files or not len(e["chunk_t"]):
        return None
    T, t, st = e["chunk_T"], e["chunk_t"], e["chunk_step"]
    H = np.einsum("ij,njk,kl->nil", np.linalg.inv(e["T_true"]), T, e["T_fh"])
    pb = (T @ e["T_fh"])[:, :3, 3] * 1e3
    v = np.zeros(len(t))
    dt = np.diff(t)
    ok = dt > 1e-4
    v[1:][ok] = np.linalg.norm(np.diff(pb, axis=0), axis=1)[ok] / dt[ok]
    v[1:][np.diff(st) != 0] = 0.0  # across chunks: not a speed
    settled = np.zeros(len(t), bool)
    for k in np.unique(st):
        m = st == k
        settled[m] = t[m] >= t[m].max() - 0.1
    phase = e["phase"][np.clip(st, 0, len(e["phase"]) - 1)] if "phase" in e.files else np.zeros(len(t), int)
    return dict(pose=poses6(H), F=np.linalg.norm(e["chunk_w_hook"][:, :3], axis=1), v=v, settled=settled,
                step=st, phase=phase, t=t, tare=float(np.linalg.norm(e["tare"][:3])) if "tare" in e.files else np.nan)


def cmd_noise(a):
    from hook_warp_contact import WarpContact
    runs = [Path(r) for r in a.runs] if a.runs else sorted(p for p in CAMPAIGNS.iterdir() if p.is_dir())
    eps = [(r.name, p) for r in runs for p in sorted(r.glob("episode_*.npz"))]
    print(f"{len(eps)} robot episodes in {len(runs)} runs", flush=True)
    geo = WarpContact(verbose=False)
    rows, per_trial = [], []
    t0 = time.perf_counter()
    for run, p in eps:
        s = episode_samples(p)
        if s is None:
            continue
        sep = geo.separation(s["pose"])
        s["sep"] = sep
        rows.append(s)
        free = sep > 5.0
        per_trial.append(dict(run=run, ep=p.stem, tare=s["tare"], n=len(sep),
                              free_rest_med=float(np.median(s["F"][free & s["settled"]])) if (free & s["settled"]).any() else np.nan,
                              free_move_med=float(np.median(s["F"][free & ~s["settled"]])) if (free & ~s["settled"]).any() else np.nan,
                              fp6_rest=float(np.mean(s["F"][free & s["settled"]] >= 6)) if (free & s["settled"]).any() else np.nan,
                              touch=float(np.mean(sep <= 0.5))))
    print(f"separations of {sum(len(r['sep']) for r in rows):,} samples in {time.perf_counter() - t0:.0f} s", flush=True)
    cat = {k: np.concatenate([r[k] for r in rows]) for k in ("sep", "F", "v", "settled", "phase")}
    sep, F, v, rest = cat["sep"], cat["F"], cat["v"], cat["settled"]
    out = {"episodes": len(rows), "samples": int(len(sep))}
    touch, free = sep <= 0.5, sep > 3.0

    # 1. false and missed contacts by threshold, at rest and moving
    lab = {}
    for th in (3, 4, 6, 8, 10, 12):
        for name, m in (("rest", rest), ("moving", ~rest)):
            pos = (F >= th) & m
            lab[f"{name}_{th}N"] = dict(labelled=int(pos.sum()),
                                       false_frac=float(np.mean(free[pos])) if pos.any() else np.nan,
                                       recall=float(np.mean(F[touch & m] >= th)) if (touch & m).any() else np.nan)
    out["labels"] = lab
    # 2. free-space force vs hook speed
    bins = [0, 2, 10, 20, 40, 80, 1e9]
    out["free_force_by_speed"] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = free & (v >= lo) & (v < hi)
        if m.sum() > 50:
            out["free_force_by_speed"].append(dict(speed=f"{lo}-{hi if hi < 1e8 else 'inf'}", n=int(m.sum()),
                                                   median=float(np.median(F[m])), p90=float(np.percentile(F[m], 90)),
                                                   over6=float(np.mean(F[m] >= 6)), over8=float(np.mean(F[m] >= 8)),
                                                   over10=float(np.mean(F[m] >= 10))))
    # 3. a guarded touch: within each chunk, the first sample touching (sep <= 0.3) vs the first with F >= th:
    #    travel between them (detection delay, mm of hook travel) and the separation where it fires
    delays = {th: [] for th in (6, 8, 10)}
    early = {th: 0 for th in (6, 8, 10)}
    chunks_touch = 0
    for r in rows:
        for k in np.unique(r["step"]):
            m = np.flatnonzero(r["step"] == k)
            it = m[r["sep"][m] <= 0.3]
            if not len(it):
                continue
            chunks_touch += 1
            i0 = it[0]
            P = r["pose"][m, :3]
            for th in delays:
                ifire = m[r["F"][m] >= th]
                if not len(ifire):
                    continue
                j = ifire[0]
                if j < i0 and r["sep"][j] > 3.0:
                    early[th] += 1
                    continue
                seg = np.linalg.norm(np.diff(r["pose"][min(i0, j):max(i0, j) + 1, :3], axis=0), axis=1).sum()
                delays[th].append((seg * (1 if j >= i0 else -1), float(r["sep"][j])))
    out["guarded"] = {"chunks_touching": chunks_touch}
    for th, d in delays.items():
        d = np.array(d) if d else np.zeros((0, 2))
        out["guarded"][f"{th}N"] = dict(n=len(d), early_false=early[th],
                                        travel_median=float(np.median(d[:, 0])) if len(d) else np.nan,
                                        travel_p90=float(np.percentile(d[:, 0], 90)) if len(d) else np.nan,
                                        sep_at_fire_median=float(np.median(d[:, 1])) if len(d) else np.nan,
                                        sep_at_fire_p10_p90=[float(np.percentile(d[:, 1], 10)), float(np.percentile(d[:, 1], 90))] if len(d) else [])
    # 4. contact-pose residual: settled samples at >= 6 N that are near the eyelet (true contacts): their separation
    m = rest & (F >= 6) & (sep < 3.0)
    out["contact_sep_rest6"] = dict(n=int(m.sum()), median=float(np.median(sep[m])), mad=float(np.median(np.abs(sep[m] - np.median(sep[m])))),
                                    p10=float(np.percentile(sep[m], 10)), p90=float(np.percentile(sep[m], 90)))
    pt = np.array([[r["tare"], r["free_rest_med"], r["free_move_med"], r["fp6_rest"]] for r in per_trial], float)
    ok = np.isfinite(pt).all(1)
    out["trial_tare_vs_free_force_corr"] = float(np.corrcoef(pt[ok, 0], pt[ok, 1])[0, 1]) if ok.sum() > 3 else np.nan
    BULK.mkdir(parents=True, exist_ok=True)
    (BULK / "noise.json").write_text(json.dumps(dict(out, per_trial=per_trial), indent=1))
    print(json.dumps(out, indent=1))
    hi = sorted(per_trial, key=lambda r: -np.nan_to_num(r["free_rest_med"]))[:10]
    print("trials with the highest free-space force at rest:")
    for r in hi:
        print(f"  {r['run']} {r['ep']}: tare {r['tare']:.1f} N, free at rest {r['free_rest_med']:.1f} N (>= 6 N {r['fp6_rest']:.2f}), moving {r['free_move_med']:.1f} N")


# ----------------------------------------------------------------------------------------------------------- bench

def icosphere(n_sub=1):
    """Unit directions: an icosahedron's 12 vertices, each subdivision adding the edge midpoints (42 at 1)."""
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(n_sub):
        mid, F2 = {}, []
        def m(i, j):
            k = (min(i, j), max(i, j))
            if k not in mid:
                v = V[i] + V[j]
                V.append(v / np.linalg.norm(v))
                mid[k] = len(V) - 1
            return mid[k]
        for a, b, c in F:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    return np.array(V)


class Noise:
    """A guarded touch's reading model: overshoot mu and SD sigma of the contact distance, a false trigger with
    probability eps per touch (uniform before the contact), a missed contact eta; the truth may add a glancing delay
    U(0, glance_mm) with probability glance_p, which the estimator does not model."""

    def __init__(self, mu=0.7, sigma=1.0, eps=0.02, eta=0.01, glance_p=0.0, glance_mm=4.0):
        self.mu, self.sigma, self.eps, self.eta, self.glance_p, self.glance_mm = mu, sigma, eps, eta, glance_p, glance_mm


TRUTH_NOISE = {"robot": Noise(0.7, 1.0, 0.02, 0.01, 0.10, 4.0),   # the noise stage's numbers (2026-11-10)
               "clean": Noise(0.7, 0.3, 0.0, 0.0, 0.0),
               "stress": Noise(0.7, 1.5, 0.10, 0.02, 0.25, 6.0)}
EST_NOISE = Noise(0.7, 1.2, 0.05, 0.02)


class Bench:
    """One case: the separation field at its start orientation, the hypothesis grid and the touch model."""

    def __init__(self, geo, torch, p0, rotvec0, box_lo, box_hi, grid_mm=0.5, field_mm=0.5, pad=15.0, T_true=None,
                 table_clear=15.0, dev="cuda"):
        self.torch, self.dev = torch, dev
        self.p0, self.R0 = np.asarray(p0, float), np.asarray(rotvec0, float)
        self.box_lo, self.box_hi = np.asarray(box_lo, float), np.asarray(box_hi, float)
        # hook positions p (belief frame) allowed: the box spanned by the start and the believed eyelet, padded
        self.p_lo, self.p_hi = np.minimum(self.p0, 0) - pad, np.maximum(self.p0, 0) + pad
        lo, hi = self.p_lo - self.box_hi - 1, self.p_hi - self.box_lo + 1
        axes = [np.arange(l, h + field_mm / 2, field_mm) for l, h in zip(lo, hi)]
        U = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        sep = geo.separation(np.c_[U, np.tile(self.R0, (len(U), 1))]).reshape(len(axes[0]), len(axes[1]), len(axes[2]))
        self.f_lo, self.f_n, self.f_h = lo, np.array([len(a) for a in axes]), field_mm
        self.vol = torch.tensor(np.ascontiguousarray(sep.transpose(2, 1, 0)), dtype=torch.float32, device=dev)[None, None]
        g_axes = [np.arange(l, h + grid_mm / 2, grid_mm) for l, h in zip(self.box_lo, self.box_hi)]
        self.g_shape = tuple(len(a) for a in g_axes)
        self.G = torch.tensor(np.stack(np.meshgrid(*g_axes, indexing="ij"), -1).reshape(-1, 3), dtype=torch.float32, device=dev)
        self.grid_mm = grid_mm
        # the start is free for the real eyelet: a hypothesis putting the hook inside the eyelet there is impossible
        f0 = self.field(torch.tensor(self.p0, dtype=torch.float32, device=dev)[None] - self.G)
        self.log_prior = torch.where(f0 > 0.0, 0.0, -float("inf"))
        # the table: the hook's lowest point in the base frame for a hook position p in the belief frame (affine)
        self.table_clear, self.T_true = table_clear, T_true

    def field(self, u):
        """f at positions u (..., 3) mm: trilinear in the field grid."""
        t = self.torch
        span = (self.f_n - 1) * self.f_h
        lo = t.tensor(self.f_lo, dtype=t.float32, device=self.dev)
        sp = t.tensor(span, dtype=t.float32, device=self.dev)
        g = 2 * (u - lo) / sp - 1
        shp = g.shape[:-1]
        out = t.nn.functional.grid_sample(self.vol, g.reshape(1, -1, 1, 1, 3), mode="bilinear", padding_mode="border",
                                          align_corners=True)
        return out.reshape(shp)

    def first_contact(self, P, D, L, G, step=0.4, chunk=6):
        """First-contact distance s* (C, N) of rays from P (C, 3) along D (C, 3) up to L (C,) for eyelet positions G
        (N, 3); inf where none. Linear between march steps."""
        t = self.torch
        P, D, L = (t.as_tensor(np.asarray(x, np.float32), device=self.dev) for x in (P, D, L))
        Lmax = float(L.max())
        s = t.arange(0.0, Lmax + step, step, device=self.dev)
        out = t.full((len(P), len(G)), float("inf"), device=self.dev)
        for a in range(0, len(P), chunk):
            b = min(a + chunk, len(P))
            u = P[a:b, None, None, :] + s[None, None, :, None] * D[a:b, None, None, :] - G[None, :, None, :]
            f = self.field(u)  # (c, N, K)
            f = t.where(s[None, None, :] <= L[a:b, None, None], f, t.full_like(f, 1e3))
            hit = f <= 0.0
            anyhit = hit.any(-1)
            k = hit.float().argmax(-1)
            km1 = (k - 1).clamp(min=0)
            f1 = f.gather(-1, km1[..., None])[..., 0]
            f2 = f.gather(-1, k[..., None])[..., 0]
            frac = t.where(k > 0, f1 / (f1 - f2).clamp(min=1e-6), t.zeros_like(f1)).clamp(0, 1)
            sk = t.where(k > 0, s[km1] + frac * step, t.zeros_like(f1))
            out[a:b] = t.where(anyhit, sk, out[a:b])
        return out

    # ---- the reading model
    def lik(self, sstar, L, obs, nz):
        """p(reading | s*) per hypothesis: obs a contact distance, or None (no contact within L)."""
        t = self.torch
        con = t.isfinite(sstar)
        sc = t.where(con, sstar, t.zeros_like(sstar))
        if obs is None:
            # no detection before L: the contact (if any) read beyond L, or missed; or never there
            beyond = 0.5 * t.erfc(((L - (sc + nz.mu)) / nz.sigma) / 2 ** 0.5)
            p = t.where(con, nz.eta + (1 - nz.eta) * beyond, t.ones_like(sc))
            return (1 - nz.eps) * p
        g = t.exp(-0.5 * ((obs - sc - nz.mu) / nz.sigma) ** 2) / (nz.sigma * (2 * np.pi) ** 0.5)
        late = ((obs >= sc) & (obs <= sc + nz.glance_mm)).float() / nz.glance_mm  # a delayed detection (one-sided)
        reach = t.where(con, sc.clamp(min=1.0), t.full_like(sc, float(L)))  # a false trigger: uniform before it
        early = t.where(obs <= reach, nz.eps / reach, t.zeros_like(reach))
        p = t.where(con, (1 - nz.eps) * (1 - nz.eta) * ((1 - nz.glance_p) * g + nz.glance_p * late), t.zeros_like(g)) + early
        return p + 1e-12

    def outcome_table(self, sstar, L, nz, bin_mm=1.0):
        """P(bin | hypothesis) (C, N, B+1): readings in bins of bin_mm over [0, L], the last bin 'no contact'."""
        t = self.torch
        C, N = sstar.shape
        Lt = t.as_tensor(np.asarray(L, np.float32), device=self.dev)
        nb = int(np.ceil(float(Lt.max()) / bin_mm))
        edges = t.arange(0, nb + 1, device=self.dev, dtype=t.float32) * bin_mm  # (nb+1,)
        con = t.isfinite(sstar)
        sc = t.where(con, sstar, t.zeros_like(sstar))
        cdf = 0.5 * t.erfc(-((edges[None, None, :] - (sc[..., None] + nz.mu)) / nz.sigma) / 2 ** 0.5)
        inL = (edges[None, None, 1:] <= Lt[:, None, None] + 1e-6)
        pc = (cdf[..., 1:] - cdf[..., :-1]) * inL
        if nz.glance_p > 0:  # a delayed detection, uniform over [s*, s* + glance_mm]
            ovg = (t.minimum(edges[None, None, 1:], sc[..., None] + nz.glance_mm)
                   - t.maximum(edges[None, None, :-1], sc[..., None])).clamp(min=0) / nz.glance_mm
            pc = (1 - nz.glance_p) * pc + nz.glance_p * ovg * inL
        pc = t.where(con[..., None], pc * (1 - nz.eps) * (1 - nz.eta), t.zeros_like(pc))
        reach = t.where(con, sc, Lt[:, None].expand_as(sc)).clamp(min=bin_mm)  # early triggers over [0, reach]
        ov = (t.minimum(edges[None, None, 1:], reach[..., None]) - edges[None, None, :-1]).clamp(min=0) / reach[..., None]
        pe = nz.eps * ov * inL
        pin = pc + pe
        none = (1 - pin.sum(-1)).clamp(min=0)
        return t.cat([pin, none[..., None]], -1)

    # ---- the belief
    def p_tol(self, logw, tol_mm):
        """(P_tol, estimate g, normalised w): the most posterior mass in a +-tol box, and the box's centre."""
        t = self.torch
        w = t.exp(logw - logw.max())
        w = w / w.sum()
        box = self.box_sums(w[None], tol_mm)[0]
        i = int(box.argmax())
        return float(box.reshape(-1)[i]), self.G[i].cpu().numpy(), w

    def box_sums(self, W, tol_mm):
        """Sums of W (M, N) over the +-tol box about each hypothesis (separable, by cumulative sums)."""
        t = self.torch
        V = W.reshape(W.shape[0], *self.g_shape)
        for ax, tol in zip((1, 2, 3), np.broadcast_to(tol_mm, 3)):
            k = int(round(tol / self.grid_mm))
            c = t.cumsum(V, ax)
            c = t.cat([t.zeros_like(c.narrow(ax, 0, 1)), c], ax)
            n = V.shape[ax]
            idx = t.arange(n, device=self.dev)
            hi = (idx + k + 1).clamp(max=n)
            lo = (idx - k).clamp(min=0)
            V = c.index_select(ax, hi) - c.index_select(ax, lo)
        return V.reshape(W.shape[0], -1)

    def table_ok(self, P, g_true):
        """Hook positions P (n, 3) in the belief frame that keep its lowest point table_clear above the table."""
        if self.T_true is None:
            return np.ones(len(P), bool)
        R = self.T_true[:3, :3]
        Rh = Rotation.from_rotvec(self.R0, degrees=True).as_matrix()
        if not hasattr(self, "_low"):
            import numpy as _np
            pts = _np.load("/media/rp/Elements1/abhay_ws/contact-sampling/warp_cache/hook_points200000.npz")["pts"]
            self._low = float((pts @ (R @ Rh).T)[:, 2].min())
        z = (P - g_true) @ R.T[:, 2] + self.T_true[2, 3] * 1e3 + self._low
        return z >= TABLE_Z_MM + self.table_clear


class Strategy:
    """Picks the next touch (start p, direction d, length L) for a case from the current posterior."""

    def __init__(self, name, bench, dirs, rng, est_noise, tol, L_max=40.0, v_mm_s=15.0, overhead_s=0.6,
                 retract=2.0, plan=None):
        self.name, self.b, self.dirs, self.rng, self.nz, self.tol = name, bench, dirs, rng, est_noise, tol
        self.L_max, self.cost0, self.retract, self.plan = L_max, overhead_s * v_mm_s, retract, plan
        self.k = 0

    def candidates(self, p, g_true):
        b = self.b
        L = np.full(len(self.dirs), self.L_max)
        for i, d in enumerate(self.dirs):  # stay in the field's domain
            with np.errstate(divide="ignore", invalid="ignore"):
                tl = np.where(d > 1e-9, (b.p_hi - p) / d, np.where(d < -1e-9, (b.p_lo - p) / d, np.inf))
            L[i] = min(L[i], tl.min())
        ok = (L > 2.0) & b.table_ok(p + self.dirs * L[:, None], g_true)
        return self.dirs[ok], L[ok]

    def choose(self, p, logw, g_true):
        t = self.b.torch
        D, L = self.candidates(p, g_true)
        if self.name in ("fixed", "robust"):
            if not len(self.plan):
                return None
            d = self.plan[self.k % len(self.plan)]  # open loop: the plan, repeated until the stop rule
            self.k += 1
            i = int(np.argmax(D @ d)) if len(D) else None
            return None if i is None else (D[i], L[i])
        if self.name == "random":
            i = int(self.rng.integers(len(D)))
            return D[i], L[i]
        P_tol, est, w = self.b.p_tol(logw, self.tol)
        if self.name == "toward":
            mean = (w[:, None] * self.b.G).sum(0).cpu().numpy()
            d = mean - p
            d /= np.linalg.norm(d)
            i = int(np.argmax(D @ d))
            return D[i], L[i]
        keep = w > w.max() * 1e-5  # the hypotheses that still matter
        Gk, wk = self.b.G[keep], w[keep] / w[keep].sum()
        S = self.b.first_contact(np.tile(p, (len(D), 1)), D, L, Gk)
        Pt = self.b.outcome_table(S, L, self.nz)  # (C, N, B+1)
        con = t.isfinite(S)
        Lt = t.as_tensor(np.asarray(L, np.float32), device=self.b.dev)[:, None].expand_as(S)
        go = t.where(con, t.minimum(S + self.nz.mu, Lt), Lt)  # the expected travel, out and back
        travel = (go + self.retract * con.float()) @ wk
        cost = travel + self.cost0
        m = t.einsum("cnb,n->cb", Pt, wk)
        if self.name == "eig":
            Hm = -(m * t.log(m.clamp(min=1e-12))).sum(-1)
            Hc = -(Pt * t.log(Pt.clamp(min=1e-12))).sum(-1) @ wk
            score = (Hm - Hc) / np.log(2) / cost
        else:  # task: expected P_tol after the touch, per mm
            gain = t.zeros(len(D), device=self.b.dev)
            full = t.zeros(len(self.b.G), device=self.b.dev)
            for c in range(len(D)):
                Wb = t.zeros((Pt.shape[-1], len(self.b.G)), device=self.b.dev)
                Wb[:, keep] = (Pt[c] * wk[:, None]).T
                gain[c] = self.b.box_sums(Wb, self.tol).max(-1).values.sum()
            score = (gain - P_tol) / cost
        i = int(score.argmax())
        return D[i], L[i]


def simulate_reading(bench, p, d, L, g_true, nz, rng):
    """The true reading of a touch, (the contact distance or None: no contact within L, the true contact
    distance s*): the hook is known to the robot (kinematics); the reading's error is the contact's, against the
    model (detection delay, the fixture's give, glancing, calibration)."""
    s = float(bench.first_contact(p[None], d[None], [L], bench.torch.tensor(g_true[None], dtype=bench.torch.float32,
                                                                            device=bench.dev))[0, 0])
    reach = s if np.isfinite(s) else L
    if rng.random() < nz.eps * (reach / L if not np.isfinite(s) else 1.0):
        return float(rng.uniform(0, reach)), s
    if not np.isfinite(s) or rng.random() < nz.eta:
        return None, s
    r = s + nz.mu + nz.sigma * rng.standard_normal() + (rng.uniform(0, nz.glance_mm) if rng.random() < nz.glance_p else 0)
    r = max(r, 0.0)
    return (None if r > L else r), s


def run_case(bench, strat, g_true, truth_nz, rng, stop_p, tol, max_touch=15, max_travel=400.0, v=15.0, v_free=50.0,
             overhead_s=0.6, confirm=1):
    """One case: touches until P_tol >= stop_p after `confirm` touches in a row (1: at once; 2: one confirming touch
    that keeps it there), or a budget runs out."""
    t = bench.torch
    logw, p = bench.log_prior.clone(), bench.p0.copy()
    travel, touches, contacts, steps, t_s, run = 0.0, 0, 0, [], 0.0, 0
    while True:
        P_tol, est, _ = bench.p_tol(logw, tol)
        run = run + 1 if P_tol >= stop_p else 0
        if run >= confirm or touches >= max_touch or travel >= max_travel:
            break
        ch = strat.choose(p, logw, g_true)
        if ch is None:
            break
        d, L = ch
        obs, s_true = simulate_reading(bench, p, d, L, g_true, truth_nz, rng)
        S = bench.first_contact(p[None], d[None], [L], bench.G)[0]
        logw = logw + t.log(bench.lik(S, float(L), obs, strat.nz))
        if obs is None:
            go, end = float(L), float(L)
        else:  # back off until the force drops (the real surface, or at once after a false trigger), then retract
            go = obs
            release = s_true if np.isfinite(s_true) and obs >= s_true else obs
            end = release - strat.retract
        travel += go + (go - end)
        t_s += (go + (go - end)) / v + overhead_s
        touches += 1
        contacts += obs is not None
        p = p + d * end
        steps.append(dict(d=np.round(d, 3).tolist(), L=round(float(L), 1), obs=None if obs is None else round(obs, 2),
                          P_tol=round(P_tol, 3)))
    P_tol, est, w = bench.p_tol(logw, tol)
    err = est - g_true
    ret = float(np.linalg.norm(p - bench.p0))
    return dict(touches=touches, contacts=contacts, travel=round(travel, 1), time_s=round(t_s, 1),
                return_mm=round(ret, 1), time_with_return_s=round(t_s + ret / v_free, 1), P_tol=round(P_tol, 3),
                err=np.round(err, 2).tolist(), err_max=round(float(np.abs(err).max()), 2),
                ok=bool((np.abs(err) <= tol).all()), steps=steps)


def plan_open_loop(bench, dirs, est_nz, tol, truths, n_max, rng, cost0=9.0, L_max=40.0, retract=2.0):
    """A fixed sequence of directions chosen once: greedy, per mm, on the mean P_tol after the sequence over the
    given truths (their readings simulated without noise); the touches then run open loop."""
    t = bench.torch
    M = len(truths)
    P = np.tile(bench.p0, (M, 1))
    logw = bench.log_prior[None].repeat(M, 1)
    seq = []
    Gt = t.tensor(np.asarray(truths, np.float32), device=bench.dev)
    # each truth's index in the hypothesis grid (the truths are grid points or snapped to the nearest)
    ti = t.cdist(Gt, bench.G).argmin(1)

    def step(d, lw):
        """Every truth's noise-free reading of touch d from its own position, and the posteriors after it."""
        S = bench.first_contact(P, np.tile(d, (M, 1)), np.full(M, L_max), bench.G)  # (M, N)
        s_true = S[t.arange(M), ti].cpu().numpy()
        new = lw.clone()
        obs = []
        for m in range(M):
            o = None if not np.isfinite(s_true[m]) or s_true[m] + est_nz.mu > L_max else float(s_true[m] + est_nz.mu)
            obs.append(o)
            new[m] = lw[m] + t.log(bench.lik(S[m], L_max, o, est_nz))
        return new, obs

    for k in range(n_max):
        cur = np.mean([bench.p_tol(logw[m], tol)[0] for m in range(M)])
        if cur >= 0.95:
            break
        best, best_s = None, -np.inf
        for d in dirs:
            new, obs = step(d, logw)
            trav = np.mean([L_max if o is None else o + retract for o in obs])
            score = (np.mean([bench.p_tol(new[m], tol)[0] for m in range(M)]) - cur) / (trav + cost0)
            if score > best_s:
                best, best_s = d, score
        seq.append(best)
        logw, obs = step(best, logw)  # advance every truth along the chosen touch (released 2 mm off the surface)
        for m in range(M):
            P[m] = P[m] + best * (L_max if obs[m] is None else obs[m] - est_nz.mu - retract)
    return seq


def cmd_bench(a):
    import torch
    from hook_warp_contact import WarpContact
    geo = WarpContact(verbose=False)
    es = np.load(DEPLOY / a.eval_set, allow_pickle=True)
    T_true = np.load(sorted(CAMPAIGNS.glob("*/episode_000.npz"))[-1], allow_pickle=True)["T_true"]
    dirs = icosphere(1)
    lo, hi = np.array(a.box_lo), np.array(a.box_hi)
    est_nz = Noise(EST_NOISE.mu, EST_NOISE.sigma, EST_NOISE.eps, EST_NOISE.eta, a.est_glance_p, a.est_glance_mm)
    out = BULK / a.out
    out.mkdir(parents=True, exist_ok=True)
    fout = open(out / "cases.jsonl", "a")
    rng0 = np.random.default_rng(a.seed)
    for ci in range(a.first, a.first + a.cases):
        rot0 = Rotation.from_quat(es["quat"][ci], scalar_first=True).as_rotvec(degrees=True)
        t0 = time.perf_counter()
        bench = Bench(geo, torch, es["pos"][ci], rot0, lo, hi, grid_mm=a.grid_mm, field_mm=a.field_mm, T_true=T_true)
        t_field = time.perf_counter() - t0
        for ti_, truth_kind in enumerate(a.truths):
            r = np.random.default_rng([a.seed, ci, ti_])
            if truth_kind == "y15":
                g = np.array([-1.0 + 0.5 * r.standard_normal(), 15.0 if ci % 2 == 0 else -15.0, 0.5 * r.standard_normal()])
            elif truth_kind == "evalset":  # the eval set's own error, plus the robot's ~-1 mm x calibration offset
                g = es["err"][ci][:3] + np.array([-1.0 + 0.5 * r.standard_normal(), 0.5 * r.standard_normal(), 0.5 * r.standard_normal()])
            else:
                g = r.uniform(lo + 1, hi - 1)
            if not np.isfinite(float(bench.log_prior[int(torch.argmin(((bench.G - torch.tensor(g, dtype=torch.float32, device=bench.dev)) ** 2).sum(1)))])):
                continue  # the start would be inside the eyelet for this truth
            plans = {}
            if "fixed" in a.strategies:
                plans["fixed"] = plan_open_loop(bench, dirs, est_nz, a.tol, [0.5 * (lo + hi)], a.max_touch, r)
            if "robust" in a.strategies:
                pri = bench.G[torch.isfinite(bench.log_prior)].cpu().numpy()
                plans["robust"] = plan_open_loop(bench, dirs, est_nz, a.tol, pri[r.choice(len(pri), a.robust_m, replace=False)], a.max_touch, r)
            for ni, nz_name in enumerate(a.noise):
                for s in a.strategies:
                    rr = np.random.default_rng([a.seed, ci, ti_, ni, 7])  # the same readings' noise per strategy
                    st = Strategy(s, bench, dirs, rr, est_nz, a.tol, plan=plans.get(s))
                    t1 = time.perf_counter()
                    res = run_case(bench, st, g, TRUTH_NOISE[nz_name], rr, a.stop_p, a.tol, max_touch=a.max_touch,
                                   confirm=a.confirm)
                    res.update(case=ci, truth=truth_kind, noise=nz_name, strategy=s + a.tag, g_true=np.round(g, 2).tolist(),
                               plan_s=round(time.perf_counter() - t1, 2), field_s=round(t_field, 1))
                    fout.write(json.dumps(res) + "\n")
                    fout.flush()
                    print(f"case {ci:3d} {truth_kind:7s} {nz_name:6s} {s:7s}: {res['touches']:2d} touches ({res['contacts']} contacts), "
                          f"{res['travel']:6.1f} mm, {res['time_s']:5.1f} s (+return {res['time_with_return_s']:5.1f}), "
                          f"P_tol {res['P_tol']:.2f}, err {res['err_max']:5.2f} {'ok' if res['ok'] else 'MISS'}  [{res['plan_s']:.1f} s]",
                          flush=True)


def cmd_report(a):
    rows = [json.loads(l) for o in a.out for l in open(BULK / o / "cases.jsonl")]
    if a.strategies:
        rows = [r for r in rows if r["strategy"] in a.strategies]
    keys = sorted({(r["truth"], r["noise"]) for r in rows})
    strategies = list(dict.fromkeys(r["strategy"] for r in rows))
    print("conf: stopped confident (P_tol >= stop); prec: within tolerance when confident; ok: within tolerance at the end;"
          " touch / contact / mm / s: medians (s+ret with the move back to the start; p90 of s+ret)")
    for tk, nz in keys:
        cases = {r["case"] for r in rows if r["truth"] == tk and r["noise"] == nz}
        print(f"\n== truth {tk}, noise {nz} ({len(cases)} cases)")
        print(f"{'strategy':8s} {'conf':>5s} {'prec':>5s} {'ok':>5s} {'touch':>6s} {'contact':>7s} {'mm':>6s} {'s':>6s} {'s+ret':>6s} {'p90':>6s} {'err50':>6s} {'err90':>6s}")
        for s in strategies:
            R = [r for r in rows if r["truth"] == tk and r["noise"] == nz and r["strategy"] == s]
            if not R:
                continue
            f = lambda k: np.array([r[k] for r in R], float)
            conf = f("P_tol") >= a.stop_p
            prec = np.mean(f("ok")[conf]) if conf.any() else np.nan
            print(f"{s:8s} {np.mean(conf):5.2f} {prec:5.2f} {np.mean(f('ok')):5.2f} {np.median(f('touches')):6.1f} "
                  f"{np.median(f('contacts')):7.1f} {np.median(f('travel')):6.0f} {np.median(f('time_s')):6.1f} "
                  f"{np.median(f('time_with_return_s')):6.1f} {np.percentile(f('time_with_return_s'), 90):6.1f} "
                  f"{np.median(f('err_max')):6.2f} {np.percentile(f('err_max'), 90):6.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("noise")
    n.add_argument("--runs", nargs="*")
    b = sub.add_parser("bench")
    b.add_argument("--eval-set", default="eval_set_y15_500.npz")
    b.add_argument("--cases", type=int, default=20)
    b.add_argument("--first", type=int, default=0)
    b.add_argument("--truths", nargs="+", default=["y15", "uniform"])
    b.add_argument("--noise", nargs="+", default=["robot"])
    b.add_argument("--strategies", nargs="+", default=["toward", "random", "fixed", "robust", "eig", "task"])
    b.add_argument("--box-lo", type=float, nargs=3, default=[-5.0, -20.0, -4.0])
    b.add_argument("--box-hi", type=float, nargs=3, default=[3.0, 20.0, 4.0])
    b.add_argument("--grid-mm", type=float, default=0.5)
    b.add_argument("--field-mm", type=float, default=0.5)
    b.add_argument("--tol", type=float, default=3.0, help="the policy's tolerance, +- mm per axis")
    b.add_argument("--stop-p", type=float, default=0.9)
    b.add_argument("--max-touch", type=int, default=15)
    b.add_argument("--robust-m", type=int, default=12)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--est-glance-p", type=float, default=0.0, help="the estimator's delayed-detection probability")
    b.add_argument("--est-glance-mm", type=float, default=4.0, help="... and the delay's reach (uniform)")
    b.add_argument("--confirm", type=int, default=1, help="stop after this many confident checks in a row")
    b.add_argument("--tag", default="", help="appended to the strategy names (a variant)")
    b.add_argument("--out", default="bench_y15")
    r = sub.add_parser("report")
    r.add_argument("--out", nargs="+", default=["bench_y15"])
    r.add_argument("--strategies", nargs="*")
    r.add_argument("--stop-p", type=float, default=0.9)
    a = p.parse_args()
    {"noise": cmd_noise, "bench": cmd_bench, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

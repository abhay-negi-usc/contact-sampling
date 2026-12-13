#!/usr/bin/env python3
"""Post-training reach certificate for a hook assembly policy given the true pose (LOG.md).

Claim certified for a start box B: every start pose in B reaches the assembled region G (every pose point within
2 mm of its assembled position, linking > 0.9) within T policy steps, and keeps at least MARGIN mm of mesh clearance
from the eyelet until it gets there, under the free-space step model

    p' = p + kp * Dp + beta * (Dth x v) + beta2 * (Dth x (Dth x v))     Dp = max_delta[:3] * a, Dth (rad) likewise,
    R' = Exp(w) R,  w = kr * Dth + gam * (v x Dp) + delta * (v x (v x Dth))   a = clip(policy(obs(p, R)), -1, 1),
                                                                            v = R c, c = hook centre of mass,
    plus a per-step residual |w_p| <= rho_p, |w_r| <= rho_r (fit_step_model.py: MuJoCo free steps of this policy).

Sets are zonotopes in a local chart about a centre pose: {(p_c + dp, Exp(dth) R_c) : (dp, dth) = cz + G xi,
|xi| <= 1}; linear maps (the policy's CROWN lines, the chart's conjugation) act on the generators exactly, so only
the gap between the upper and lower lines and the remainders add new (box) generators (no wrapping effect).
Per step:
  - CROWN (backward linear bound propagation; ELU and the clamps relaxed by sound lines) bounds the next box's
    offsets S u + C a(u) linearly in u = (dp, dth, e), e the second-order part of the observation's rotation
    columns, |e| <= th^2 / 2 + th^3 / 6. The next centre is the step of the current one.
  - SO(3) composition: dth' = J_l(w_c) eta + Exp(w_c) dth + r, eta = w - w_c, with |r| <= K3 |eta|^2 + |zeta| |dth|
    (K3 measured numerically with a safety factor; |Log(Exp a Exp b) - a - b| <= |a| |b| checked the same way).
  - clearance: every pose of the step lies within translation t and rotation th of one of NS centre samples
    (the set's deviation bounds plus half the spacing of the samples), so its mesh clearance is at least
    min_q sdf(X q) - th |q| - t over the hook's surface points q (weighted_sep.py, exact eyelet SDF on the GPU);
    this must stay >= MARGIN (+ SLACK for the step's path not being the interpolation the bound assumes).
  - goal: the bound on every pose point's offset < 2 mm, and linking > 0.9 at the centre and the box's 64 corners
    (the linking check is sampled, not a bound), at the end of a step or at a sample along it, provided the step
    is certified clear up to that sample (contact after entering G is the seat, which the claim does not cover).
Boxes that fail (clearance, too large for the remainder bounds, or out of time) are split in two along their
widest dimension and tried again, down to --max-depth.

    conda run -n mujoco_env python verification/crown_reach.py certify --policy P --model M --out DIR
    conda run -n mujoco_env python verification/crown_reach.py selftest --policy P --model M
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "scripts"), str(HERE)]
import hook_rl_env as E  # noqa: E402
from eval_hook_rl import load_policy  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DT = torch.float64
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MARGIN = 0.5  # mm of mesh clearance kept (the simulation's convex parts read <= ~0.5 mm closer than the mesh)
SLACK = 0.05  # mm: the step's path against the interpolation between its ends
NS = 9  # samples along the centre's step
GOAL_KP_MM = E.SUCCESS_KP_MM
GOAL_LINK = E.SUCCESS_LINK
TH_LIMIT = 0.35  # rad: largest set rotation / step variation the remainder constants are measured for
OM_LIMIT = 0.30  # rad: largest centre turn per step (max_delta allows <= 0.21)


# ------------------------------------------------------------------ SO(3) helpers (numpy, batched)
def skew(v):
    z = np.zeros(v.shape[:-1] + (3, 3))
    z[..., 0, 1], z[..., 0, 2], z[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    z[..., 1, 0], z[..., 2, 0], z[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return z


def expm(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(v.shape[:-1] + (3, 3))


def logm(R):
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-2] + (3,))


def left_jac(v):
    th = np.linalg.norm(v, axis=-1)[..., None, None]
    K = skew(v)
    small = th < 1e-8
    ths = np.where(small, 1.0, th)
    a = np.where(small, 0.5, (1 - np.cos(ths)) / ths ** 2)
    b = np.where(small, 1 / 6, (ths - np.sin(ths)) / ths ** 3)
    return np.eye(3) + a * K + b * (K @ K)


def remainder_constants(rng, n=200000, om=OM_LIMIT, th=TH_LIMIT):
    """K3 with |Log(Exp(w + eta) Exp(-w)) - J_l(w) eta| <= K3 |eta|^2 (|w| <= OM_LIMIT, |eta| <= TH_LIMIT), and the
    largest |Log(Exp a Exp b) - a - b| / (|a| |b|) for |a|, |b| <= TH_LIMIT (the bound used is 1)."""
    def ball(r):
        v = rng.normal(size=(n, 3))
        return v / np.linalg.norm(v, axis=1, keepdims=True) * (r * rng.random((n, 1)) ** (1 / 3))
    w, eta = ball(om), ball(th)
    zeta = logm(expm(w + eta) @ expm(-w))
    lin = np.einsum("nij,nj->ni", left_jac(w), eta)
    k3 = (np.linalg.norm(zeta - lin, axis=1) / np.linalg.norm(eta, axis=1) ** 2).max()
    a, b = ball(th), ball(th)
    c = logm(expm(a) @ expm(b))
    bch = (np.linalg.norm(c - a - b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))).max()
    return float(k3), float(bch)


# ------------------------------------------------------------------ geometry constants
def hook_constants():
    import trimesh
    from hook_eyelet_model import ASSET_DIR, INCH, HOOK_YAW_DEG
    mesh = trimesh.load(ASSET_DIR / "hook.stl")
    mesh.apply_scale(INCH)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(HOOK_YAW_DEG), [0, 0, 1]))
    r_max = float(np.linalg.norm(mesh.vertices * 1e3, axis=1).max()) + 0.05
    geo = E.Geometry()
    q = geo.points.astype(np.float64)
    _, com, _ = E.hook_inertial()
    return dict(r_max=r_max, q=q, q_max=float(np.linalg.norm(q, axis=1).max()), com=np.asarray(com) * 1e3,
                floor_pts=geo.floor_check.astype(np.float64), hook_radius=float(geo.hook_radius), geo=geo)


# ------------------------------------------------------------------ the policy as a bounded network
class Net:
    def __init__(self, path):
        ac, kw = load_policy(path)
        sd = ac.state_dict()
        self.mu = sd["norm.mean"][:9].to(DEV, DT)
        self.sd = torch.sqrt(sd["norm.var"][:9] + 1e-8).to(DEV, DT)
        self.clip = float(ac.norm.clip)
        self.W = [sd[f"actor.{i}.weight"].to(DEV, DT) for i in (0, 2, 4, 6)]
        self.b = [sd[f"actor.{i}.bias"].to(DEV, DT) for i in (0, 2, 4, 6)]
        self.max_delta = np.array(kw.get("max_delta", E.MAX_DELTA), dtype=np.float64)
        self.ac = ac

    def forward(self, obs):
        """Clipped action (B, 6) for observations obs (B, 9) (torch)."""
        z = torch.clamp((obs - self.mu) / self.sd, -self.clip, self.clip)
        h = z
        for i in range(3):
            h = torch.nn.functional.elu(h @ self.W[i].T + self.b[i])
        return torch.clamp(h @ self.W[3].T + self.b[3], -1.0, 1.0)


def obs_of(p, R):
    """Policy observation (B, 9): position / 50 mm, the first two columns of R."""
    return np.concatenate([p / 50.0, R[:, :, 0], R[:, :, 1]], axis=1)


def elu_relax(l, u):
    """Sound lines aL x + bL <= ELU(x) <= aU x + bU on [l, u] (ELU is convex and increasing)."""
    f = lambda x: torch.where(x >= 0, x, torch.expm1(torch.clamp(x, max=0.0)))
    df = lambda x: torch.where(x >= 0, torch.ones_like(x), torch.exp(torch.clamp(x, max=0.0)))
    w = u - l
    tiny = w < 1e-9
    chord = (f(u) - f(l)) / torch.where(tiny, torch.ones_like(w), w)
    aU = torch.where(tiny, df(u), chord)  # tiny: slope at u through (l, f(l)) stays above (convexity)
    bU = f(l) - aU * l
    d = torch.where(aU < 1, torch.log(torch.clamp(aU, min=1e-300)), torch.zeros_like(aU))
    d = torch.minimum(torch.maximum(d, l), u)
    aL = df(d)
    bL = f(d) - aL * d
    pos = l >= 0
    one, zero = torch.ones_like(l), torch.zeros_like(l)
    return (torch.where(pos, one, aL), torch.where(pos, zero, bL), torch.where(pos, one, aU),
            torch.where(pos, zero, bU))


def clamp_relax(l, u, c):
    """Sound lines for clamp(x, -c, c) on [l, u]."""
    zero, one = torch.zeros_like(l), torch.ones_like(l)
    safe = lambda x: torch.where(x.abs() < 1e-12, torch.full_like(x, 1e-12), x)
    aL, bL, aU, bU = one.clone(), zero.clone(), one.clone(), zero.clone()
    low, high = u <= -c, l >= c
    lcross = (l < -c) & (u > -c) & (u <= c)
    ucross = (l >= -c) & (l < c) & (u > c)
    both = (l < -c) & (u > c)
    # below / above: constant
    for m, v in ((low, -c), (high, c)):
        aL, bL, aU, bU = (torch.where(m, zero, aL), torch.where(m, v * one, bL), torch.where(m, zero, aU),
                          torch.where(m, v * one, bU))
    # l < -c < u <= c: max(-c, x), convex: chord above; below: x or -c
    s = (u + c) / safe(u - l)
    pick_id = (u + c) > (-c - l)
    aU = torch.where(lcross, s, aU)
    bU = torch.where(lcross, -c - s * l, bU)
    aL = torch.where(lcross, torch.where(pick_id, one, zero), aL)
    bL = torch.where(lcross, torch.where(pick_id, zero, -c * one), bL)
    # -c <= l < c < u: min(c, x), concave: chord below; above: x or c
    s = (c - l) / safe(u - l)
    pick_id = (u - c) <= (c - l)
    aL = torch.where(ucross, s, aL)
    bL = torch.where(ucross, l - s * l, bL)
    aU = torch.where(ucross, torch.where(pick_id, one, zero), aU)
    bU = torch.where(ucross, torch.where(pick_id, zero, c * one), bU)
    # l < -c and u > c: lines through (l, -c)-(c, c) above and (-c, -c)-(u, c) below
    sU = 2 * c / safe(c - l)
    sL = 2 * c / safe(u + c)
    aU = torch.where(both, sU, aU)
    bU = torch.where(both, c - sU * c, bU)
    aL = torch.where(both, sL, aL)
    bL = torch.where(both, -c + sL * c, bL)
    return aL, bL, aU, bU


class Crown:
    """Bounds of S u + C a(u) + d for u in [lo, hi], a(u) = clip(net(clamp(W0 u + b0))) (per box W0, b0)."""

    def __init__(self, net):
        self.net = net

    def _back(self, LU, LL, bU, bL, level):
        """Propagate linear functionals on activation `level`'s output down to u."""
        for k in range(level, -1, -1):
            aL, cL, aU, cU = self.relax[k]
            P, N = LU.clamp(min=0), LU.clamp(max=0)
            bU = bU + (P * cU[:, None]).sum(-1) + (N * cL[:, None]).sum(-1)
            LU = P * aU[:, None] + N * aL[:, None]
            P, N = LL.clamp(min=0), LL.clamp(max=0)
            bL = bL + (P * cL[:, None]).sum(-1) + (N * cU[:, None]).sum(-1)
            LL = P * aL[:, None] + N * aU[:, None]
            if k == 0:
                bU = bU + torch.einsum("bmn,bn->bm", LU, self.b0)
                bL = bL + torch.einsum("bmn,bn->bm", LL, self.b0)
                LU, LL = torch.bmm(LU, self.W0), torch.bmm(LL, self.W0)
            else:
                W, b = self.net.W[k - 1], self.net.b[k - 1]
                bU, bL = bU + LU @ b, bL + LL @ b
                LU, LL = LU @ W, LL @ W
        return LU, LL, bU, bL

    def _conc(self, LU, LL, bU, bL):
        up = torch.einsum("bmn,bn->bm", LU.clamp(min=0), self.hi) + torch.einsum("bmn,bn->bm", LU.clamp(max=0),
                                                                                 self.lo) + bU
        lo = torch.einsum("bmn,bn->bm", LL.clamp(min=0), self.lo) + torch.einsum("bmn,bn->bm", LL.clamp(max=0),
                                                                                 self.hi) + bL
        return lo, up

    def run(self, W0, b0, lo, hi, C, S, d):
        self.W0, self.b0, self.lo, self.hi = W0, b0, lo, hi
        B = W0.shape[0]
        mid, rad = (lo + hi) / 2, (hi - lo) / 2
        zm = torch.einsum("bmn,bn->bm", W0, mid) + b0
        zr = torch.einsum("bmn,bn->bm", W0.abs(), rad)
        self.relax = [clamp_relax(zm - zr, zm + zr, self.net.clip)]
        for k in range(1, 5):  # pre-activations of ELU 1-3 and of the action clip
            W, b = self.net.W[k - 1], self.net.b[k - 1]
            L0 = W.expand(B, -1, -1)
            b_ = b.expand(B, -1)
            l, u = self._conc(*self._back(L0, L0, b_, b_, k - 1))
            self.relax.append(elu_relax(l, u) if k < 4 else clamp_relax(l, u, 1.0))
        zero = torch.zeros(C.shape[:2], dtype=DT, device=DEV)
        LU, LL, bU, bL = self._back(C, C, zero, zero, 4)
        LU, LL = LU + S, LL + S
        l, u = self._conc(LU, LL, bU, bL)
        return l + d, u + d

    def run_linear(self, W0, b0, lo, hi, C, S):
        """Linear bounds LL u + bL <= S u + C a(u) <= LU u + bU on [lo, hi] (not concretised)."""
        self.W0, self.b0, self.lo, self.hi = W0, b0, lo, hi
        B = W0.shape[0]
        mid, rad = (lo + hi) / 2, (hi - lo) / 2
        zm = torch.einsum("bmn,bn->bm", W0, mid) + b0
        zr = torch.einsum("bmn,bn->bm", W0.abs(), rad)
        self.relax = [clamp_relax(zm - zr, zm + zr, self.net.clip)]
        for k in range(1, 5):
            W, b = self.net.W[k - 1], self.net.b[k - 1]
            L0 = W.expand(B, -1, -1)
            b_ = b.expand(B, -1)
            l, u = self._conc(*self._back(L0, L0, b_, b_, k - 1))
            self.relax.append(elu_relax(l, u) if k < 4 else clamp_relax(l, u, 1.0))
        zero = torch.zeros(C.shape[:2], dtype=DT, device=DEV)
        LU, LL, bU, bL = self._back(C, C, zero, zero, 4)
        return LU + S, LL + S, bU, bL


# ------------------------------------------------------------------ zonotope sets: one step of a batch
def hull(cz, G):
    """Half-widths-from-zero of a zonotope's box hull: max |cz + G xi| per dimension, (B, 6)."""
    return np.abs(cz) + np.abs(G).sum(-1)


def reduce_order(G, max_gen):
    """Girard order reduction: keep the max_gen - 6 generators with the largest |g|_1 - |g|_inf, box the rest."""
    B, n, m = G.shape
    if m <= max_gen:
        return G
    score = np.abs(G).sum(1) - np.abs(G).max(1)
    order = np.argsort(-score, axis=1)
    keep = np.take_along_axis(G, order[:, None, :max_gen - n], axis=2)
    rest = np.take_along_axis(G, order[:, None, max_gen - n:], axis=2)
    box = np.zeros((B, n, n))
    box[:, np.arange(n), np.arange(n)] = np.abs(rest).sum(-1)
    return np.concatenate([keep, box], axis=2)


class Stepper:
    """Sets are zonotopes in a local chart about a centre pose (p_c, R_c): {(p_c + dp, Exp(dth) R_c) : (dp, dth) =
    cz + G xi, xi in [-1, 1]^m} (dp mm, dth rad)."""

    def __init__(self, net, model, consts, k3, warp, max_gen=60):
        self.net, self.c, self.warp = net, consts, warp
        self.crown = Crown(net)
        self.kp, self.beta = np.array(model["kappa_p"]), np.array(model["beta"])
        self.kr, self.gam = np.array(model["kappa_r"]), np.deg2rad(np.array(model["gamma_deg_per_mm2"]))
        self.beta2 = np.array(model.get("beta2", [0.0] * 3))
        self.dlt = np.array(model.get("delta_per_mm2", [0.0] * 3))
        self.rho_p, self.rho_r = np.array(model["rho_p_mm"]), np.deg2rad(np.array(model["rho_r_deg"]))
        self.k3 = k3
        self.max_gen = max_gen
        md = net.max_delta
        self.mdp, self.mdr = md[:3], np.deg2rad(md[3:])

    def centre_action(self, p, R):
        with torch.no_grad():
            return self.net.forward(torch.as_tensor(obs_of(p, R), dtype=DT, device=DEV)).cpu().numpy()

    def centre_step(self, p, R, a):
        """Model step of exact poses (no residual): next p, R, the turn w (rad)."""
        v = np.einsum("bij,j->bi", R, self.c["com"])
        Dp, Dr = self.mdp * a[:, :3], self.mdr * a[:, 3:]
        w = self.kr * Dr + self.gam * np.cross(v, Dp) + self.dlt * np.cross(v, np.cross(v, Dr))
        p1 = p + self.kp * Dp + self.beta * np.cross(Dr, v) + self.beta2 * np.cross(Dr, np.cross(Dr, v))
        return p1, expm(w) @ R, w

    def step(self, p, R, cz, G, chunk=384):
        """One step of zonotopes (p (B,3), R (B,3,3), cz (B,6), G (B,6,m)). Returns dict: next centre pose, cz, G,
        and the checks."""
        B, m = len(p), G.shape[2]
        a_c = self.centre_action(p, R)
        p1, R1, w = self.centre_step(p, R, a_c)
        h0 = hull(cz, G)
        thmax = np.linalg.norm(h0[:, 3:], axis=1)
        v = np.einsum("bij,j->bi", R, self.c["com"])
        Jl, Rw = left_jac(w), expm(w)
        sd, mu = self.net.sd.cpu().numpy(), self.net.mu.cpu().numpy()
        cn = np.linalg.norm(self.c["com"])
        res = {k: [] for k in ("cz", "G", "eta")}
        T = lambda x: torch.as_tensor(x, dtype=DT, device=DEV)
        for s in range(0, B, chunk):
            sl = slice(s, s + chunk)
            n = len(p[sl])
            eps = thmax[sl] ** 2 / 2 + thmax[sl] ** 3 / 6
            # u = (dp, dth, e) = c_u + G_u xi, xi in [-1, 1]^(m + 6)
            Gu = np.zeros((n, 12, m + 6))
            Gu[:, :6, :m] = G[sl]
            Gu[:, 6:, m:] = eps[:, None, None] * np.eye(6)[None]
            cu = np.concatenate([cz[sl], np.zeros((n, 6))], 1)
            c0, c1 = R[sl][:, :, 0], R[sl][:, :, 1]
            A = np.zeros((n, 9, 12))
            A[:, 0:3, 0:3] = np.eye(3) / 50.0
            A[:, 3:6, 3:6], A[:, 6:9, 3:6] = -skew(c0), -skew(c1)
            A[:, 3:6, 6:9], A[:, 6:9, 9:12] = np.eye(3), np.eye(3)
            bo = obs_of(p[sl], R[sl])
            W0u, b0 = A / sd[None, :, None], (bo - mu) / sd
            W0 = W0u @ Gu
            b0 = b0 + np.einsum("bmn,bn->bm", W0u, cu)
            vs = v[sl]
            Kv = skew(vs)
            Ceta = np.zeros((n, 3, 6))
            Ceta[:, :, 0:3] = (self.gam[:, None] * Kv) * self.mdp[None, None, :]
            Ceta[:, :, 3:6] = (np.diag(self.kr)[None] + self.dlt[:, None] * (Kv @ Kv)) * self.mdr[None, None, :]
            xr = self.mdr * a_c[sl][:, 3:]  # centre turn command (rad)
            Df = ((xr * vs).sum(1)[:, None, None] * np.eye(3)[None] + xr[:, :, None] * vs[:, None, :]
                  - 2 * vs[:, :, None] * xr[:, None, :])  # d/dx of x x (x x v)
            C = np.zeros((n, 12, 6))
            C[:, 0:3, 0:3] = np.diag(self.kp * self.mdp)
            C[:, 0:3, 3:6] = (self.beta[:, None] * -Kv + self.beta2[:, None] * Df) * self.mdr[None, None, :]
            C[:, 3:6] = Jl[sl] @ Ceta
            C[:, 6:9] = Ceta
            C[:, 9:12, 3:6] = np.diag(self.mdr)
            S = np.zeros((n, 12, 12))
            S[:, 0:3, 0:3] = np.eye(3)
            S[:, 3:6, 3:6] = Rw[sl]
            d = -np.einsum("bmk,bk->bm", C, a_c[sl]) + np.einsum("bmn,bn->bm", S, cu)
            S = S @ Gu
            ones = torch.ones((n, m + 6), dtype=DT, device=DEV)
            with torch.no_grad():
                LU, LL, bU, bL = self.crown.run_linear(T(W0), T(b0), -ones, ones, T(C), T(S))
            LU, LL, bU, bL = (x.cpu().numpy() for x in (LU, LL, bU, bL))
            M = (LU + LL) / 2
            centre = (bU + bL) / 2 + d
            half = (np.abs(LU - LL).sum(-1) + (bU - bL)) / 2 + 1e-9  # >= 0 by soundness of the bounds
            # remainders of the linearisation: v varies over the set by <= |dth| |c|; the beta2 term is quadratic
            # in the turn command, its variation h bounded by rows 9-11
            hn = np.linalg.norm(np.abs(M[:, 9:12]).sum(-1) + np.abs(centre[:, 9:12]) + half[:, 9:12], axis=1)
            mr = np.linalg.norm(self.mdr)
            rem_t = (np.abs(self.beta).max() * mr * thmax[sl] * cn
                     + np.abs(self.beta2).max() * (mr ** 2 * thmax[sl] * cn + 2 * hn ** 2 * cn))
            eta_x = (np.abs(self.gam).max() * np.linalg.norm(self.mdp) * thmax[sl] * cn
                     + np.abs(self.dlt).max() * mr * 2 * cn * thmax[sl] * cn)
            eta_h = np.abs(M[:, 6:9]).sum(-1) + np.abs(centre[:, 6:9]) + half[:, 6:9] + eta_x[:, None] + self.rho_r
            etan = np.linalg.norm(eta_h, axis=1)
            zetan = etan + self.k3 * etan ** 2
            rot_extra = (np.abs(Jl[sl]) @ self.rho_r) + np.abs(Jl[sl]).sum(-1) * eta_x[:, None]
            rot_extra = rot_extra + (self.k3 * etan ** 2 + zetan * thmax[sl])[:, None]
            diag = np.concatenate([half[:, 0:3] + rem_t[:, None] + self.rho_p, half[:, 3:6] + rot_extra], 1)
            Gn = np.concatenate([M[:, 0:6], diag[:, :, None] * np.eye(6)[None]], 2)
            res["cz"].append(centre[:, 0:6]), res["G"].append(reduce_order(Gn, self.max_gen)), res["eta"].append(etan)
        czn = np.concatenate(res["cz"])
        mg = max(g.shape[2] for g in res["G"])
        Gn = np.concatenate([np.pad(g, ((0, 0), (0, 0), (0, mg - g.shape[2]))) for g in res["G"]])
        etan = np.concatenate(res["eta"])
        h1 = hull(czn, Gn)
        thmax_new = np.linalg.norm(h1[:, 3:], axis=1)
        wn = np.linalg.norm(w, axis=1)
        valid = (thmax <= TH_LIMIT) & (etan <= TH_LIMIT) & (wn <= OM_LIMIT) & (thmax_new <= TH_LIMIT)
        # clearance along the step
        sig = np.linspace(0, 1, NS)
        pp = p[:, None] + sig[None, :, None] * (p1 - p)[:, None]
        RR = expm(sig[None, :, None] * w[:, None]) @ R[:, None]
        poses = np.concatenate([pp, np.rad2deg(logm(RR))], -1).reshape(-1, 6)
        tdev = np.maximum(np.linalg.norm(h0[:, :3], axis=1), np.linalg.norm(h1[:, :3], axis=1))
        rdev = (np.maximum(thmax, thmax_new) + wn * etan + wn ** 2 * thmax + self.k3 * etan ** 2
                + (etan + self.k3 * etan ** 2) * thmax)
        dev = tdev + self.c["r_max"] * rdev + SLACK  # crude (farthest-point) deviation, for the floor check
        # every pose of the step lies within t_tot and th_tot of some centre sample: radius-weighted clearance
        t_tot = tdev + np.linalg.norm(p1 - p, axis=1) / (2 * (NS - 1))
        th_tot = rdev + wn / (2 * (NS - 1))
        ws = self.warp.wsep(poses, np.repeat(th_tot, NS)).reshape(B, NS)
        clear = ws.min(1) - t_tot - SLACK
        sep = ws
        fz = np.einsum("bsij,kj->bski", RR, self.c["floor_pts"])[..., 2].min(-1) + pp[..., 2]
        floor_ok = (fz.min(1) - self.c["hook_radius"] - dev) > E.FLOOR_Z + MARGIN
        q = self.c["q"]
        kp_c = np.linalg.norm(np.einsum("bij,kj->bki", R1, q) + p1[:, None] - q[None], axis=-1).max(1)
        tnew = np.linalg.norm(h1[:, :3], axis=1)
        kp_bound = kp_c + tnew + self.c["q_max"] * thmax_new
        # entering G during the step: at sample j the whole set is within the deviation bounds (tdev, rdev) of the
        # centre sample, so its pose-point offsets are <= kp(centre_j) + tdev + q_max rdev; it counts if every
        # sample up to j is certified clear (contact after entering G is the seat)
        kp_path = np.linalg.norm(np.einsum("bsij,kj->bski", RR, q) + pp[:, :, None] - q[None, None], axis=-1).max(2)
        kpb_path = kp_path + tdev[:, None] + self.c["q_max"] * rdev[:, None]
        clear_cum = np.minimum.accumulate(ws, axis=1) - t_tot[:, None] - SLACK
        goal_path = (kpb_path < GOAL_KP_MM) & (clear_cum >= MARGIN)
        j_goal = np.where(goal_path.any(1), goal_path.argmax(1), -1)
        return dict(p=p1, R=R1, cz=czn, G=Gn, valid=valid, clear=clear, clear_ok=clear >= MARGIN, floor_ok=floor_ok,
                    kp_bound=kp_bound, in_goal_kp=kp_bound < GOAL_KP_MM, sep_min=sep.min(1), thmax=thmax_new,
                    tmax=tnew, etan=etan, j_goal=j_goal, path_p=pp, path_R=RR,
                    dev_half=np.maximum(h0, h1), clear_before=np.where(j_goal >= 0, clear_cum[np.arange(B),
                                                                                              np.maximum(j_goal, 0)],
                                                                         clear))

    def link_ok(self, p, R, cz, G):
        """Linking > GOAL_LINK at the centre and the 64 corners of each set's box hull (sampled check)."""
        corners = np.array(np.meshgrid(*[[-1, 1]] * 6, indexing="ij")).reshape(6, -1).T
        out = np.ones(len(p), bool)
        h = hull(cz, G)
        for i in range(len(p)):
            off = np.vstack([cz[i], corners * h[i]])
            _, link = self.c["geo"].features(p[i] + off[:, :3], expm(off[:, 3:]) @ R[i])
            out[i] = link.min() > GOAL_LINK
        return out


# ------------------------------------------------------------------ start set and branch and bound
def start_boxes(env, n_t, n_r):
    """Boxes of the nominal start set {(p_n + dp, Exp(pert) R_n)}: per axis NOMINAL_PERTURB, split n_t / n_r ways.
    In start-chart coordinates (dp mm, pert deg)."""
    P = E.NOMINAL_PERTURB
    edges = [np.linspace(-P[i], P[i], (n_t if i < 3 else n_r) + 1) for i in range(6)]
    lo = np.array(np.meshgrid(*[e[:-1] for e in edges], indexing="ij")).reshape(6, -1).T
    hi = np.array(np.meshgrid(*[e[1:] for e in edges], indexing="ij")).reshape(6, -1).T
    return lo, hi


def chart_zono(env, slo, shi, k3):
    """Centre pose and zonotope (cz, G) covering the start-chart box [slo, shi]: Exp(pert) R_n = Exp(delta) R_c with
    R_c = Exp(mid) R_n and delta = Log(Exp(mid + d) Exp(-mid)) = J_l(mid) d + r, |r| <= K3 |d|^2."""
    mid, hw = (slo + shi) / 2, (shi - slo) / 2
    p = env.nominal_pos[None] + mid[:, :3]
    midr, hr = np.deg2rad(mid[:, 3:]), np.deg2rad(hw[:, 3:])
    R = expm(midr) @ env.nominal_rot.as_matrix()[None]
    n = len(slo)
    G = np.zeros((n, 6, 12))
    G[:, 0:3, 0:3] = hw[:, :3, None] * np.eye(3)[None]
    G[:, 3:6, 3:6] = left_jac(midr) * hr[:, None, :]
    G[:, 3:6, 9:12] = (k3 * np.linalg.norm(hr, axis=1) ** 2)[:, None, None] * np.eye(3)[None]
    return p, R, np.zeros((n, 6)), G


def propagate(stepper, env, slo, shi, k3_chart, max_gen, max_steps):
    """Run start-chart boxes [slo, shi] through the certificate: status ("goal", "clearance", "large", "floor",
    "time"), steps used and the smallest clearance margin seen."""
    p, R, cz, G = chart_zono(env, slo, shi, k3_chart)
    n = len(p)
    alive = np.ones(n, bool)
    status = np.full(n, "time", dtype=object)
    steps = np.zeros(n, int)
    min_clear = np.full(n, np.inf)
    G = np.pad(G, ((0, 0), (0, 0), (0, max(0, max_gen - G.shape[2]))))
    for t in range(max_steps):
        idx = np.flatnonzero(alive)
        if not len(idx):
            break
        r = stepper.step(p[idx], R[idx], cz[idx], G[idx])
        bad_valid, bad_clear, bad_floor = ~r["valid"], ~r["clear_ok"], ~r["floor_ok"]
        gp = (r["j_goal"] >= 0) & ~bad_valid & ~bad_floor
        if gp.any():
            gi = np.flatnonzero(gp)
            j = r["j_goal"][gi]
            lk = stepper.link_ok(r["path_p"][gi, j], r["path_R"][gi, j], np.zeros((len(gi), 6)),
                                 r["dev_half"][gi][:, :, None] * np.eye(6)[None])
            gp[gi[~lk]] = False
        min_clear[idx] = np.minimum(min_clear[idx], np.where(gp, r["clear_before"], r["clear"]))
        goal = gp | (r["in_goal_kp"] & ~bad_valid & ~bad_clear & ~bad_floor)
        ge = goal & ~gp
        if ge.any():
            gi = np.flatnonzero(ge)
            lk = stepper.link_ok(r["p"][gi], r["R"][gi], r["cz"][gi], r["G"][gi])
            goal[gi[~lk]] = False
        bad_clear = bad_clear & ~goal
        p[idx], R[idx], cz[idx] = r["p"], r["R"], r["cz"]
        Gr = r["G"]
        G[idx] = np.pad(Gr, ((0, 0), (0, 0), (0, G.shape[2] - Gr.shape[2])))[:, :, :G.shape[2]]
        steps[idx] = t + 1
        for mask, name in ((bad_valid, "large"), (bad_clear, "clearance"), (bad_floor, "floor")):
            m_ = mask & (status[idx] == "time")
            status[idx[m_]] = name
        status[idx[goal]] = "goal"
        alive[idx[goal | bad_valid | bad_clear | bad_floor]] = False
    return status, steps, min_clear


def certify(args):
    rng = np.random.default_rng(0)
    model = json.loads(Path(args.model).read_text())
    net = Net(args.policy)
    consts = hook_constants()
    k3, bch = remainder_constants(rng)
    k3 = 1.5 * k3
    assert bch <= 1.0, bch
    k3_chart = 1.5 * remainder_constants(rng, om=0.5, th=np.deg2rad(8.0))[0]
    from weighted_sep import WeightedSep
    warp = WeightedSep(verbose=False)
    stepper = Stepper(net, model, consts, k3, warp, max_gen=args.max_gen)
    env = E.HookAssemblyBatch(1, task="nominal")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    slo, shi = start_boxes(env, args.n_t, args.n_r)
    depth = np.zeros(len(slo), int)
    total_vol = np.prod(2 * E.NOMINAL_PERTURB)
    vol = lambda lo_, hi_: np.prod(hi_ - lo_, axis=1) / total_vol
    certified, failed = [], []
    t0 = time.time()
    rnd = 0
    summary = {"k3": k3, "k3_chart": k3_chart, "bch_ratio": bch, "model": model, "margin_mm": MARGIN,
               "slack_mm": SLACK, "r_max": consts["r_max"], "policy": args.policy, "rounds": []}
    while len(slo) and rnd <= args.max_depth:
        n = len(slo)
        status, steps, min_clear = propagate(stepper, env, slo, shi, k3_chart, args.max_gen, args.max_steps)
        ok = status == "goal"
        certified.append(dict(lo=slo[ok], hi=shi[ok], steps=steps[ok], min_clear=min_clear[ok]))
        bad = ~ok
        names, counts = np.unique(status[bad].astype(str), return_counts=True)
        row = {"round": rnd, "boxes": int(n), "certified": int(ok.sum()),
               "certified_vol": float(sum(vol(c["lo"], c["hi"]).sum() for c in certified)),
               "fail_reasons": dict(zip(names.tolist(), counts.tolist())),
               "fail_vol_this_round": float(vol(slo[bad], shi[bad]).sum()),
               "steps_certified_p50_max": [float(np.median(steps[ok])), int(steps[ok].max())] if ok.any() else None,
               "fail_step_p50": float(np.median(steps[bad])) if bad.any() else None,
               "elapsed_s": round(time.time() - t0, 1)}
        summary["rounds"].append(row)
        print(json.dumps(row), flush=True)
        flo, fhi, fdep = slo[bad], shi[bad], depth[bad]
        keep = (fdep < args.max_depth) & (status[bad] != "floor")
        failed.append(dict(lo=flo[~keep], hi=fhi[~keep], status=status[bad][~keep].astype(str)))
        flo, fhi, fdep = flo[keep], fhi[keep], fdep[keep]
        if 2 * len(flo) > args.max_boxes:
            print(f"stop: {2 * len(flo)} boxes would exceed --max-boxes", flush=True)
            failed.append(dict(lo=flo, hi=fhi, status=np.full(len(flo), "budget")))
            break
        width = (fhi - flo) * np.r_[np.ones(3), np.full(3, np.deg2rad(1.0) * args.lever)]
        dim = width.argmax(1)
        ar = np.arange(len(flo))
        mid = (flo[ar, dim] + fhi[ar, dim]) / 2
        a_hi, b_lo = fhi.copy(), flo.copy()
        a_hi[ar, dim], b_lo[ar, dim] = mid, mid
        slo, shi = np.vstack([flo, b_lo]), np.vstack([a_hi, fhi])
        depth = np.concatenate([fdep, fdep]) + 1
        rnd += 1
    cert = {k: np.concatenate([c[k] for c in certified]) for k in certified[0]}
    fail = {k: np.concatenate([f[k] for f in failed]) for k in failed[0]} if failed else {}
    np.savez(out / "certificate.npz", cert_lo=cert["lo"], cert_hi=cert["hi"], cert_steps=cert["steps"],
             cert_min_clear=cert["min_clear"], **{f"fail_{k}": v for k, v in fail.items()})
    summary["certified_volume_fraction"] = float(vol(cert["lo"], cert["hi"]).sum())
    summary["certified_boxes"] = int(len(cert["lo"]))
    summary["elapsed_s"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: summary[k] for k in ("certified_volume_fraction", "certified_boxes", "elapsed_s")}))


# ------------------------------------------------------------------ self tests
def in_zonotope(x, cz, G):
    """Is x in {cz + G xi : |xi| <= 1}? (LP feasibility; x (6,), G (6, m))."""
    from scipy.optimize import linprog
    m = G.shape[1]
    r = linprog(np.zeros(m), A_eq=G, b_eq=x - cz, bounds=[(-1, 1)] * m, method="highs")
    return r.status == 0


def selftest(args):
    rng = np.random.default_rng(1)
    model = json.loads(Path(args.model).read_text())
    net = Net(args.policy)
    consts = hook_constants()
    k3, bch = remainder_constants(rng)
    print(f"K3 {k3:.4f} (used x1.5), BCH ratio {bch:.4f} (bound 1)")
    k3 *= 1.5
    k3c = 1.5 * remainder_constants(rng, om=0.5, th=np.deg2rad(8.0))[0]
    env = E.HookAssemblyBatch(64, task="nominal", seed=5)
    obs = env.reset(level=env.task_level)
    dim = net.ac.norm.mean.shape[0]
    with torch.no_grad():
        ref = np.clip(net.ac.mean(net.ac.norm(torch.as_tensor(obs[:, :dim]))).numpy(), -1, 1)
        mine = net.forward(torch.as_tensor(obs[:, :9], dtype=DT, device=DEV)).cpu().numpy()
    print("network match max |diff|", np.abs(ref - mine).max())

    class NoWarp:
        def separation(self, poses):
            return np.full(len(poses), 50.0)

        def wsep(self, poses, theta):
            return np.full(len(poses), 50.0)
    st = Stepper(net, model, consts, k3, NoWarp(), max_gen=args.max_gen)
    slo, shi = start_boxes(env, 4, 6)
    pick = rng.choice(len(slo), 24, replace=False)
    n_lp, n_bad = 0, 0
    for scale in (1.0, 0.2, 0.05):
        c_ = (slo[pick] + shi[pick]) / 2
        p, R, cz, G = chart_zono(env, c_ - scale * (shi[pick] - slo[pick]) / 2,
                                 c_ + scale * (shi[pick] - slo[pick]) / 2, k3c)
        # samples of the start set, tracked exactly under the model with random residuals
        ns = 300
        u = rng.uniform(-1, 1, (len(p), ns, 6))
        u = np.where(rng.random(u.shape) < 0.3, np.sign(u), u)
        pert = c_[:, None] + u * scale * (shi[pick] - slo[pick])[:, None] / 2
        Ps = env.nominal_pos + pert[..., :3]
        Rs = expm(np.deg2rad(pert[..., 3:])) @ env.nominal_rot.as_matrix()
        for t in range(16):
            r = st.step(p, R, cz, G)
            a = st.centre_action(Ps.reshape(-1, 3), Rs.reshape(-1, 3, 3))
            Pn, Rn, _ = st.centre_step(Ps.reshape(-1, 3), Rs.reshape(-1, 3, 3), a)
            Pn = Pn + rng.uniform(-1, 1, Pn.shape) * st.rho_p
            Rn = expm(rng.uniform(-1, 1, Pn.shape) * st.rho_r) @ Rn
            Ps, Rs = Pn.reshape(len(p), ns, 3), Rn.reshape(len(p), ns, 3, 3)
            dlt = np.concatenate([Ps - r["p"][:, None], logm(Rs @ np.swapaxes(r["R"], 1, 2)[:, None])], -1)
            ok = r["valid"]
            hv = hull(r["cz"], r["G"])
            box_viol = (np.abs(dlt) - hv[:, None]).max(-1)  # > 0: outside the box hull
            viol = box_viol[ok].max() if ok.any() else -1
            # exact zonotope membership (LP) for a few samples of valid sets
            for i in np.flatnonzero(ok)[:4]:
                for j in rng.choice(ns, 5, replace=False):
                    n_lp += 1
                    n_bad += not in_zonotope(dlt[i, j], r["cz"][i], r["G"][i])
            true_t = np.linalg.norm(np.abs(Ps - Ps.mean(1, keepdims=True)).max(1), axis=1)
            if t in (0, 5, 10, 15):
                print(f"scale {scale} step {t}: valid {ok.mean():.2f}, hull violation {viol:.2e}; "
                      f"set |dp| p50 {np.median(r['tmax']):.3f} mm vs samples {np.median(true_t):.3f}; "
                      f"|dth| p50 {np.rad2deg(np.median(r['thmax'])):.3f} deg; gens {r['G'].shape[2]}")
            p, R, cz, G = r["p"], r["R"], r["cz"], r["G"]
            if not ok.all():
                p, R, cz, G, Ps, Rs = p[ok], R[ok], cz[ok], G[ok], Ps[ok], Rs[ok]
                if not len(p):
                    break
    print(f"LP membership: {n_bad} of {n_lp} samples outside their zonotope (0 is sound)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["certify", "selftest"])
    ap.add_argument("--policy", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="/home/rp/abhay_ws/sim_local/verification/cert")
    ap.add_argument("--n-t", type=int, default=4, help="initial splits per translation axis")
    ap.add_argument("--n-r", type=int, default=6, help="initial splits per rotation axis")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--max-depth", type=int, default=12)
    ap.add_argument("--max-boxes", type=int, default=400000)
    ap.add_argument("--max-gen", type=int, default=60, help="zonotope generators kept (order reduction)")
    ap.add_argument("--lever", type=float, default=57.3, help="mm per rad for choosing the split dimension")
    args = ap.parse_args()
    (certify if args.cmd == "certify" else selftest)(args)


if __name__ == "__main__":
    main()

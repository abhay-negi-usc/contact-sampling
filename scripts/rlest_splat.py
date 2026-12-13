#!/usr/bin/env python3
"""A splat map (splat_map.py) of the hook's contact manifold from recorded RL contacts, and a fast field for a global
search over it (rlest_estimate.py's splat method): no CAD anywhere.

Map: reference contacts from the MPF's map (other episodes, true eyelet frame), each with its measured MuJoCo wrench
as the contact normal. The wrench W = (f, tau) about the hook origin, hook frame, is the separation's gradient with
respect to a body twist (moving along the force on the hook frees it); in the chart g = S6 Log(T),
dg = S6 J_r^-1 eps, so the normal is diag(1 / S6) J_r^T W (normalised). splat_map._fit fits the quadric patches to
the neighbours' heights and normal slopes, as splat_map.build with measured normals.

Field: splat_map.SplatField loops over every splat for every (particle, contact), too slow for SMC. FastField finds
each query's TOPK nearest splat centres through an inverted file (k-means cells, the NPROBE nearest cells searched)
and blends only their windows, with the same patch, window and fallback rules (an approximation where a window
reaches beyond the TOPK centres).

    m = build_map(T_mm, W)          # dict, splat_map's format
    F = FastField(m)
    f = F.residuals(g, Z_mm)        # (P, K) mm-eq; g eyelet poses (P, 6: mm, rotation vector deg) in the robot's
                                    # frame, Z (K, 4, 4) mm robot-frame hook poses
"""

import math

import numpy as np
import torch

import ciamr as C
import pose_filters as PF
import splat_map as SM

DEV = torch.device("cuda")
TOPK, NPROBE, CELLS = 16, 6, 1024
QCUT = 50.0


def wrench_normals(T_m, W):
    """Unit contact normals (N, 6) in g from wrenches W (N, 6: N, N m) at poses T (N, 4, 4) m."""
    xi = C.se3_log(T_m)
    Jr = C.se3_jl(-xi)  # J_r(xi) = J_l(-xi)
    n = np.einsum("nba,nb->na", Jr, W) / SM.S6
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def build_map(T_mm, W, K=32, order=2, c=1.0, ridge=1e-3, sheet_p=4, chunk=8192):
    T = T_mm.copy()
    T[:, :3, 3] *= 1e-3
    g = SM.features(T)
    nrm = wrench_normals(T, W)
    from scipy.spatial import cKDTree
    _, nb = cKDTree(g).query(g, K)
    parts = [SM._fit(g, nrm, nb[i:i + chunk], np.arange(i, min(i + chunk, len(g))), K, order, ridge, nrm, sheet_p)
             for i in range(0, len(g), chunk)]
    E, s, b, H, _ = [np.concatenate(x) for x in zip(*parts)]
    isc = np.zeros((len(g), 6))
    isc[:, 1:] = 1 / (c * s)
    isc[:, 0] = 1 / (c * np.median(s, 1))
    return dict(mu=g, E=E, isc=isc, b=b, H=H, K=K, order=order, c=c)


def _t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)


def se3_log_t(T):
    """Log (..., 6: rho, phi) of poses T (..., 4, 4), torch (ciamr's convention)."""
    import fg_contact as F
    return F.se3_log(T)


def rotvec_to_matrix(v):
    th = v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    k = v / th
    K = torch.zeros(v.shape[:-1] + (3, 3), dtype=v.dtype, device=v.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = k[..., 2], -k[..., 1], k[..., 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    I = torch.eye(3, dtype=v.dtype, device=v.device)
    return I + s * K + (1 - c) * (K @ K)


class FastField:
    def __init__(self, m, cells=CELLS, iters=25, seed=0):
        self.mu, self.E, self.isc, self.b, self.H = (_t(m[k]) for k in ("mu", "E", "isc", "b", "H"))
        gen = torch.Generator(device=DEV).manual_seed(seed)
        cent = self.mu[torch.randperm(len(self.mu), generator=gen, device=DEV)[:cells]].clone()
        for _ in range(iters):  # k-means cells
            a = torch.cdist(self.mu, cent).argmin(1)
            cnt = torch.bincount(a, minlength=cells).clamp(min=1)[:, None].float()
            cent = torch.zeros_like(cent).index_add_(0, a, self.mu) / cnt
        a = torch.cdist(self.mu, cent).argmin(1)
        order = torch.argsort(a)
        counts = torch.bincount(a, minlength=cells)
        M = int(counts.max())
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(len(a), device=DEV) - start[a[order]]
        self.members = torch.full((cells, M), -1, dtype=torch.long, device=DEV)
        self.members[a[order], pos] = order
        self.cent = cent
        self.M = M

    def field(self, g, chunk=16384):
        """f (Q,) and the nearest window's q (Q,) at feature points g (Q, 6) mm-eq."""
        f_out, q_out = torch.empty(len(g), device=DEV), torch.empty(len(g), device=DEV)
        for a in range(0, len(g), chunk):
            x = g[a:a + chunk]
            cells = torch.cdist(x, self.cent).topk(NPROBE, largest=False).indices  # (Q, NPROBE)
            cand = self.members[cells].flatten(1)  # (Q, NPROBE M)
            valid = cand >= 0
            cc = cand.clamp(min=0)
            d = (x[:, None] - self.mu[cc]).square().sum(-1).masked_fill(~valid, math.inf)
            k = min(TOPK, d.shape[1])
            near = cc.gather(1, d.topk(k, largest=False).indices)  # (Q, k)
            y = torch.einsum("qkab,qkb->qka", self.E[near], x[:, None] - self.mu[near])
            q = (y * self.isc[near]).square().sum(-1)
            t = y.clone()
            t[..., 0] = 0
            Ht = torch.einsum("qkab,qkb->qka", self.H[near], t)
            h = (self.b[near] * t).sum(-1) + 0.5 * (t * Ht).sum(-1)
            gr = self.b[near] + Ht
            fj = (y[..., 0] - h) / torch.sqrt(1 + gr.square().sum(-1))
            lw = torch.where(q < QCUT, -0.5 * q, torch.full_like(q, -math.inf))
            w = torch.softmax(lw, 1)
            has = (q < QCUT).any(1)
            qb, ib = q.min(1)
            fb = fj.gather(1, ib[:, None])[:, 0]
            f_out[a:a + chunk] = torch.where(has, (torch.nan_to_num(w) * fj).sum(1), fb)
            q_out[a:a + chunk] = qb
        return f_out, q_out

    def residuals(self, g, Z):
        """f (P, K) mm-eq of robot-frame hook poses Z (K, 4, 4) mm against eyelets at g (P, 6: mm, deg)."""
        R = rotvec_to_matrix(torch.deg2rad(g[:, 3:].float()))
        t = g[:, :3].float()
        Rt = R.transpose(1, 2)
        L = torch.zeros(len(g), len(Z), 4, 4, device=DEV)
        L[..., :3, :3] = Rt[:, None] @ Z[None, :, :3, :3]
        L[..., :3, 3] = torch.einsum("pab,pkb->pka", Rt, Z[None, :, :3, 3] - t[:, None])
        L[..., 3, 3] = 1
        xi = se3_log_t(L)
        gq = torch.cat([xi[..., :3], xi[..., 3:] * (C.Config().s_r * 1e3)], -1)  # mm-eq
        f, q = self.field(gq.reshape(-1, 6))
        self.q = q.view(len(g), len(Z))
        return f.view(len(g), len(Z))


class ExactField:
    """splat_map.SplatField (every splat's window, exact) behind FastField's interface."""

    def __init__(self, m):
        self.sf = SM.SplatField(m)

    def residuals(self, g, Z):
        import fg_contact as F
        g = g.double()
        X = torch.zeros(len(g), 4, 4, dtype=torch.float64, device=DEV)
        X[:, :3, :3] = rotvec_to_matrix(torch.deg2rad(g[:, 3:]))
        X[:, :3, 3], X[:, 3, 3] = g[:, :3] * 1e-3, 1
        Zm = Z.double().clone()
        Zm[:, :3, 3] *= 1e-3
        f = self.sf.residuals(F.se3_log(X), Zm.cpu().numpy())
        self.q = self.sf.q
        return f


class SplatProblem(PF.Problem):
    """pose_filters.Problem with the splat field as the residual: Cauchy, scale s: the residual
    sign(f) sqrt(2 log(1 + (f / s)^2)) makes -r^2 / 2 the Cauchy log likelihood."""

    def __init__(self, field, poses_mm, s, bound):
        T = np.zeros((len(poses_mm), 4, 4))
        from scipy.spatial.transform import Rotation
        T[:, :3, :3] = Rotation.from_quat(poses_mm[:, 3:], scalar_first=True).as_matrix()
        T[:, :3, 3], T[:, 3, 3] = poses_mm[:, :3], 1
        self.field, self.Z = field, _t(T)
        self.dev, self.k, self.sigma, self.s = DEV, len(poses_mm), float(s), float(s)
        self.offset, self.robust, self.offset_tau, self.debias = 0.0, None, None, None
        self.bound = torch.as_tensor(np.broadcast_to(np.asarray(bound, np.float64), (6,)).copy(),
                                     dtype=torch.float32, device=DEV)
        self.evals = 0

    def residuals(self, g):
        self.evals += len(g) * self.k
        out = []
        per = max(1, 2 ** 20 // self.k)
        for a in range(0, len(g), per):
            f = self.field.residuals(g[a:a + per], self.Z)
            out.append(torch.sign(f) * torch.sqrt(2 * torch.log1p((f / self.s) ** 2)))
        return torch.cat(out)

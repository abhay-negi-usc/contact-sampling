#!/usr/bin/env python3
"""Contact localization as a factor graph over proprioception and wrench, contacts as constraints, solved locally
(no global search): batched Levenberg-Marquardt over the hole pose X with every per-contact variable eliminated by
a Schur complement (the arrowhead of bundle adjustment), on the Warp separation models of ciamr_contacts (peg:
peg_warp_model, exact; hook: contact_gpu, eyelet SDF and hook balls).

Variables and factors (per trial; poses mm, twists (v mm, w rad), the hole at X in the trial frame, perturbed as
X Exp(d)):
  prior     Log(X) ~ N(0, prior SD)                                   (global)
  gauss     phi(X^-1 Z_k) / sigma_phi                                 the separation at the measured pose
  eiv       nu_k ~ N(0, Sigma); phi(T_k*) = 0 (SD EPS), T_k* = X^-1 Z_k Exp(-nu_k)
            the recorded pose is the true one plus noise, and the true one touches: errors in variables, a latent
            pose per contact and the contact as a hard constraint
  wrench    W_k = lambda_k g(T_k*) + e, e ~ N(0, S_w): the measured wrench (tool frame) is the multiplier of the
            contact constraint times its gradient g, the contact manifold's normal in SE(3) (frictionless,
            quasi-static); lambda_k >= 0 latent. "eiv+w": at T_k*; "gauss+w": at the measured pose. Optionally a
            Cauchy kernel per contact's wrench block: a line or two-point contact's wrench mixes two features'
            gradients, which one gradient cannot match.
  The latent poses are solved per contact (damped LM, a bisection onto the manifold along the Sampson step, and a
  multistart within a few noise SDs: the torque says where on the tool the contact is, a local step cannot change
  feature), re-solved at every candidate X (variable projection).
  marg      the latent pose integrated out instead: p(Z_k | X) ~ density of phi(X^-1 Z_k Exp(-nu)) at 0, nu ~ N(0,
            Sigma), by a Gaussian KDE (bandwidth h) over M fixed draws; residual sqrt(-2 log of it)
g is the body-frame gradient of the separation (central differences), and its own body-frame Jacobian G (central
differences of g) enters the wrench factor's Jacobian.

    sep = Separation("peg")
    fit = solve(sep, "eiv", Z, X0, sd_noise, sd_prior)          # Z (B, K, 4, 4) mm
"""

import math

import numpy as np
import torch

import ciamr_contacts as CC

DEV = torch.device("cuda")
F64 = torch.float64
EPS = 0.002  # mm: SD of the contact constraint (hard)
H1 = (0.005, 1e-4)  # FD steps for g (mm, rad)
H2 = (0.05, 1e-3)  # FD steps for G
CHUNK = {"peg": 2 ** 21, "hook": 2 ** 15}


# ---------------------------------------------------------------- SE(3), torch, twists (v, w)

def hat(w):
    O = torch.zeros(w.shape[:-1] + (3, 3), dtype=w.dtype, device=w.device)
    O[..., 0, 1], O[..., 0, 2], O[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    O[..., 1, 0], O[..., 2, 0], O[..., 2, 1] = w[..., 2], -w[..., 1], w[..., 0]
    return O


def _abc(th):
    t2 = th * th
    small = th < 1e-3
    t = torch.where(small, torch.ones_like(th), th)
    a = torch.where(small, 1 - t2 / 6, torch.sin(t) / t)
    b = torch.where(small, 0.5 - t2 / 24, (1 - torch.cos(t)) / t ** 2)
    c = torch.where(small, 1 / 6 - t2 / 120, (t - torch.sin(t)) / t ** 3)
    return a, b, c


def se3_exp(xi):
    w = xi[..., 3:]
    a, b, c = _abc(w.norm(dim=-1))
    K = hat(w)
    I = torch.eye(3, dtype=xi.dtype, device=xi.device)
    KK = K @ K
    T = torch.zeros(xi.shape[:-1] + (4, 4), dtype=xi.dtype, device=xi.device)
    T[..., :3, :3] = I + a[..., None, None] * K + b[..., None, None] * KK
    T[..., :3, 3] = ((I + b[..., None, None] * K + c[..., None, None] * KK) @ xi[..., :3, None])[..., 0]
    T[..., 3, 3] = 1
    return T


def so3_log(R):
    cos = ((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1) / 2).clamp(-1, 1)
    th = torch.arccos(cos)
    w = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    small = th < 1e-4
    f = torch.where(small, 0.5 + th * th / 12, th / (2 * torch.sin(torch.where(small, torch.ones_like(th), th))))
    return f[..., None] * w


def se3_log(T):
    w = so3_log(T[..., :3, :3])
    th = w.norm(dim=-1)
    small = th < 1e-3
    t = torch.where(small, torch.ones_like(th), th)
    d = torch.where(small, 1 / 12 + th * th / 720, (1 / t ** 2 - (1 + torch.cos(t)) / (2 * t * torch.sin(t))))
    K = hat(w)
    Jinv = torch.eye(3, dtype=T.dtype, device=T.device) - 0.5 * K + d[..., None, None] * K @ K
    return torch.cat([(Jinv @ T[..., :3, 3:])[..., 0], w], -1)


def inv(T):
    out = torch.zeros_like(T)
    Rt = T[..., :3, :3].transpose(-1, -2)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -(Rt @ T[..., :3, 3:])[..., 0]
    out[..., 3, 3] = 1
    return out


def adjoint(T):
    """Ad_T (..., 6, 6) for twists (v, w)."""
    R, t = T[..., :3, :3], T[..., :3, 3]
    A = torch.zeros(T.shape[:-2] + (6, 6), dtype=T.dtype, device=T.device)
    A[..., :3, :3], A[..., :3, 3:], A[..., 3:, 3:] = R, hat(t) @ R, R
    return A


def pose_err(X, Xt):
    """Twist-like error of X against the truth Xt, in X's frame: (R^T (t_true - t) mm, Log(R^T R_true) rad)."""
    R = X[..., :3, :3]
    v = (R.transpose(-1, -2) @ (Xt[..., :3, 3] - X[..., :3, 3])[..., None])[..., 0]
    return torch.cat([v, so3_log(R.transpose(-1, -2) @ Xt[..., :3, :3])], -1)


def mat_to_wxyz(R):
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    d = torch.stack([1 + tr, 1 + 2 * R[..., 0, 0] - tr, 1 + 2 * R[..., 1, 1] - tr, 1 + 2 * R[..., 2, 2] - tr], -1)
    c = torch.stack([
        torch.stack([1 + tr, R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1),
        torch.stack([R[..., 2, 1] - R[..., 1, 2], d[..., 1], R[..., 0, 1] + R[..., 1, 0], R[..., 0, 2] + R[..., 2, 0]], -1),
        torch.stack([R[..., 0, 2] - R[..., 2, 0], R[..., 0, 1] + R[..., 1, 0], d[..., 2], R[..., 1, 2] + R[..., 2, 1]], -1),
        torch.stack([R[..., 1, 0] - R[..., 0, 1], R[..., 0, 2] + R[..., 2, 0], R[..., 1, 2] + R[..., 2, 1], d[..., 3]], -1),
    ], -2)
    i = d.argmax(-1)
    q = torch.gather(c, -2, i[..., None, None].expand(i.shape + (1, 4))).squeeze(-2)
    return q / q.norm(dim=-1, keepdim=True)


def steps(h):
    return torch.tensor([h[0]] * 3 + [h[1]] * 3, dtype=F64, device=DEV)


# ---------------------------------------------------------------- the contact model

class Separation:
    """phi(T): separations (N,) mm (float64) of tool poses T (N, 4, 4) mm in the CIAMR hole frame."""

    def __init__(self, geometry, hook_range=CC.THREADED):
        self.geometry = geometry
        self.geo = CC.Peg() if geometry == "peg" else CC.Hook(tuple(hook_range))
        self.model = self.geo.model
        self.frame = torch.as_tensor(self.geo.frame, dtype=F64, device=DEV)
        self.evals = 0

    def __call__(self, T):
        shp = T.shape[:-2]
        T = T.reshape(-1, 4, 4)
        out = torch.empty(len(T), dtype=F64, device=DEV)
        n = CHUNK[self.geometry]
        for a in range(0, len(T), n):
            Ta = self.frame @ T[a:a + n]
            poses = torch.cat([Ta[:, :3, 3], mat_to_wxyz(Ta[:, :3, :3])], 1).float()
            if self.geometry == "peg":
                s = self.model.pair_separations(torch.zeros(len(poses), 6, device=DEV), poses)
            else:
                s = self.model.fast_separations(torch.zeros(1, 6, device=DEV), self.model.hook_points(poses))[0]
            out[a:a + n] = s.double()
        self.evals += len(T)
        return out.view(shp)

    def grad(self, T, h=H1):
        """phi (...,) and its body-frame gradient g (..., 6) at T (..., 4, 4) by central differences."""
        hs = steps(h)
        P = se3_exp(torch.cat([torch.diag(hs), -torch.diag(hs)]))  # (12, 4, 4)
        f = self(torch.cat([T[..., None, :, :], T[..., None, :, :] @ P], -3))
        return f[..., 0], (f[..., 1:7] - f[..., 7:]) / (2 * hs)

    def grad2(self, T):
        """phi, g (..., 6) and G (..., 6, 6), G[i, j] = d g_i(T Exp(e)) / d e_j, by central differences of g."""
        hs = steps(H2)
        P = se3_exp(torch.cat([torch.diag(hs), -torch.diag(hs)]))
        f, g = self.grad(torch.cat([T[..., None, :, :], T[..., None, :, :] @ P], -3))
        G = (g[..., 1:7, :] - g[..., 7:, :]).transpose(-1, -2) / (2 * hs)
        return f[..., 0], g[..., 0, :], G


def unit_wrench(sep, T):
    """The frictionless contact wrench direction at T (..., 4, 4): g scaled to a unit force (N; N mm per N)."""
    _, g = sep.grad(T)
    return g / g[..., :3].norm(dim=-1, keepdim=True).clamp(min=1e-9)


# ---------------------------------------------------------------- the graph

class Graph:
    """One method's factors on a batch of trials: Z (B, K, 4, 4) mm, noise SD (6) and prior SD (6) (mm, rad),
    sigma_phi (gauss), W (B, K, 6) and S_w (6) (wrench)."""

    def __init__(self, sep, method, Z, sd_noise, sd_prior, sigma_phi=None, W=None, sd_w=None, robust=None):
        self.sep, self.method, self.Z = sep, method, Z
        self.robust = robust  # Cauchy scale c^2 of the wrench block (None: Gaussian)
        self.B, self.K = Z.shape[:2]
        self.sn = torch.as_tensor(sd_noise, dtype=F64, device=DEV)
        self.sp = torch.as_tensor(sd_prior, dtype=F64, device=DEV)
        self.sigma_phi = sigma_phi
        self.W = W
        self.sw = None if sd_w is None else torch.as_tensor(sd_w, dtype=F64, device=DEV)
        self.latent_pose = method.startswith("eiv")
        self.wrench = method.endswith("+w")
        self.L = 6 * self.latent_pose + self.wrench
        self.w_scale = 1.0

    def init_locals(self, X):
        return self.lam_ls(X, torch.zeros(self.B, self.K, self.L, dtype=F64, device=DEV))

    def lam_ls(self, X, loc):
        """loc with each multiplier set to its least-squares value (>= 0) at the current tool poses."""
        if not self.wrench:
            return loc
        _, g = self.sep.grad(self.tool(X, loc))
        a, b = g / self.sw, self.W / self.sw
        loc = loc.clone()
        loc[..., -1] = ((a * b).sum(-1) / (a * a).sum(-1).clamp(min=1e-12)).clamp(min=0)
        return loc

    def tool(self, X, loc):
        T = inv(X)[:, None] @ self.Z
        return T @ se3_exp(-loc[..., :6]) if self.latent_pose else T

    def residuals(self, X, loc, jac=False):
        """Per-contact residuals r (B, K, m), global r_p (B, 6); with jac also J_G (B, K, m, 6), J_L (B, K, m, L)."""
        T = self.tool(X, loc)
        rp = so3_twist_log(X) / self.sp
        if jac and self.wrench:
            phi, g, G = self.sep.grad2(T)
        elif jac or self.wrench:
            phi, g = self.sep.grad(T)
        else:
            phi = self.sep(T)
        rs, JG, JL = [], [], []
        B, K = self.B, self.K
        z = lambda *s: torch.zeros(B, K, *s, dtype=F64, device=DEV)
        if jac:
            AdTi = adjoint(inv(T))
            dphi_dX = -(g[..., None, :] @ AdTi)[..., 0, :]  # (B, K, 6)
        if self.latent_pose:
            rs += [loc[..., :6] / self.sn, (phi / EPS)[..., None]]
            if jac:
                Jn = z(7, self.L)
                Jn[..., :6, :6] = torch.diag_embed((1 / self.sn).expand(B, K, 6))
                Jn[..., 6, :6] = -g / EPS
                JL.append(Jn)
                JG += [z(6, 6), (dphi_dX / EPS)[..., None, :]]
        else:
            rs.append((phi / self.sigma_phi)[..., None])
            if jac:
                JL.append(z(1, self.L))
                JG.append((dphi_dX / self.sigma_phi)[..., None, :])
        if self.wrench:
            lam = loc[..., -1]
            sw = self.sw * self.w_scale
            rw = (self.W - lam[..., None] * g) / sw
            f = torch.ones_like(lam)
            if self.robust:  # Cauchy on the contact's wrench block: rows scaled by sqrt(rho(s) / s), s = |rw|^2
                s2 = (rw ** 2).sum(-1).clamp(min=1e-12)
                f = torch.sqrt(self.robust * torch.log1p(s2 / self.robust) / s2)
            rs.append(rw * f[..., None])
            if jac:
                Jw = z(6, self.L)
                Jw[..., -1] = -g / sw
                if self.latent_pose:
                    Jw[..., :6] = lam[..., None, None] * G / sw[:, None]
                JL.append(Jw * f[..., None, None])
                JG.append(lam[..., None, None] * (G @ AdTi) / sw[:, None] * f[..., None, None])
        r = torch.cat(rs, -1)
        if not jac:
            return r, rp
        return r, rp, torch.cat(JG, -2), torch.cat(JL, -2)

    def cost(self, X, loc):
        r, rp = self.residuals(X, loc)
        return 0.5 * ((r ** 2).sum((1, 2)) + (rp ** 2).sum(1))


def so3_twist_log(X):
    """(t, Log R) of X (B, 4, 4): the prior's chart (a small-offset stand-in for the SE(3) log)."""
    return torch.cat([X[:, :3, 3], so3_log(X[:, :3, :3])], -1)


def lm(graph, X0, iters=300, mu0=1e-3, tol=1e-6, relax_iters=3, starts=0, restart=25, fd_grad=None, loc0=None):
    """Batched LM, the per-contact variables eliminated by a Schur complement and re-optimised at each candidate X
    (relax: variable projection, so the stiff contact constraint does not stall the steps). Returns X (B, 4, 4),
    the locals, the information of X (undamped Schur complement, B, 6, 6), costs, iterations, convergence flags."""
    X = X0.clone()
    loc = init_relax(graph, X) if loc0 is None else loc0.clone()
    if starts:
        loc = multistart(graph, X, loc, C=starts)
    B = graph.B
    mu = torch.full((B,), mu0, dtype=F64, device=DEV)
    cost = graph.cost(X, loc)
    live = torch.ones(B, dtype=torch.bool, device=DEV)
    its = torch.zeros(B, dtype=torch.long, device=DEV)
    scale = torch.tensor([tol] * 3 + [tol / 50] * 3, dtype=F64, device=DEV)
    for it in range(iters):
        if not live.any():
            break
        if starts and it and it % restart == 0:  # contacts may change feature as X moves
            loc = multistart(graph, X, loc, C=starts, seed=it)
            cost = graph.cost(X, loc)
        r, rp, JG, JL = graph.residuals(X, loc, jac=True)
        HGG = (JG.transpose(-1, -2) @ JG).sum(1) + torch.diag_embed((1 / graph.sp ** 2).expand(B, 6))
        if fd_grad:  # the reduced cost's gradient by differences over X at fixed locals (envelope theorem), the
            # Schur complement only as the metric: robust where the residuals' own Jacobians are noisy
            S = _schur(JG, JL, HGG, graph.L)
            dG = -torch.linalg.solve(S + mu[:, None, None] * torch.diag_embed(torch.diagonal(S, dim1=1, dim2=2)),
                                     reduced_grad(graph, X, loc, fd_grad)[..., None])[..., 0]
            dL = torch.zeros_like(loc)
        else:
            bG = (JG.transpose(-1, -2) @ r[..., None])[..., 0].sum(1) + rp / graph.sp
            dG, dL = _step(JG, JL, r, HGG, bG, mu, graph.L)
        Xn = X @ se3_exp(dG)
        locn = relax(graph, Xn, transport(graph, X, Xn, loc) if graph.latent_pose else loc + dL, relax_iters)
        cn = graph.cost(Xn, locn)
        ok = live & (cn < cost)
        X = torch.where(ok[:, None, None], Xn, X)
        loc = torch.where(ok[:, None, None], locn, loc)
        cost = torch.where(ok, cn, cost)
        mu = torch.where(ok, mu / 3, mu * 4)
        its = its + live.long()
        small = (dG.abs() / scale).amax(1) < 1
        live = live & ~((ok & small) | (mu > 1e12))
    info = information(graph, X, loc)
    return dict(X=X, loc=loc, info=info, cost=cost, iters=its, converged=~live)


def transport(graph, X, Xn, loc):
    """The latent poses carried from X to Xn with each contact held where it is on the hole (T* fixed in the hole
    frame): only their noise terms change, the contact and wrench residuals do not."""
    out = loc.clone()
    Zi = inv(graph.Z)
    out[..., :6] = -se3_log(Zi @ (Xn @ inv(X))[:, None] @ graph.Z @ se3_exp(-loc[..., :6]))
    return out


def relax(graph, X, loc, n, mu0=1e-4):
    """n Levenberg-Marquardt steps on each contact's variables at fixed X, a contact's step kept only where it lowers
    that contact's cost (with the contact constraint, a projection onto the contact manifold in the noise metric)."""
    if graph.L == 0:
        return loc
    mu = torch.full(loc.shape[:2], mu0, dtype=F64, device=DEV)
    I = 1e-12 * torch.eye(graph.L, dtype=F64, device=DEV)
    r, _, _, JL = graph.residuals(X, loc, jac=True)
    c = (r ** 2).sum(-1)
    for i in range(n):
        H = JL.transpose(-1, -2) @ JL
        H = H + mu[..., None, None] * torch.diag_embed(torch.diagonal(H, dim1=-2, dim2=-1)) + I
        dL = -torch.linalg.solve(H, (JL.transpose(-1, -2) @ r[..., None]))[..., 0]
        rn, _ = graph.residuals(X, loc + dL)
        cn = (rn ** 2).sum(-1)
        ok = cn < c
        if graph.wrench:  # complementarity: a contact pushes, never pulls
            ok = ok & ((loc + dL)[..., getattr(graph, "lam_idx", [-1])] >= 0).all(-1)
        loc = torch.where(ok[..., None], loc + dL, loc)
        c = torch.where(ok, cn, c)
        mu = torch.where(ok, mu / 3, mu * 4)
        if i < n - 1:
            r, _, _, JL = graph.residuals(X, loc, jac=True)
    return loc


def project_ray(graph, X, loc, smax=3.0, grid=13, bisect=24):
    """Each latent pose moved onto the contact manifold along its Sampson step (the step that zeroes the
    linearised separation at least noise cost), by bracketing on a grid of step multiples and bisection: a feasible
    start where Gauss-Newton on the min-separation stalls (a step multiple with the least |phi| if no sign change)."""
    if not graph.latent_pose:
        return loc
    nu = loc[..., :6]
    phi, g = graph.sep.grad(graph.tool(X, loc))
    Sb = -g * graph.sn ** 2
    step = (-phi / (-g * Sb).sum(-1).clamp(min=1e-12))[..., None] * Sb
    s = torch.linspace(0, smax, grid, dtype=F64, device=DEV)
    base = inv(X)[:, None] @ graph.Z
    f = graph.sep(base[:, :, None] @ se3_exp(-(nu[..., None, :] + s[:, None] * step[..., None, :])))
    cross = torch.sign(f) != torch.sign(f[..., :1])
    has = cross.any(-1)
    j = torch.where(has, cross.double().argmax(-1), f.abs().argmin(-1))
    lo, hi = s[(j - 1).clamp(min=0)], s[j]
    sgn = torch.sign(f[..., 0])
    for _ in range(bisect):
        mid = (lo + hi) / 2
        fm = graph.sep(base @ se3_exp(-(nu + mid[..., None] * step)))
        same = torch.sign(fm) == sgn
        lo, hi = torch.where(same, mid, lo), torch.where(same, hi, mid)
    t = torch.where(has, hi, s[j])
    out = loc.clone()
    out[..., :6] = nu + t[..., None] * step
    return graph.lam_ls(X, out)


def init_relax(graph, X, n=30):
    """The per-contact variables at X from the measured poses: the contact first, the wrench weighted in gradually
    (its factor's SD inflated 30x, 10x, 3x, 1x)."""
    loc = project_ray(graph, X, graph.init_locals(X))
    if not graph.wrench:
        return relax(graph, X, loc, n)
    for s in (30.0, 10.0, 3.0, 1.0):
        graph.w_scale = s
        loc = relax(graph, X, loc, n // 2)
    return loc


def multistart(graph, X, loc, C=32, spread=1.5, n=8, chunk=4, seed=0):
    """Each contact's variables restarted from C - 1 draws about its current latent pose (N(0, (spread Sigma)^2))
    plus the current one, each relaxed, the lowest-cost kept per contact: the latent pose can change feature (where
    on the tool the contact is), which the wrench's torque tells and a local step cannot reach. A search over each
    contact's latent pose within a few noise SDs, not over X."""
    if not graph.latent_pose:
        return loc
    gen = torch.Generator(device=DEV).manual_seed(seed)
    out = loc.clone()
    K, L = graph.K, graph.L
    for b0 in range(0, graph.B, chunk):
        b1 = min(graph.B, b0 + chunk)
        nb = b1 - b0
        sub = Graph(graph.sep, graph.method, graph.Z[b0:b1].repeat_interleave(C, 1), graph.sn, graph.sp,
                    graph.sigma_phi, None if graph.W is None else graph.W[b0:b1].repeat_interleave(C, 1),
                    graph.sw, graph.robust)
        lc = loc[b0:b1].repeat_interleave(C, 1).view(nb, K, C, L).clone()
        lc[:, :, 1:, :6] += torch.randn(nb, K, C - 1, 6, generator=gen, device=DEV, dtype=F64) * graph.sn * spread
        keep0 = lc[:, :, :1].clone()
        lc = project_ray(sub, X[b0:b1], lc.view(nb, K * C, L)).view(nb, K, C, L)
        lc[:, :, :1] = keep0  # the current variables stay a candidate as they are: never worse
        lc = lc.view(nb, K * C, L)
        if graph.wrench:
            for s in (3.0, 1.0):
                sub.w_scale = s
                lc = relax(sub, X[b0:b1], lc, n // 2)
        else:
            lc = relax(sub, X[b0:b1], lc, n)
        r, _ = sub.residuals(X[b0:b1], lc)
        c = (r ** 2).sum(-1).view(nb, K, C)
        best = c.argmin(-1)
        out[b0:b1] = lc.view(nb, K, C, L).gather(2, best[..., None, None].expand(nb, K, 1, L)).squeeze(2)
    return out


def _step(JG, JL, r, HGG, bG, mu, L):
    B = len(HGG)
    I6 = torch.eye(6, dtype=F64, device=DEV)
    A = HGG + mu[:, None, None] * torch.diag_embed(torch.diagonal(HGG, dim1=1, dim2=2)) + 1e-12 * I6
    if L == 0:
        return -torch.linalg.solve(A, bG[..., None])[..., 0], torch.zeros(*JG.shape[:2], 0, dtype=F64, device=DEV)
    HGL = JG.transpose(-1, -2) @ JL  # (B, K, 6, L)
    HLL = JL.transpose(-1, -2) @ JL
    bL = (JL.transpose(-1, -2) @ r[..., None])[..., 0]
    IL = torch.eye(L, dtype=F64, device=DEV)
    HLL = HLL + mu[:, None, None, None] * torch.diag_embed(torch.diagonal(HLL, dim1=-2, dim2=-1)) + 1e-12 * IL
    Y = torch.linalg.solve(HLL, torch.cat([HGL.transpose(-1, -2), bL[..., None]], -1))  # (B, K, L, 7)
    Sc = A - (HGL @ Y[..., :6]).sum(1)
    rhs = bG - (HGL @ Y[..., 6:])[..., 0].sum(1)
    dG = -torch.linalg.solve(Sc, rhs[..., None])[..., 0]
    dL = -(Y[..., 6] + (Y[..., :6] @ dG[:, None, :, None])[..., 0])
    return dG, dL


def _schur(JG, JL, HGG, L):
    if L == 0:
        return HGG
    HGL = JG.transpose(-1, -2) @ JL
    HLL = JL.transpose(-1, -2) @ JL + 1e-12 * torch.eye(L, dtype=F64, device=DEV)
    return HGG - (HGL @ torch.linalg.solve(HLL, HGL.transpose(-1, -2))).sum(1)


def reduced_grad(graph, X, loc, h):
    """Central-difference gradient (B, 6) of graph.cost over X's body twists at fixed per-contact variables."""
    hs = steps(h)
    B = len(X)
    out = torch.zeros(B, 6, dtype=F64, device=DEV)
    for i in range(6):
        e = torch.zeros(6, dtype=F64, device=DEV)
        e[i] = hs[i]
        out[:, i] = (graph.cost(X @ se3_exp(e), loc) - graph.cost(X @ se3_exp(-e), loc)) / (2 * hs[i])
    return out


def information(graph, X, loc):
    """The undamped Schur complement at (X, loc): X's information (B, 6, 6), Gauss-Newton."""
    r, rp, JG, JL = graph.residuals(X, loc, jac=True)
    B = graph.B
    H = (JG.transpose(-1, -2) @ JG).sum(1) + torch.diag_embed((1 / graph.sp ** 2).expand(B, 6))
    if graph.L == 0:
        return H
    HGL = JG.transpose(-1, -2) @ JL
    HLL = JL.transpose(-1, -2) @ JL + 1e-12 * torch.eye(graph.L, dtype=F64, device=DEV)
    return H - (HGL @ torch.linalg.solve(HLL, HGL.transpose(-1, -2))).sum(1)


# ---------------------------------------------------------------- the marginal (latent pose integrated out)

class Marginal:
    """p(Z_k | X) by a KDE over M fixed noise draws (common random numbers): residual r_k = sqrt(-2 log mean_m
    exp(-phi_km^2 / 2 h^2)), phi_km = phi(X^-1 Z_k Exp(-nu_m))."""

    def __init__(self, sep, Z, sd_noise, sd_prior, h, M=256, seed=0):
        self.sep, self.Z = sep, Z
        self.B, self.K = Z.shape[:2]
        self.sp = torch.as_tensor(sd_prior, dtype=F64, device=DEV)
        gen = torch.Generator(device=DEV).manual_seed(seed)
        nu = torch.randn(self.B, self.K, M, 6, generator=gen, device=DEV, dtype=F64) * torch.as_tensor(
            sd_noise, dtype=F64, device=DEV)
        self.N = se3_exp(-nu)  # (B, K, M, 4, 4)
        self.h, self.M, self.L = float(h), M, 0
        self.wrench = self.latent_pose = False

    def residuals(self, X, loc=None, jac=False):
        T = (inv(X)[:, None] @ self.Z)[:, :, None] @ self.N
        rp = so3_twist_log(X) / self.sp
        r = self._r(self.sep(T))
        if not jac:
            return r, rp
        hs = steps(H1)
        P = se3_exp(-torch.cat([torch.diag(hs), -torch.diag(hs)]))  # Exp(-d): X Exp(d) -> Exp(-d) X^-1
        rr = torch.stack([self._r(self.sep(P[j] @ T)) for j in range(12)], -1)  # (B, K, 1, 12)
        JG = (rr[..., :6] - rr[..., 6:]) / (2 * hs)
        return r, rp, JG, torch.zeros(self.B, self.K, 1, 0, dtype=F64, device=DEV)

    def _r(self, phi):
        q = -(phi / self.h) ** 2 / 2
        nll = -(torch.logsumexp(q, -1) - math.log(self.M))
        return torch.sqrt(2 * nll.clamp(min=1e-12))[..., None]

    def init_locals(self, X):
        return torch.zeros(self.B, self.K, 0, dtype=F64, device=DEV)

    def cost(self, X, loc):
        r, rp = self.residuals(X, loc)
        return 0.5 * ((r ** 2).sum((1, 2)) + (rp ** 2).sum(1))


def hessian_fd(obj, X, h=(0.01, 2e-4)):
    """Finite-difference Hessian (B, 6, 6) of obj.cost at X in X's body twists (the marginal's Laplace)."""
    hs = steps(h)
    loc = obj.init_locals(X)
    f0 = obj.cost(X, loc)
    E = torch.eye(6, dtype=F64, device=DEV) * hs
    B = len(X)
    Hm = torch.zeros(B, 6, 6, dtype=F64, device=DEV)
    fp = [obj.cost(X @ se3_exp(E[i]).expand(B, 4, 4), loc) for i in range(6)]
    fm = [obj.cost(X @ se3_exp(-E[i]).expand(B, 4, 4), loc) for i in range(6)]
    for i in range(6):
        Hm[:, i, i] = (fp[i] - 2 * f0 + fm[i]) / hs[i] ** 2
        for j in range(i + 1, 6):
            fpp = obj.cost(X @ se3_exp(E[i] + E[j]).expand(B, 4, 4), loc)
            fmm = obj.cost(X @ se3_exp(-E[i] - E[j]).expand(B, 4, 4), loc)
            Hm[:, i, j] = Hm[:, j, i] = (fpp - fp[i] - fp[j] + 2 * f0 - fm[i] - fm[j] + fmm) / (2 * hs[i] * hs[j])
    return Hm


# ---------------------------------------------------------------- the wrench as an oriented contact point

class WrenchPoints:
    """Each contact as an oriented point on the hole: the wrench's line of action (tool frame: n = f / |f|, the
    point n x tau / |f| on it) meets the known tool surface where the line enters it (the tool's outward normal -n
    there); through the measured pose that point and n are in the trial frame, and lie on the hole's surface with
    its outward normal. Residuals at X: the hole's signed distance at X^-1 P (SD from the pose noise along n) and
    the normal mismatch (SD from the rotation noise and the force noise), a Cauchy kernel per contact; a contact
    with several entries takes the one with the least cost (max-mixture). No per-contact search, no tool features
    in the objective: point-to-surface registration with normals."""

    def __init__(self, sep, Z, W, sd_noise, sd_prior, sd_w, robust=13.3, max_cand=4):
        self.sep, self.Z, self.W = sep, Z, W
        self.B, self.K = Z.shape[:2]
        self.sp = torch.as_tensor(sd_prior, dtype=F64, device=DEV)
        self.sn = torch.as_tensor(sd_noise, dtype=F64, device=DEV)
        self.L, self.wrench, self.latent_pose = 0, False, False
        self.robust = robust
        f, tau = W[..., :3], W[..., 3:]
        fn = f.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        n = f / fn
        p0 = torch.cross(n, tau, dim=-1) / fn
        s, ok = self._entries(p0, n, max_cand)  # (B, K, C)
        self.c = p0[..., None, :] + s[..., None] * n[..., None, :]  # tool-frame candidates (B, K, C, 3)
        self.ok = ok
        R, t = Z[..., :3, :3], Z[..., :3, 3]
        self.P = (R[:, :, None] @ self.c[..., None])[..., 0] + t[:, :, None]  # trial frame
        self.N = (R @ n[..., None])[..., 0]
        # the hole's normal is matched only where the tool touches with an edge (its own normal is not -n there);
        # where the tool's face carries the contact the hole may touch with an edge, whose normal is undefined
        hs = 0.02
        E = torch.eye(3, dtype=F64, device=DEV) * hs
        mt = torch.stack([(self.tool_sdf(self.c + E[i]) - self.tool_sdf(self.c - E[i])) / (2 * hs) for i in range(3)], -1)
        mt = mt / mt.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        self.use_n = (-(mt * n[..., None, :]).sum(-1)) < math.cos(math.radians(10.0))
        lever = torch.cross(self.c, n[..., None, :].expand_as(self.c), dim=-1).norm(dim=-1)
        self.sig_p = torch.sqrt(self.sn[0] ** 2 + (self.sn[3] * lever) ** 2)
        sf = float(sd_w[0])
        self.sig_n = torch.sqrt(self.sn[3] ** 2 + (sf / fn) ** 2)  # (B, K, 1)
        print(f"  wrench points: {ok.any(-1).float().mean():.3f} of contacts have an entry; "
              f"{ok.sum(-1).float().mean():.2f} candidates each; tool-edge (normal matched) "
              f"{(self.use_n & ok).sum() / ok.sum().clamp(min=1):.2f}", flush=True)

    def tool_sdf(self, p):
        if self.sep.geometry == "peg":
            from peg_probe import sd_boxes, PEG_BOXES
            boxes = torch.as_tensor(PEG_BOXES, dtype=p.dtype, device=DEV)
            return sd_boxes(torch.hypot(p[..., 0], p[..., 2]), p[..., 1], boxes)
        m = self.sep.model
        line, rad = m.line.to(p.dtype), m.radius.to(p.dtype)
        out = torch.empty(p.shape[:-1], dtype=p.dtype, device=DEV)
        flat, o = p.reshape(-1, 3), out.view(-1)
        for a in range(0, len(flat), 8192):
            o[a:a + 8192] = (torch.cdist(flat[a:a + 8192], line) - rad).amin(-1)
        return out

    def hole_sdf(self, q):
        if self.sep.geometry == "peg":
            from peg_probe import sd_boxes, HOLE_BOXES, Y_TOP
            boxes = torch.as_tensor(HOLE_BOXES, dtype=q.dtype, device=DEV)
            return sd_boxes(torch.hypot(q[..., 0], q[..., 2]), q[..., 1] + Y_TOP, boxes)
        return self.sep.model.sdf(q.float()).double()

    def _entries(self, p0, n, C, span=150.0, step=0.05, bisect=30):
        """Line parameters (B, K, C) where the line enters the tool (sdf + to - along n), the C nearest p0."""
        s = torch.arange(-span, span + step, step, dtype=F64, device=DEV)
        B, K = p0.shape[:2]
        out = torch.zeros(B, K, C, dtype=F64, device=DEV)
        ok = torch.zeros(B, K, C, dtype=torch.bool, device=DEV)
        for b in range(B):
            f = self.tool_sdf(p0[b, :, None] + s[:, None] * n[b, :, None])  # (K, S)
            enter = (f[:, :-1] > 0) & (f[:, 1:] <= 0)
            idx = torch.where(enter, s[:-1].abs()[None].expand_as(enter), torch.full_like(f[:, :-1], 1e9))
            order = idx.argsort(-1)[:, :C]
            lo, hi = s[order], s[order] + step
            valid = torch.gather(enter, 1, order)
            for _ in range(bisect):
                mid = (lo + hi) / 2
                fm = self.tool_sdf(p0[b, :, None] + mid[..., None] * n[b, :, None])
                lo, hi = torch.where(fm > 0, mid, lo), torch.where(fm > 0, hi, mid)
            out[b], ok[b] = (lo + hi) / 2, valid
        return out, ok

    def _block(self, X):
        """Per contact and candidate: the whitened residuals (B, K, C, 4)."""
        Xi = inv(X)
        q = (Xi[:, None, None, :3, :3] @ self.P[..., None])[..., 0] + Xi[:, None, None, :3, 3]
        d = self.hole_sdf(q)
        hs = 0.02
        E = torch.eye(3, dtype=F64, device=DEV) * hs
        grad = torch.stack([(self.hole_sdf(q + E[i]) - self.hole_sdf(q - E[i])) / (2 * hs) for i in range(3)], -1)
        m = grad / grad.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        Nh = (Xi[:, None, :3, :3] @ self.N[..., None])[..., 0]
        rn = (m - Nh[:, :, None]) / self.sig_n[..., None] * self.use_n[..., None]
        return torch.cat([(d / self.sig_p)[..., None], rn], -1)

    def _r(self, X):
        r = self._block(X)
        c2 = (r ** 2).sum(-1)
        c2 = torch.where(self.ok, c2, torch.full_like(c2, 1e9))
        j = c2.argmin(-1)
        r = r.gather(2, j[..., None, None].expand(*j.shape, 1, 4)).squeeze(2)
        s2 = (r ** 2).sum(-1).clamp(min=1e-12)
        f = torch.sqrt(self.robust * torch.log1p(s2 / self.robust) / s2)
        f = torch.where(self.ok.any(-1), f, torch.zeros_like(f))
        return r * f[..., None]

    def residuals(self, X, loc=None, jac=False):
        rp = so3_twist_log(X) / self.sp
        r = self._r(X)
        if not jac:
            return r, rp
        hs = steps(H1)
        J = torch.stack([(self._r(X @ se3_exp(hs[i] * torch.eye(6, dtype=F64, device=DEV)[i]))
                          - self._r(X @ se3_exp(-hs[i] * torch.eye(6, dtype=F64, device=DEV)[i]))) / (2 * hs[i])
                         for i in range(6)], -1)
        return r, rp, J, torch.zeros(self.B, self.K, 4, 0, dtype=F64, device=DEV)

    def init_locals(self, X):
        return torch.zeros(self.B, self.K, 0, dtype=F64, device=DEV)

    def cost(self, X, loc):
        r, rp = self.residuals(X, loc)
        return 0.5 * ((r ** 2).sum((1, 2)) + (rp ** 2).sum(1))

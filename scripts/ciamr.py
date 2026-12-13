#!/usr/bin/env python3
"""CIAMR: Contact-Information-Guided Adaptive Monte Carlo Registration (T-ASE-2026-5673, Algorithm 1), with its
ablations. Registers online contact poses Z (robot poses of the peg at contact, trial frame) against an offline
reference contact manifold M_h (peg poses at contact, hole frame) for the hole pose X: X^-1 Z_k should lie on M_h.

  offline   g(T) = S Log(T) (eq. 5), a kd-tree on g_j; per reference sample its K neighbours' local covariance
            Sigma_j of S Log(T_j^-1 T_l) plus eps_Sigma I (eq. 6), Sigma_j^-1 and the minimum-variance direction n_j
  weighting nearest neighbour c(i, k) in g (eq. 7), scaled residual r (eq. 8), d_M and d_N (eqs. 9, 10), fused
            e = alpha d_M + (1 - alpha) d_N with alpha_t, tau_t adapted from the particles' concentration kappa, the
            residual ratio gamma and the normalised ESS eta (eqs. 12-15); kernel exp(-sum (e / sigma_l)^2 / 2 tau),
            normalised afresh every iteration (eq. 16); weighted Lie-group mean (eq. 17)
  diffusion correspondences fixed at the mean, analytic Jacobian J = -S J_l^-1(e) Ad(T_r^-1) S^-1 (eq. 19), proxy
            curvature H over a subset of <= N_I,max observations (eq. 20), I = H + lambda_I Sigma_fix^-1, its
            inverse spectrally clipped and blended with Sigma_fix (eqs. 33-36); midpoint systematic resampling and
            Liu-West shrinkage with antithetic Hammersley normals (eq. 39)
  budget    reduction on convergence (E_t, its window's trend and CV, dispersion), recovery on a sustained rebound,
            with a cooldown (eqs. 40-42); resampling when the budget changes or ESS < 0.55 N_t

Units: m and rad (twists [rho, phi], translation first); poses are (..., 4, 4) arrays.

Variants (Section IV-B): full, isotropic (Sigma_j -> max(median tr Sigma_j / 6, EPS) I, alpha = 1),
fixed-likelihood (alpha 0.5, tau 1), posterior (Sigma_info -> RegCov(S C_t S)), random (random systematic start,
Gaussian diffusion), no-budget (N_t = N_0).
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm

VARIANTS = ("full", "isotropic", "fixed-likelihood", "posterior", "random", "no-budget")
EPS = 1e-12


# ---------------------------------------------------------------- SE(3), twist [rho, phi]

def hat(v):
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    out[..., 1, 0], out[..., 2, 0], out[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return out


def _coeffs(th):
    """sin th / th, (1 - cos th) / th^2, (th - sin th) / th^3, with series below 1e-4."""
    small = th < 1e-4
    t = np.where(small, 1.0, th)
    t2 = th * th
    a = np.where(small, 1 - t2 / 6, np.sin(t) / t)
    b = np.where(small, 0.5 - t2 / 24, (1 - np.cos(t)) / t ** 2)
    c = np.where(small, 1 / 6 - t2 / 120, (t - np.sin(t)) / t ** 3)
    return a, b, c


def so3_exp(phi):
    th = np.linalg.norm(phi, axis=-1)
    a, b, _ = _coeffs(th)
    K = hat(phi)
    return np.eye(3) + a[..., None, None] * K + b[..., None, None] * K @ K


def so3_log(R):
    cos = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(cos)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    small = th < 1e-4
    s = np.where(small, 1.0, np.sin(np.where(small, 1.0, th)))
    f = np.where(small, 0.5 + th * th / 12, th / (2 * s))
    return f[..., None] * w  # rotations of pi do not occur here (errors and contact poses within ~100 deg)


def so3_jl(phi):
    th = np.linalg.norm(phi, axis=-1)
    _, b, c = _coeffs(th)
    K = hat(phi)
    return np.eye(3) + b[..., None, None] * K + c[..., None, None] * K @ K


def so3_jl_inv(phi):
    th = np.linalg.norm(phi, axis=-1)
    small = th < 1e-4
    t = np.where(small, 1.0, th)
    d = np.where(small, 1 / 12 + th * th / 720, (1 / t ** 2 - (1 + np.cos(t)) / (2 * t * np.sin(t))))
    K = hat(phi)
    return np.eye(3) - 0.5 * K + d[..., None, None] * K @ K


def se3_exp(xi):
    T = np.zeros(xi.shape[:-1] + (4, 4))
    T[..., :3, :3] = so3_exp(xi[..., 3:])
    T[..., :3, 3] = np.einsum("...ab,...b->...a", so3_jl(xi[..., 3:]), xi[..., :3])
    T[..., 3, 3] = 1
    return T


def se3_log(T):
    phi = so3_log(T[..., :3, :3])
    rho = np.einsum("...ab,...b->...a", so3_jl_inv(phi), T[..., :3, 3])
    return np.concatenate([rho, phi], -1)


def se3_inv(T):
    out = np.zeros_like(T)
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -np.einsum("...ab,...b->...a", Rt, T[..., :3, 3])
    out[..., 3, 3] = 1
    return out


def adjoint(T):
    """Ad_T (..., 6, 6) for twists [rho, phi]: T Exp(xi) T^-1 = Exp(Ad_T xi)."""
    R, t = T[..., :3, :3], T[..., :3, 3]
    A = np.zeros(T.shape[:-2] + (6, 6))
    A[..., :3, :3] = R
    A[..., :3, 3:] = hat(t) @ R
    A[..., 3:, 3:] = R
    return A


def se3_jl(xi):
    """SE(3) left Jacobian (..., 6, 6) (Barfoot, eq. 7.86): Log(Exp(eps) Exp(xi)) = xi + J_l(xi)^-1 eps + O(eps^2)."""
    rho, phi = xi[..., :3], xi[..., 3:]
    th = np.linalg.norm(phi, axis=-1)
    small = th < 1e-3
    t = np.where(small, 1.0, th)
    c1 = np.where(small, 1 / 6 - th ** 2 / 120, (t - np.sin(t)) / t ** 3)
    c2 = np.where(small, 1 / 24 - th ** 2 / 720, (t ** 2 + 2 * np.cos(t) - 2) / (2 * t ** 4))
    c3 = np.where(small, 1 / 120 - th ** 2 / 2520, (2 * t - 3 * np.sin(t) + t * np.cos(t)) / (2 * t ** 5))
    P, Rh = hat(phi), hat(rho)
    PR, RP, PRP = P @ Rh, Rh @ P, P @ Rh @ P
    Q = (0.5 * Rh + c1[..., None, None] * (PR + RP + PRP) + c2[..., None, None] * (P @ PR + RP @ P - 3 * PRP)
         + c3[..., None, None] * (PRP @ P + P @ PRP))
    J = so3_jl(phi)
    out = np.zeros(xi.shape[:-1] + (6, 6))
    out[..., :3, :3], out[..., :3, 3:], out[..., 3:, 3:] = J, Q, J
    return out


def rot_angle(R):
    return np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))


# ---------------------------------------------------------------- the method

@dataclass
class Config:
    """Section IV-A's settings. Vectors with an axial entry are (lateral, lateral, axial): the paper's z is the
    insertion direction; Reference.axis maps it onto a geometry's axis."""
    variant: str = "full"
    T: int = 30
    N0: int = 250
    N_min: int = 120
    K: int = 50
    s_r: float = 0.02  # m / rad
    eps_sigma: float = 3e-7
    sigma_l: float = 2.5
    alpha: tuple = (0.4, 0.7)
    tau: tuple = (0.9, 1.6)
    omega: tuple = (0.55, 0.25, 0.20)  # kappa, gamma, eta
    sigma_p_ref: float = 0.003
    sigma_r_ref: float = 0.03
    c_M: float = 3.0
    Q_max: int = 30
    eps_K: float = 1e-9
    beta: float = 0.5
    N_I_max: int = 60
    lambda_I: float = 1e-3
    sigma_min: tuple = (0.001, 0.001, 0.002, 0.01, 0.01, 0.01)  # m, rad; sigma_res = sigma_min
    sigma_max_factor: float = 10.0
    eps_d: float = EPS
    ess_frac: float = 0.55
    h_LW: float = 0.6
    s_event: dict = field(default_factory=lambda: {"ordinary": 1.0, "reduction": 0.5, "recovery": 2.0})
    s_range: tuple = (0.1, 2.0)
    window: int = 4
    cooldown: int = 2
    E_reduce: float = 0.93
    E_best_reduce: float = 1.07
    trend: float = 1.07
    eps_V: float = 0.07
    sigma_p_th: float = 0.0025
    sigma_r_th: float = 0.025
    E_rebound: float = 1.12
    rebound_iters: int = 2
    omega_C: tuple = (0.55, 0.25, 0.20)  # E, sigma, V
    eta_dec: float = 0.8
    eta_rec: float = 1.5


def axial(v, axis):
    """(lateral, lateral, axial, ...) -> the geometry's axes: swap entries 2 and axis (and 5 and 3 + axis)."""
    v = np.array(v, float)
    for a, b in ((2, axis), (5, 3 + axis)):
        if len(v) > b:
            v[[a, b]] = v[[b, a]]
    return v


class Reference:
    """The reference manifold M_h (N_r, 4, 4), hole frame, m: features, kd-tree, local covariances (eq. 6)."""

    def __init__(self, poses, cfg=Config(), axis=2, isotropic=False):
        self.T = np.asarray(poses, float)
        self.Tinv = se3_inv(self.T)
        self.axis = axis
        self.S = np.array([1, 1, 1, cfg.s_r, cfg.s_r, cfg.s_r])
        self.g = se3_log(self.T) * self.S
        self.tree = cKDTree(self.g)
        _, nb = self.tree.query(self.g, k=cfg.K)
        z = se3_log(self.Tinv[:, None] @ self.T[nb]) * self.S  # (N_r, K, 6)
        zc = z - z.mean(1, keepdims=True)
        self.Sigma = np.einsum("nka,nkb->nab", zc, zc) / (cfg.K - 1) + cfg.eps_sigma * np.eye(6)
        if isotropic:
            c = max(np.median(np.trace(self.Sigma, axis1=1, axis2=2)) / 6, EPS)
            self.Sigma = np.broadcast_to(c * np.eye(6), self.Sigma.shape).copy()
        ev, V = np.linalg.eigh(self.Sigma)
        self.n = V[:, :, 0]
        self.Sinv_cov = np.linalg.inv(self.Sigma)
        self.nSn = np.einsum("na,nab,nb->n", self.n, self.Sigma, self.n)

    def match(self, A):
        """Nearest reference samples (eq. 7) of hole-frame poses A (..., 4, 4) and the scaled residuals (eq. 8)."""
        shp = A.shape[:-2]
        A = A.reshape(-1, 4, 4)
        _, c = self.tree.query(se3_log(A) * self.S)
        r = se3_log(self.Tinv[c] @ A) * self.S
        return c.reshape(shp), r.reshape(shp + (6,))

    def distances(self, c, r):
        dM = np.sqrt(np.einsum("...a,...ab,...b->...", r, self.Sinv_cov[c], r))
        dN = np.abs(np.einsum("...a,...a->...", self.n[c], r)) / np.sqrt(self.nSn[c])
        return dM, dN


def lie_mean(X, w, S, Q_max=30, eps=1e-9):
    """Weighted Lie-group mean (eq. 17), from the heaviest particle, in the scaled tangent space."""
    M = X[np.argmax(w)]
    for _ in range(Q_max):
        y = np.einsum("i,ia->a", w, se3_log(se3_inv(M) @ X) * S)
        if np.linalg.norm(y) <= eps:
            break
        M = M @ se3_exp(y / S)
    return M


def particle_stats(X, w, S, cfg):
    """(mean, unscaled deviations xi (N, 6), covariance C (6, 6), sigma_p m, sigma_r rad, ESS) (eqs. 11, 12)."""
    M = lie_mean(X, w, S, cfg.Q_max, cfg.eps_K)
    xi = se3_log(se3_inv(M) @ X)
    d = xi - w @ xi
    C = np.einsum("i,ia,ib->ab", w, d, d)
    return M, xi, C, math.sqrt(np.trace(C[:3, :3]) / 3), math.sqrt(np.trace(C[3:, 3:]) / 3), 1 / np.sum(w ** 2)


def radical_inverse(i, base):
    out, f = np.zeros(len(i)), 1.0 / base
    i = i.copy()
    while np.any(i > 0):
        out += f * (i % base)
        i //= base
        f /= base
    return out


def lowdisc_normals(n):
    """Centred, whitened, antithetically paired 6-D Hammersley normals (n, 6)."""
    m = (n + 1) // 2
    i = np.arange(m)
    u = np.stack([(i + 0.5) / m] + [radical_inverse(i + 1, b) for b in (2, 3, 5, 7, 11)], 1)
    z = norm.ppf(np.clip(u, 1e-9, 1 - 1e-9))
    q = np.concatenate([z, -z])[:n]
    q -= q.mean(0)
    ev, V = np.linalg.eigh(np.cov(q.T, bias=True))
    return q @ V @ np.diag(ev ** -0.5) @ V.T


def systematic(w, n, start=None):
    """Ancestor indices: systematic resampling from start (default the midpoint 1 / 2n)."""
    u = (np.arange(n) + (0.5 if start is None else start * n)) / n
    return np.minimum(np.searchsorted(np.cumsum(w), u), len(w) - 1)


class CIAMR:
    def __init__(self, ref, cfg=Config()):
        self.ref, self.cfg = ref, cfg
        S = ref.S
        self.S = S
        smin = axial(cfg.sigma_min, ref.axis) * S
        smax = smin * cfg.sigma_max_factor
        self.Sigma_fix = np.diag(smin ** 2)
        self.lam = (np.min(smin ** 2), np.max(smax ** 2))

    def regcov(self, A):
        """RegCov (eq. 34)."""
        ev, Q = np.linalg.eigh((A + A.T) / 2)
        cfg = self.cfg
        return cfg.beta * Q @ np.diag(np.clip(ev, *self.lam)) @ Q.T + (1 - cfg.beta) * self.Sigma_fix

    def curvature(self, M, Z, sub=None):
        """sum_k J_k^T Sigma_j^-1 J_k (eqs. 19, 20) over the observations sub (default all) at the mean M with
        correspondences fixed there, scaled twist coordinates."""
        ref, S = self.ref, self.S
        A = se3_inv(M) @ Z
        c, _ = ref.match(A)
        e = se3_log(ref.Tinv[c] @ A)
        J = -np.diag(S) @ np.linalg.solve(se3_jl(e), adjoint(ref.Tinv[c])) @ np.diag(1 / S)
        sub = np.arange(len(Z)) if sub is None else sub
        return np.einsum("kba,kbc,kcd->ad", J[sub], ref.Sinv_cov[c[sub]], J[sub])

    def info_cov(self, M, Z, rng):
        """Sigma_info (eqs. 19, 20, 35, 36) at the mean M with correspondences fixed there; also H."""
        cfg = self.cfg
        sub = rng.choice(len(Z), min(len(Z), cfg.N_I_max), replace=False)
        H = self.curvature(M, Z, sub) / len(sub)
        info = H + cfg.lambda_I * np.linalg.inv(self.Sigma_fix)
        return self.regcov(np.linalg.inv(info)), H

    def run(self, Z, X0, prior_sd, rng, trace=False, uq=False):
        """Estimate the hole pose from online contact poses Z (N_z, 4, 4) with the prior X0 Exp(N(0, diag sd^2))
        (sd (6,): m, rad). Returns (estimate, info dict). uq adds the final particles X, weights w, their
        covariance C (twist at the estimate, m and rad), the curvature H_sum over all observations at the
        estimate (scaled) and the last Sigma_info (scaled); it draws no random numbers, so the estimate is
        unchanged."""
        cfg, ref, S = self.cfg, self.ref, self.S
        v = cfg.variant
        N0 = cfg.N0
        X = X0 @ se3_exp(rng.standard_normal((N0, 6)) * prior_sd)
        w = np.full(N0, 1 / N0)
        resampled = True
        E0, E_best, window, last_change, rebound = None, np.inf, [], -10 ** 9, 0
        hist = dict(N=[], E=[], alpha=[], tau=[], ess=[], event=[], est=[])
        for t in range(cfg.T):
            Nt = len(X)
            w_pre = np.full(Nt, 1 / Nt) if resampled else w
            _, _, _, sp, sr, ess_pre = particle_stats(X, w_pre, S, cfg)
            kappa = 1 / (1 + sp / cfg.sigma_p_ref + sr / cfg.sigma_r_ref)
            eta = ess_pre / Nt
            c, r = ref.match(se3_inv(X)[:, None] @ Z[None])
            dM, dN = ref.distances(c, r)
            mM, mN = np.median(dM), np.median(dN)
            gamma = np.clip(mM / max(mM + mN, cfg.eps_d), 0, 1)
            if v == "fixed-likelihood":
                alpha, tau = 0.5, 1.0
            else:
                a0, a1 = cfg.alpha
                wk, wg, we = cfg.omega
                alpha = float(np.clip(a0 + (a1 - a0) * (wk * (1 - kappa) + wg * gamma + we * (1 - eta)), a0, a1))
                alpha = 1.0 if v == "isotropic" else alpha
                t0, t1 = cfg.tau
                tau = float(np.clip(t0 + (t1 - t0) / 2 * (1 - eta + math.tanh(mM / cfg.c_M)), t0, t1))
            e = alpha * dM + (1 - alpha) * dN
            E = np.sum((e / cfg.sigma_l) ** 2, 1)
            L = np.exp(-(E - E.min()) / (2 * tau))
            w = L / L.sum()
            M, xi, C, sp, sr, ess = particle_stats(X, w, S, cfg)
            Et = float(w @ np.sqrt(np.mean(e ** 2, 1)))
            E0 = Et if E0 is None else E0
            E_best = min(E_best, Et)
            window = (window + [Et])[-cfg.window:]
            rebound = rebound + 1 if Et > cfg.E_rebound * E_best else 0
            target, event = Nt, None
            if v != "no-budget":
                cool = t - last_change >= cfg.cooldown
                if Nt < N0 and rebound >= cfg.rebound_iters and cool:
                    target, event = min(N0, math.ceil(cfg.eta_rec * Nt)), "recovery"
                elif (Nt > cfg.N_min and len(window) == cfg.window and cool and Et <= cfg.E_reduce * E0
                      and Et <= cfg.E_best_reduce * E_best
                      and np.mean(window[2:]) <= cfg.trend * np.mean(window[:2])
                      and np.std(window) / np.mean(window) <= cfg.eps_V
                      and sp <= cfg.sigma_p_th and sr <= cfg.sigma_r_th):
                    cE = np.clip(1 - Et / E0, 0, 1)
                    cs = 1 / (1 + sp / cfg.sigma_p_th + sr / cfg.sigma_r_th)
                    cV = np.clip(1 - (np.std(window) / np.mean(window)) / cfg.eps_V, 0, 1)
                    Ct = cfg.omega_C[0] * cE + cfg.omega_C[1] * cs + cfg.omega_C[2] * cV
                    target = max(cfg.N_min, min(math.ceil(N0 - Ct * (N0 - cfg.N_min)), math.ceil(cfg.eta_dec * Nt)))
                    event = "reduction" if target != Nt else None
                if event is not None:
                    last_change, window, rebound = t, [], 0
            for k, val in (("N", Nt), ("E", Et), ("alpha", alpha), ("tau", tau), ("ess", ess), ("event", event)):
                hist[k].append(val)
            if trace:
                hist["est"].append(M)
            resampled = target != Nt or ess < cfg.ess_frac * Nt
            if resampled and t < cfg.T - 1:
                s = float(np.clip(cfg.s_event[event or "ordinary"], *cfg.s_range))
                if v == "posterior":
                    Sigma_info = self.regcov(np.diag(S) @ C @ np.diag(S))
                else:
                    Sigma_info, _ = self.info_cov(M, Z, rng)
                ev, V = np.linalg.eigh(s ** 2 * Sigma_info)
                Lt = V @ np.diag(np.sqrt(np.maximum(ev, 0))) @ V.T
                if v == "random":
                    anc = systematic(w, target, start=rng.uniform(0, 1 / target))
                    q = rng.standard_normal((target, 6))
                else:
                    anc = systematic(w, target)
                    q = lowdisc_normals(target)
                y = math.sqrt(1 - cfg.h_LW ** 2) * (xi[anc] * S) + cfg.h_LW * q @ Lt.T
                X = M @ se3_exp(y / S)
        hist["evals"] = int(np.sum(hist["N"]))
        hist["S_N"] = 100 * (1 - hist["evals"] / (cfg.T * N0))
        if uq:
            H = self.curvature(M, Z)
            Sigma_info = self.regcov(np.linalg.inv(H / len(Z) + cfg.lambda_I * np.linalg.inv(self.Sigma_fix)))
            hist.update(X=X, w=w, C=C, H_sum=H, Sigma_info=Sigma_info)
        return M, hist


def make(ref_poses, variant="full", axis=2, **kw):
    cfg = replace(Config(), variant=variant, **kw)
    return CIAMR(Reference(ref_poses, cfg, axis, isotropic=variant == "isotropic"), cfg)

#!/usr/bin/env python3
"""The comparison methods of T-ASE-2026-5673 (Section IV-B), as the paper describes them, on the interface of
ciamr.py (reference poses (N_r, 4, 4) hole frame, online poses Z (N_z, 4, 4) trial frame, m; estimate the hole pose X
with X^-1 Z on the reference):

  se3_icp      nearest-neighbour matching and Kabsch updates on the 3-D positions of the pose samples, from X0
  particle_filter  bootstrap SIR: each iteration processes the 80 observations in turn, each a fixed SE(3) random
               walk (0.25 mm, 0.25 deg per component) and a nearest-neighbour Gaussian likelihood (sigma 1 mm) on
               the distance sqrt(|dt|^2 + s_r^2 |dR|_F^2) (translation and scaled chordal rotation), systematic
               resampling when ESS < 0.5 N; 250 particles, 30 iterations; the estimate the weighted Lie-group mean
  negi_sp2p    Negi et al. (CASE 2025), Algorithm 1's structure: 6-D nearest neighbours in pose coordinates (mm,
               ZYX Euler deg, as the cicp package), symmetric normal residuals with both manifolds' normals the
               least-variance directions of local covariances (k = 10), bounded least-squares updates in joint SE(3)
               coordinates with the correspondences fixed, 6 Gaussian restarts from the prior, the lowest residual
               kept
"""

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ciamr import lie_mean, se3_exp, se3_inv, systematic

S_R = 0.02


def se3_icp(ref, Z, X0, iters=50, tol=1e-10):
    P = ref[:, :3, 3]
    tree = cKDTree(P)
    M = se3_inv(X0)  # hole-from-trial
    q = Z[:, :3, 3]
    for _ in range(iters):
        a = q @ M[:3, :3].T + M[:3, 3]
        p = P[tree.query(a)[1]]
        am, pm = a.mean(0), p.mean(0)
        U, _, Vt = np.linalg.svd((a - am).T @ (p - pm))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        dT = np.eye(4)
        dT[:3, :3] = Vt.T @ D @ U.T
        dT[:3, 3] = pm - dT[:3, :3] @ am
        M = dT @ M
        if np.linalg.norm(dT[:3, 3]) < tol and np.linalg.norm(dT[:3, :3] - np.eye(3)) < tol:
            break
    return se3_inv(M), {}


def _features(A):
    return np.concatenate([A[..., :3, 3], S_R * A[..., :3, :3].reshape(A.shape[:-2] + (9,))], -1)


def particle_filter(ref, Z, X0, prior_sd, rng, N=250, T=30, sigma=1e-3, walk=(2.5e-4, math.radians(0.25)),
                    ess_frac=0.5, uq=False):
    tree = cKDTree(_features(ref))
    X = X0 @ se3_exp(rng.standard_normal((N, 6)) * prior_sd)
    sd = np.r_[[walk[0]] * 3, [walk[1]] * 3]
    logw = np.zeros(N)
    resamples = 0
    for _ in range(T):
        for k in range(len(Z)):
            X = X @ se3_exp(rng.standard_normal((N, 6)) * sd)
            d, _ = tree.query(_features(se3_inv(X) @ Z[k]))
            logw -= d ** 2 / (2 * sigma ** 2)
            w = np.exp(logw - logw.max())
            w /= w.sum()
            if 1 / np.sum(w ** 2) < ess_frac * N:
                X = X[systematic(w, N, start=rng.uniform(0, 1 / N))]
                logw[:] = 0
                resamples += 1
    w = np.exp(logw - logw.max())
    w /= w.sum()
    M = lie_mean(X, w, np.array([1, 1, 1, S_R, S_R, S_R]))
    return M, {"resamples": resamples, **({"X": X, "w": w} if uq else {})}


UNIT = np.array([1e-3] * 3 + [math.radians(1)] * 3)  # (mm, deg) -> (m, rad)


def coords(A):
    """Pose coordinates (..., 6): mm and ZYX Euler deg (the cicp package's xyzabc)."""
    shp = A.shape[:-2]
    A = A.reshape(-1, 4, 4)
    e = Rotation.from_matrix(A[:, :3, :3]).as_euler("ZYX", degrees=True)
    return np.concatenate([A[:, :3, 3] * 1e3, e], 1).reshape(shp + (6,))


def normals(x, nb):
    """Least-variance directions (n, 6) of each point's neighbours x[nb] (n, k)."""
    y = x[nb] - x[nb].mean(1, keepdims=True)
    return np.linalg.eigh(np.einsum("nka,nkb->nab", y, y))[1][:, :, 0]


def negi_sp2p(ref, Z, X0, prior_sd, rng, restarts=6, iters=50, step=1.0, k=10, tol=1e-6, uq=False):
    """uq adds JtJ, the Gauss-Newton information (6, 6) of the kept solution's right twist (m, rad): J^T J / s^2,
    s^2 the residual variance, J the residuals' central-difference Jacobian with the correspondences and normals
    fixed (singular about a turned part's axis, so the caller adds a prior before inverting)."""
    rc = coords(ref)
    tree = cKDTree(rc)
    rn = normals(rc, tree.query(rc, k=k + 1)[1][:, 1:])
    zc = coords(Z)
    onb = cKDTree(zc).query(zc, k=k + 1)[1][:, 1:]
    best, best_cost = None, np.inf
    for _ in range(restarts):
        X = X0 @ se3_exp(rng.standard_normal(6) * prior_sd)
        for _ in range(iters):
            a = coords(se3_inv(X) @ Z)
            c = tree.query(a)[1]
            m, nq, npn = rc[c], rn[c], normals(a, onb)

            def res(d, X=X, m=m, nq=nq, npn=npn):
                v = coords(se3_inv(X @ se3_exp(d * UNIT)) @ Z) - m
                return np.r_[np.sum(nq * v, 1), np.sum(npn * v, 1)]

            d = least_squares(res, np.zeros(6), bounds=(-step, step)).x
            X = X @ se3_exp(d * UNIT)
            if np.linalg.norm(d) < tol:
                break
        a = coords(se3_inv(X) @ Z)
        c = tree.query(a)[1]
        v = a - rc[c]
        cost = np.mean(np.r_[np.sum(rn[c] * v, 1), np.sum(normals(a, onb) * v, 1)] ** 2)
        if cost < best_cost:
            best, best_cost = X, cost
    info = {"cost": best_cost}
    if uq:
        a = coords(se3_inv(best) @ Z)
        c = tree.query(a)[1]
        m, nq, npn = rc[c], rn[c], normals(a, onb)

        def res(d):
            v = coords(se3_inv(best @ se3_exp(d * UNIT)) @ Z) - m
            return np.r_[np.sum(nq * v, 1), np.sum(npn * v, 1)]

        h = 1e-3
        J = np.stack([(res(h * e) - res(-h * e)) / (2 * h) for e in np.eye(6)], 1)
        r = res(np.zeros(6))
        s2 = r @ r / (len(r) - 6)
        info["JtJ"] = np.diag(1 / UNIT) @ (J.T @ J / s2) @ np.diag(1 / UNIT)  # information, (m, rad)
    return best, info

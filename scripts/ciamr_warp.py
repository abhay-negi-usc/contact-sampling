#!/usr/bin/env python3
"""CIAMR's registration objective (ciamr.py, eqs. 5-10) as a Warp kernel, for exhaustive search over hole-pose
hypotheses: the fused residuals e_k = alpha d_M + (1 - alpha) d_N of the online poses Z_k at hypotheses X = Exp(xi),
with the exact nearest reference sample (brute force over the features g_j: the kd-tree's answer), and the cost
J = sum_k e_k^2. Conventions as ciamr.py (m, rad, twists [rho, phi]); float32 on the GPU, small-angle series below
0.1 rad.

    obj = Objective(ciamr.Reference(...), alpha=0.55)
    J = obj.cost(xi, Z)          # torch (P,), xi (P, 6) twists of X in the trial frame, Z (K, 4, 4) online poses
"""

import numpy as np
import torch
import warp as wp

wp.init()
SMALL = wp.constant(0.1)


@wp.func
def _skew(v: wp.vec3):
    return wp.mat33(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0)


@wp.func
def _so3_exp(phi: wp.vec3):
    th = wp.length(phi)
    t2 = th * th
    a = 1.0 - t2 / 6.0 + t2 * t2 / 120.0
    b = 0.5 - t2 / 24.0 + t2 * t2 / 720.0
    if th >= SMALL:
        a = wp.sin(th) / th
        b = (1.0 - wp.cos(th)) / t2
    K = _skew(phi)
    return wp.identity(3, float) + a * K + b * (K * K)


@wp.func
def _jl(phi: wp.vec3):
    th = wp.length(phi)
    t2 = th * th
    b = 0.5 - t2 / 24.0 + t2 * t2 / 720.0
    c = 1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0
    if th >= SMALL:
        b = (1.0 - wp.cos(th)) / t2
        c = (th - wp.sin(th)) / (t2 * th)
    K = _skew(phi)
    return wp.identity(3, float) + b * K + c * (K * K)


@wp.func
def _jl_inv(phi: wp.vec3):
    th = wp.length(phi)
    t2 = th * th
    d = 1.0 / 12.0 + t2 / 720.0 + t2 * t2 / 30240.0
    if th >= SMALL:
        d = 1.0 / t2 - (1.0 + wp.cos(th)) / (2.0 * th * wp.sin(th))
    K = _skew(phi)
    return wp.identity(3, float) - 0.5 * K + d * (K * K)


@wp.func
def _so3_log(R: wp.mat33):
    w = wp.vec3(R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1])
    s = 0.5 * wp.length(w)
    c = 0.5 * (R[0, 0] + R[1, 1] + R[2, 2] - 1.0)
    th = wp.atan2(s, c)
    t2 = th * th
    f = 0.5 + t2 / 12.0 + 7.0 * t2 * t2 / 720.0
    if th >= SMALL:
        f = th / (2.0 * s)
    return f * w


@wp.kernel
def _residuals(xi: wp.array2d(dtype=float), ZR: wp.array(dtype=wp.mat33), Zt: wp.array(dtype=wp.vec3),
               gt: wp.array(dtype=wp.vec3), gr: wp.array(dtype=wp.vec3), TiR: wp.array(dtype=wp.mat33),
               Tit: wp.array(dtype=wp.vec3), Sinv: wp.array(dtype=wp.spatial_matrix),
               nrm: wp.array(dtype=wp.spatial_vector), nSn: wp.array(dtype=float), s_r: float, alpha: float,
               out: wp.array2d(dtype=float)):
    p, k = wp.tid()
    rho = wp.vec3(xi[p, 0], xi[p, 1], xi[p, 2])
    phi = wp.vec3(xi[p, 3], xi[p, 4], xi[p, 5])
    RT = wp.transpose(_so3_exp(phi))
    RA = RT * ZR[k]  # A = X^-1 Z_k
    tA = RT * (Zt[k] - _jl(phi) * rho)
    pa = _so3_log(RA)
    ga = _jl_inv(pa) * tA
    gb = s_r * pa
    best = float(1.0e30)
    bj = int(0)
    for j in range(gt.shape[0]):
        u = ga - gt[j]
        v = gb - gr[j]
        d = wp.dot(u, u) + wp.dot(v, v)
        if d < best:
            best = d
            bj = j
    R2 = TiR[bj] * RA
    p2 = _so3_log(R2)
    r2 = _jl_inv(p2) * (TiR[bj] * tA + Tit[bj])
    r = wp.spatial_vector(r2[0], r2[1], r2[2], s_r * p2[0], s_r * p2[1], s_r * p2[2])
    dM = wp.sqrt(wp.max(wp.dot(r, Sinv[bj] * r), 0.0))
    dN = wp.abs(wp.dot(nrm[bj], r)) / wp.sqrt(nSn[bj])
    out[p, k] = alpha * dM + (1.0 - alpha) * dN


class Objective:
    """J(xi) of online poses Z against a ciamr.Reference with the fusion weight alpha (1: d_M only)."""

    def __init__(self, ref, alpha=0.55, device="cuda:0"):
        self.dev, self.tdev = device, torch.device("cuda")
        self.alpha, self.s_r = float(alpha), float(ref.S[3])
        f = lambda x, dt: wp.array(np.ascontiguousarray(x, np.float32), dtype=dt, device=device)
        self.consts = [f(ref.g[:, :3], wp.vec3), f(ref.g[:, 3:], wp.vec3), f(ref.Tinv[:, :3, :3], wp.mat33),
                       f(ref.Tinv[:, :3, 3], wp.vec3), f(ref.Sinv_cov, wp.spatial_matrix), f(ref.n, wp.spatial_vector),
                       f(ref.nSn, float)]

    def _z(self, Z):
        Z = np.asarray(Z, np.float32)
        return (wp.array(np.ascontiguousarray(Z[:, :3, :3]), dtype=wp.mat33, device=self.dev),
                wp.array(np.ascontiguousarray(Z[:, :3, 3]), dtype=wp.vec3, device=self.dev))

    def residuals(self, xi, Z):
        """e (P, K) torch."""
        xi = torch.as_tensor(xi, dtype=torch.float32, device=self.tdev).contiguous()
        out = torch.empty(len(xi), len(Z), dtype=torch.float32, device=self.tdev)
        if len(xi):
            wp.launch(_residuals, dim=(len(xi), len(Z)), inputs=[wp.from_torch(xi), *self._z(Z), *self.consts,
                                                                 self.s_r, self.alpha, wp.from_torch(out)],
                      device=self.dev, stream=wp.stream_from_torch(torch.cuda.current_stream()))
        return out

    def cost(self, xi, Z, chunk=2 ** 26):
        """J (P,) torch."""
        xi = torch.as_tensor(xi, dtype=torch.float32, device=self.tdev)
        per = max(1, chunk // len(Z))
        return torch.cat([self.residuals(xi[a:a + per], Z).square().sum(1) for a in range(0, len(xi), per)]) \
            if len(xi) else torch.empty(0, device=self.tdev)

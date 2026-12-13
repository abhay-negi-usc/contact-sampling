#!/usr/bin/env python3
"""Contact splats: the contact manifold in 6-D pose space as oriented local patches, one per sampled contact, blended
into a signed-distance field, for localization against sampled contacts without the CAD.

Chart: CIAMR's g = S Log(T) (ciamr.py, s_r 20 mm/rad), in mm-eq. Splat j, from its K nearest reference contacts:
- centre mu_j = g_j, the contact itself (on the manifold);
- frame E_j (rows: normal n_j, then 5 tangents) from the neighbours' PCA. n_j points to the free side, by the
  neighbours' approach (each contact's pose one march step back along its guarded move is free);
- patch: flat (order 1), or quadric (order 2): normal offset h(t) = b.t + t.H.t / 2, fitted to the neighbours.
  Its signed distance is f_j = (y_0 - h(t)) / sqrt(1 + |grad h|^2), with y = E_j (g - mu_j) and t = y_1..5;
- window: w_j = exp(-q_j / 2), q_j = sum_a (y_a / (c s_a))^2, s_a the neighbours' tangential SDs. The normal
  bandwidth is c times their median.
Field: f(g) = sum_j w_j f_j / sum_j w_j (a partition of unity: sliding along the surface is free inside the map).
Beyond every window (q > Q_CUT), the nearest splat's f_j.

    m = build(T_ref, start, twist, travel, K=32, order=2, c=1.0)       # dict of arrays
    F = SplatField(m)
    f = F.residuals(xi, Z)        # torch (P, K) mm-eq, X = Exp(xi) (trial frame), Z (K, 4, 4) online poses (m)

CLI: held-out fidelity over a grid of K, order and c (contacts from splat_contacts.py):
    python scripts/splat_map.py --geometry hook --contacts /media/rp/Elements1/abhay_ws/contact-sampling/splat
"""

import argparse
import itertools
import math

import numpy as np
import torch
import warp as wp
from scipy.spatial import cKDTree

import ciamr as C
from ciamr_warp import _jl, _jl_inv, _so3_exp, _so3_log

S_R = C.Config().s_r
S6 = np.r_[[1.0] * 3, [S_R] * 3] * 1e3  # twist (m, rad) -> mm-eq
Q_CUT = wp.constant(50.0)
BACK = 0.05  # mm-eq: one march step back along the guarded move


def features(T):
    """g (..., 6) mm-eq of poses T (..., 4, 4) m."""
    return C.se3_log(T) * S6


def poses(g):
    """Inverse of features."""
    return C.se3_exp(g / S6)


def free_side(start, twist, travel):
    """The pose one march step back along each guarded move (m): free."""
    T = start @ C.se3_exp((travel - BACK)[:, None] * twist)
    T[:, :3, 3] *= 1e-3
    return T


def build(T, start, twist, travel, K=32, order=2, c=1.0, ridge=1e-3, normals=None, sheet_p=4, chunk=8192):
    """The splat map of reference contacts T (N, 4, 4) m with their moves (start mm, twist, travel). normals (N, 6):
    measured contact normals in g (an F/T sensor's frictionless wrench direction), else PCA's. With normals, the
    quadric is fitted to the neighbours' heights and normal slopes (Hermite data), each neighbour weighted by
    cos^sheet_p of its normal to the splat's (a neighbour on another sheet counts little)."""
    g = features(T)
    a = features(free_side(start, twist, travel)) - g
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    _, nb_all = cKDTree(g).query(g, K)
    if normals is not None:
        normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    parts = [_fit(g, a, nb_all[i:i + chunk], np.arange(i, min(i + chunk, len(g))), K, order, ridge, normals, sheet_p)
             for i in range(0, len(g), chunk)]
    E, s, b, H, agree = [np.concatenate(x) for x in zip(*parts)]
    isc = np.zeros((len(g), 6))
    isc[:, 1:] = 1 / (c * s)
    isc[:, 0] = 1 / (c * np.median(s, 1))
    return dict(mu=g, E=E, isc=isc, b=b, H=H, agree=agree, K=K, order=order, c=c)


def _fit(g, a, nb, idx, K, order, ridge, normals, sheet_p):
    """build's per-splat fit for splats idx with neighbours nb: E, s, b, H, agree."""
    G = g[nb]  # (n, K, 6)
    gi = g[idx]
    D = G - G.mean(1, keepdims=True)
    if normals is None:
        w, V = np.linalg.eigh(np.einsum("nka,nkb->nab", D, D) / K)
        n = V[:, :, 0]
        vote = np.einsum("nka,na->nk", a[nb], n)
        n *= np.where(vote.sum(1) < 0, -1.0, 1.0)[:, None]
        tang, wt = V[:, :, 1:], w[:, 1:]
    else:
        n = normals[idx]
        Dt = D - np.einsum("nka,na->nk", D, n)[:, :, None] * n[:, None]
        w, V = np.linalg.eigh(np.einsum("nka,nkb->nab", Dt, Dt) / K)
        tang, wt = V[:, :, 1:], w[:, 1:]  # the smallest eigenvector is n itself
    agree = np.mean(np.einsum("nka,na->nk", a[nb], n) > 0, 1)
    E = np.concatenate([n[:, None], np.swapaxes(tang, 1, 2)], 1)  # (N, 6, 6) rows
    s = np.sqrt(np.maximum(wt, 1e-12))  # tangential SDs
    Y = np.einsum("nab,nkb->nka", E, G - gi[:, None])
    b, H = np.zeros((len(idx), 6)), np.zeros((len(idx), 6, 6))
    if order == 2:
        t = Y[:, :, 1:]
        iu = np.triu_indices(5)
        f = np.where(iu[0] == iu[1], 0.5, 1.0)
        quad = t[:, :, iu[0]] * t[:, :, iu[1]] * f
        # d quad / d t_a: f (delta(a, i) t_j + delta(a, j) t_i)
        dq = np.zeros(t.shape + (len(f),))
        for q, (i, j) in enumerate(zip(*iu)):
            dq[:, :, i, q] += f[q] * t[:, :, j]
            dq[:, :, j, q] += f[q] * t[:, :, i]
        if normals is None:
            A = np.concatenate([t, quad], 2)[:, :, None]  # (N, K, 1, 20): heights only
            y = Y[:, :, :1]
            wgt = np.ones(y.shape)
        else:
            nu = np.einsum("nab,nkb->nka", E, normals[nb])  # neighbours' normals in the splat's frame
            slope = -nu[:, :, 1:] / np.maximum(nu[:, :, :1], 1e-3)
            A = np.concatenate([quad[:, :, None], dq], 2)  # (N, K, 6, 15): height, then 5 slopes; b = 0
            y = np.concatenate([Y[:, :, :1], slope], 2)
            wgt = np.repeat(np.clip(nu[:, :, :1], 0, 1) ** sheet_p, 6, 2)
        A, y, wgt = A.reshape(len(idx), -1, A.shape[-1]), y.reshape(len(idx), -1), wgt.reshape(len(idx), -1)
        scale = np.sqrt(np.mean(A ** 2, 1, keepdims=True)) + 1e-12
        As = A / scale
        M = np.einsum("nkp,nk,nkq->npq", As, wgt, As) + ridge * K * np.eye(A.shape[2])
        coef = np.linalg.solve(M, np.einsum("nkp,nk,nk->np", As, wgt, y)[..., None])[..., 0] / scale[:, 0]
        if normals is None:
            b[:, 1:], coef = coef[:, :5], coef[:, 5:]
        Hq = np.zeros((len(idx), 5, 5))
        Hq[:, iu[0], iu[1]] = coef
        Hq = Hq + np.swapaxes(Hq, 1, 2) - np.einsum("nii->ni", Hq)[:, :, None] * np.eye(5)
        H[:, 1:, 1:] = Hq
    return E, s, b, H, agree


@wp.func
def _feature(xi: wp.spatial_vector, ZR: wp.mat33, Zt: wp.vec3, s_r: float):
    """g (mm-eq) of A = Exp(xi)^-1 Z."""
    rho = wp.vec3(xi[0], xi[1], xi[2])
    phi = wp.vec3(xi[3], xi[4], xi[5])
    RT = wp.transpose(_so3_exp(phi))
    RA = RT * ZR
    tA = RT * (Zt - _jl(phi) * rho)
    pa = _so3_log(RA)
    ga = _jl_inv(pa) * tA
    return wp.spatial_vector(1e3 * ga[0], 1e3 * ga[1], 1e3 * ga[2], 1e3 * s_r * pa[0], 1e3 * s_r * pa[1],
                             1e3 * s_r * pa[2])


@wp.func
def _patch(y: wp.spatial_vector, b: wp.spatial_vector, H: wp.spatial_matrix):
    t = wp.spatial_vector(0.0, y[1], y[2], y[3], y[4], y[5])
    Ht = H * t
    h = wp.dot(b, t) + 0.5 * wp.dot(t, Ht)
    gr = b + Ht
    return (y[0] - h) / wp.sqrt(1.0 + wp.dot(gr, gr))


@wp.kernel
def _field(xi: wp.array(dtype=wp.spatial_vector), ZR: wp.array(dtype=wp.mat33), Zt: wp.array(dtype=wp.vec3),
           mu: wp.array(dtype=wp.spatial_vector), E: wp.array(dtype=wp.spatial_matrix),
           isc: wp.array(dtype=wp.spatial_vector), b: wp.array(dtype=wp.spatial_vector),
           H: wp.array(dtype=wp.spatial_matrix), s_r: float, out: wp.array2d(dtype=float),
           qout: wp.array2d(dtype=float)):
    p, k = wp.tid()
    g = _feature(xi[p], ZR[k], Zt[k], s_r)
    m = float(-1.0e30)
    sw = float(0.0)
    swf = float(0.0)
    qbest = float(1.0e30)
    fbest = float(0.0)
    for j in range(mu.shape[0]):
        y = E[j] * (g - mu[j])
        sc = isc[j]
        q = float(0.0)
        for a in range(6):
            v = y[a] * sc[a]
            q += v * v
        if q < Q_CUT or q < qbest:
            fj = _patch(y, b[j], H[j])
            if q < qbest:
                qbest = q
                fbest = fj
            if q < Q_CUT:
                lw = -0.5 * q
                if lw > m:
                    r = wp.exp(m - lw)
                    sw = sw * r
                    swf = swf * r
                    m = lw
                e = wp.exp(lw - m)
                sw += e
                swf += e * fj
    if sw > 0.0:
        out[p, k] = swf / sw
    else:
        out[p, k] = fbest
    qout[p, k] = qbest


class SplatField:
    def __init__(self, m, device="cuda:0"):
        self.dev, self.tdev = device, torch.device("cuda")
        f = lambda x, dt: wp.array(np.ascontiguousarray(x, np.float32), dtype=dt, device=device)
        self.consts = [f(m["mu"], wp.spatial_vector), f(m["E"], wp.spatial_matrix), f(m["isc"], wp.spatial_vector),
                       f(m["b"], wp.spatial_vector), f(m["H"], wp.spatial_matrix)]
        self.q = None

    def residuals(self, xi, Z, chunk=2 ** 22):
        """Signed distances f (P, K) mm-eq, torch; the nearest window's q in self.q."""
        xi = torch.as_tensor(np.asarray(torch.as_tensor(xi).detach().cpu(), np.float32), device=self.tdev)
        Z = np.asarray(Z, np.float32)
        ZR = wp.array(np.ascontiguousarray(Z[:, :3, :3]), dtype=wp.mat33, device=self.dev)
        Zt = wp.array(np.ascontiguousarray(Z[:, :3, 3]), dtype=wp.vec3, device=self.dev)
        out = torch.empty(len(xi), len(Z), dtype=torch.float32, device=self.tdev)
        q = torch.empty_like(out)
        per = max(1, chunk // len(Z))
        for a in range(0, len(xi), per):
            x = xi[a:a + per].contiguous()
            o, qq = out[a:a + per], q[a:a + per]
            wp.launch(_field, dim=(len(x), len(Z)),
                      inputs=[wp.from_torch(x, dtype=wp.spatial_vector), ZR, Zt, *self.consts, S_R,
                              wp.from_torch(o), wp.from_torch(qq)], device=self.dev)
        self.q = q
        return out

    def cost(self, xi, Z):
        return self.residuals(xi, Z).square().sum(1)


def true_normals(geo, g, h=1e-3):
    """Unit gradients (N, 6) of the exact separation in g (mm-eq), pointing to the free side, and their norms."""
    grad = np.zeros_like(g)
    for a in range(6):
        e = np.zeros(6)
        e[a] = h
        vals = []
        for s in (1, -1):
            T = poses(g + s * e)
            T[:, :3, 3] *= 1e3
            vals.append(geo.separation(T))
        grad[:, a] = (vals[0] - vals[1]) / (2 * h)
    nrm = np.linalg.norm(grad, axis=1)
    return grad / nrm[:, None], nrm


def field_at(F, g):
    """f at feature points g (N, 6), the hole at the identity."""
    return F.residuals(np.zeros((1, 6)), poses(g))[0].cpu().numpy().astype(float)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", required=True, choices=["hook", "peg"])
    p.add_argument("--contacts", default="/media/rp/Elements1/abhay_ws/contact-sampling/splat")
    p.add_argument("--set", help="contact file stem (default: the geometry)")
    p.add_argument("--Ks", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--orders", type=int, nargs="+", default=[1, 2])
    p.add_argument("--cs", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--delta", type=float, default=0.1, help="mm-eq along the true normal")
    p.add_argument("--normals", nargs="+", default=["pca", "measured"], choices=["pca", "measured"])
    p.add_argument("--ref", default="ref", help="the contact file's reference key (e.g. a denser set's)")
    p.add_argument("--out")
    args = p.parse_args()
    import ciamr_contacts as CC
    d = np.load(f"{args.contacts}/{args.set or args.geometry}.npz")
    geo = CC.Hook(tuple(eval(d["args"].item())["hook_range"])) if args.geometry == "hook" else CC.Peg()
    gh = features(d["held"])
    n_true, gnorm = true_normals(geo, gh)
    print(f"{args.geometry}: {len(d['ref'])} reference, {len(gh)} held-out contacts; |grad_g sep| median "
          f"{np.median(gnorm):.2f} mm per mm-eq", flush=True)
    gr = features(d[args.ref])
    n_ref = true_normals(geo, gr)[0] if "measured" in args.normals else None
    print(f"reference {args.ref}: {len(gr)} contacts", flush=True)
    print("| normals | K | order | c | orientation agreement | median abs f at contact | median abs(f - delta) | sign right "
          "| normal error deg (median / 90%) |")
    print("|---|---|---|---|---|---|---|---|---|")
    rows = []
    for nm, K, order, c in itertools.product(args.normals, args.Ks, args.orders, args.cs):
        m = build(d[args.ref], d[f"{args.ref}_start"], d[f"{args.ref}_twist"], d[f"{args.ref}_travel"], K, order, c,
                  normals=n_ref if nm == "measured" else None)
        F = SplatField(m)
        f0 = field_at(F, gh)
        fp, fm = field_at(F, gh + args.delta * n_true), field_at(F, gh - args.delta * n_true)
        err = np.r_[np.abs(fp - args.delta), np.abs(fm + args.delta)]
        sign = np.mean(np.r_[fp > 0, fm < 0])
        h = 1e-3
        grad = np.stack([(field_at(F, gh + h * e) - field_at(F, gh - h * e)) / (2 * h) for e in np.eye(6)], 1)
        cosang = np.einsum("na,na->n", grad, n_true) / np.linalg.norm(grad, axis=1)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        row = dict(normals=nm, K=K, order=order, c=c, agree=np.median(m["agree"]), f0=np.median(np.abs(f0)),
                   err=np.median(err), sign=sign, ang=np.median(ang), ang90=np.percentile(ang, 90))
        rows.append(row)
        print(f"| {nm} | {K} | {order} | {c} | {row['agree']:.2f} | {row['f0']:.4f} | {row['err']:.4f} | {sign:.3f} | "
              f"{row['ang']:.1f} / {row['ang90']:.1f} |", flush=True)
    if args.out:
        np.savez(args.out, rows=np.array(rows, dtype=object), args=str(vars(args)))


if __name__ == "__main__":
    main()

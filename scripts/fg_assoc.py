#!/usr/bin/env python3
"""Association-aware factor graphs for contact localization from proprioception and wrench (fg_contact.py's
setting), solved locally over the hole pose X (fg_contact.lm, Jacobians by differences over X). They differ from
fg_contact's graph in how each contact is tied to the model:

  Features   per-feature separations phi_i (no min over features): peg, the tool's edge circles against each hole
             box, the hole's edge circles against each peg box, convex side pairs (peg_probe's terms, split); hook,
             the wire's segments against the eyelet. Their body-frame gradients by central differences.
  Cone       conormal registration: the root t of phi along the measured wrench direction in the noise metric from
             the measured pose (EIV's projection, steered by the data, not the model), in noise SDs; and the
             measured wrench's distance to the cone of the active features' gradients at the root (singles, pairs,
             lambda >= 0): a two-point contact lies on the conormal manifold.
  Lines      the wrench's line of action (tool frame, scale-free) carried to the hole frame must be one of the
             hole's normal lines: where it leaves the hole's material, the hole's SDF gradient a little off the
             surface along the line (at a convex edge that is the line's own direction) equals it; plus the
             Gaussian separation at the measured pose. No tool model in the line factor.
  Labels     EM over contact labels (one feature, or a pair): given a label the constraint is smooth, the wrench is
             the label's gradients with lambda >= 0, the other features must not penetrate (hinge). E-step
             responsibilities at an annealed temperature, M-step a weighted LM over X; without the wrench
             (labels-p) the labels come from the separations alone.
"""

import math

import numpy as np
import torch

import fg_contact as F
from fg_contact import DEV, F64, adjoint, inv, se3_exp, so3_twist_log, steps

F32 = torch.float32
FAR = 1.0e3  # mm: a side pair whose closest points are not interior to both
ACTIVE = 0.1  # mm: features this close at the contact may share the wrench
HJ = (0.01, 2e-4)  # FD steps over X (mm, rad)


# ---------------------------------------------------------------- per-feature separations

class Features:
    def __init__(self, sep, segments=16):
        self.sep, self.geometry = sep, sep.geometry
        self.frame = sep.frame
        if self.geometry == "peg":
            from peg_hole_analytic import HOLE_BOXES, PEG_BOXES
            from peg_probe import HOLE_CIRCLES, HOLE_SIDES, PEG_CIRCLES, PEG_SIDES, N_COARSE
            f = dict(dtype=F32, device=DEV)
            self.hb, self.pb = torch.as_tensor(HOLE_BOXES, **f), torch.as_tensor(PEG_BOXES, **f)
            self.pc, self.hc, self.ps, self.hs = PEG_CIRCLES, HOLE_CIRCLES, PEG_SIDES, HOLE_SIDES
            s = torch.arange(N_COARSE, **f) * (2 * math.pi / N_COARSE)
            self.cs, self.sn, self.nc = torch.cos(s), torch.sin(s), N_COARSE
            hole_box = ["plate", "base", "ring", "tube"]
            peg_box = ["flange", "shoulder", "tip"]
            self.names = ([f"peg-circle{l:g} x {hole_box[b]}" for l, _ in PEG_CIRCLES for b in range(len(HOLE_BOXES))]
                          + [f"hole-circle y{y:g} r{r:g} x {peg_box[b]}" for y, r in HOLE_CIRCLES
                             for b in range(len(PEG_BOXES))]
                          + [f"side l{l0:g} x side y{y0:g}" for l0, _, _ in PEG_SIDES for y0, _, _ in HOLE_SIDES])
            self.chunk = 2 ** 15
        else:
            m = sep.model
            self.line, self.rad = m.line.to(F64), m.radius.to(F64)
            self.seg = torch.tensor_split(torch.arange(len(self.line), device=DEV), segments)
            self.names = [f"hook segment {i}" for i in range(segments)]
            self.chunk = 2 ** 13
        self.n = len(self.names)
        pairs = torch.combinations(torch.arange(self.n, device=DEV), 2)
        self.pairs = pairs

    def __call__(self, T):
        shp = T.shape[:-2]
        T = T.reshape(-1, 4, 4)
        out = torch.empty(len(T), self.n, dtype=F64, device=DEV)
        for a in range(0, len(T), self.chunk):
            out[a:a + self.chunk] = (self._peg if self.geometry == "peg" else self._hook)(T[a:a + self.chunk])
        return out.view(*shp, self.n)

    def grad(self, T, h=F.H1):
        """phi (..., F) and body-frame gradients G (..., F, 6)."""
        hs = steps(h)
        P = se3_exp(torch.cat([torch.diag(hs), -torch.diag(hs)]))
        f = self(torch.cat([T[..., None, :, :], T[..., None, :, :] @ P], -3))  # (..., 13, F)
        return f[..., 0, :], ((f[..., 1:7, :] - f[..., 7:, :]) / (2 * hs[:, None])).transpose(-1, -2)

    def _circle_min(self, fn):
        from peg_probe import _parabola, _refine
        coarse = fn(self.cs, self.sn)
        s = _refine(coarse, self.nc, coarse.argmin(-1))
        return _parabola(fn(torch.cos(s), torch.sin(s)))

    def _peg(self, T):
        from peg_probe import sd_boxes
        Tm = (self.frame @ T).to(F32)
        c, u = Tm[:, :3, 3], Tm[:, :3, 1]
        u = u / u.norm(dim=-1, keepdim=True)
        helper = torch.where(u[:, :1].abs() < 0.9, torch.tensor([1.0, 0, 0], device=DEV),
                             torch.tensor([0, 0, 1.0], device=DEV))
        e1 = helper - (helper * u).sum(-1, keepdim=True) * u
        e1 = e1 / e1.norm(dim=-1, keepdim=True)
        e2 = torch.cross(u, e1, dim=-1)
        terms = []
        for lam, rad in self.pc:
            base = c + lam * u
            for b in range(len(self.hb)):
                def fn(cs, sn, base=base, rad=rad, b=b):
                    q = base[:, None] + rad * (cs[..., None] * e1[:, None] + sn[..., None] * e2[:, None])
                    return sd_boxes(torch.hypot(q[..., 0], q[..., 2]), q[..., 1], self.hb[b:b + 1])
                terms.append(self._circle_min(fn))
        for yh, rad in self.hc:
            for b in range(len(self.pb)):
                def fn(cs, sn, yh=yh, rad=rad, b=b):
                    q = torch.stack([rad * cs, torch.full_like(cs, yh), rad * sn], -1)
                    v = q - c[:, None]
                    lam = (v * u[:, None]).sum(-1)
                    w = (v - lam[..., None] * u[:, None]).norm(dim=-1)
                    return sd_boxes(w, lam, self.pb[b:b + 1])
                terms.append(self._circle_min(fn))
        uy = u[:, 1]
        den = u[:, 0] ** 2 + u[:, 2] ** 2
        for l0, l1, rp in self.ps:
            lam = -(u[:, 0] * c[:, 0] + u[:, 2] * c[:, 2]) / den.clamp(min=1e-12)
            lam_c = lam.clamp(l0, l1)
            for y0, y1, rh in self.hs:
                yy = c[:, 1] + lam_c * uy
                q = c + lam_c[:, None] * u
                dist = torch.hypot(q[:, 0], q[:, 2])
                ok = (lam > l0) & (lam < l1) & (yy > y0) & (yy < y1) & (dist > rh) & (den > 1e-6)
                terms.append(torch.where(ok, dist - rp - rh, torch.full_like(dist, FAR)))
        return torch.stack(terms, -1).double()

    def _hook(self, T):
        p = (T[:, None, :3, :3] @ self.line[None, :, :, None])[..., 0] + T[:, None, :3, 3]
        d = self.sep.model.sdf(p.float()).double() - self.rad
        return torch.stack([d[:, s].amin(-1) for s in self.seg], -1)


def whiten_lsq(W, G, sw, pairs, active):
    """Least-squares fits of the measured wrench W (..., 6) by lambda >= 0 times one gradient or a pair of the
    gradients G (..., F, 6), whitened by sw (6), only over active features (..., F) bool: the whitened residuals of
    the best single (..., 6), the best label overall (..., 6) and its index (singles 0..F-1, then pairs)."""
    a = G / sw  # (..., F, 6)
    b = W / sw
    aa = (a * a).sum(-1)
    lam = ((a * b[..., None, :]).sum(-1) / aa.clamp(min=1e-12)).clamp(min=0)
    rs = b[..., None, :] - lam[..., None] * a  # (..., F, 6)
    cs = torch.where(active, (rs ** 2).sum(-1), torch.full_like(aa, math.inf))
    i, j = pairs[:, 0], pairs[:, 1]
    ai, aj = a[..., i, :], a[..., j, :]
    A11, A22, A12 = aa[..., i], aa[..., j], (ai * aj).sum(-1)
    b1, b2 = (ai * b[..., None, :]).sum(-1), (aj * b[..., None, :]).sum(-1)
    det = (A11 * A22 - A12 ** 2).clamp(min=1e-12)
    l1, l2 = (A22 * b1 - A12 * b2) / det, (A11 * b2 - A12 * b1) / det
    rp = b[..., None, :] - l1[..., None] * ai - l2[..., None] * aj
    okp = active[..., i] & active[..., j] & (l1 >= 0) & (l2 >= 0)
    cp = torch.where(okp, (rp ** 2).sum(-1), torch.full_like(det, math.inf))
    c_all = torch.cat([cs, cp], -1)
    k = c_all.argmin(-1)
    r_all = torch.cat([rs, rp], -2)
    best = r_all.gather(-2, k[..., None, None].expand(*k.shape, 1, 6)).squeeze(-2)
    return best, k, c_all


# ---------------------------------------------------------------- objectives over X (fg_contact.lm's interface)

class XOnly:
    """An objective over X only: residuals r (B, K, m) from _r(X), Jacobians by central differences over X."""
    L, wrench, latent_pose = 0, False, False

    def residuals(self, X, loc=None, jac=False):
        rp = so3_twist_log(X) / self.sp
        r = self._r(X)
        if not jac:
            return r, rp
        hs = steps(HJ)
        E = torch.eye(6, dtype=F64, device=DEV)
        J = torch.stack([(self._r(X @ se3_exp(hs[i] * E[i])) - self._r(X @ se3_exp(-hs[i] * E[i]))) / (2 * hs[i])
                         for i in range(6)], -1)
        return r, rp, J, torch.zeros(*r.shape, 0, dtype=F64, device=DEV)

    def init_locals(self, X):
        return torch.zeros(self.B, self.K, 0, dtype=F64, device=DEV)

    def cost(self, X, loc=None):
        r, rp = self.residuals(X)
        return 0.5 * ((r ** 2).sum((1, 2)) + (rp ** 2).sum(1))


def cauchy(r, c2):
    s2 = (r ** 2).sum(-1).clamp(min=1e-12)
    return r * torch.sqrt(c2 * torch.log1p(s2 / c2) / s2)[..., None]


class Cone(XOnly):
    def __init__(self, sep, feats, Z, W, sd_noise, sd_prior, sd_w, tmax=8.0, grid=33, bisect=24, robust=16.8):
        self.sep, self.feats, self.Z, self.W = sep, feats, Z, W
        self.B, self.K = Z.shape[:2]
        self.sp = torch.as_tensor(sd_prior, dtype=F64, device=DEV)
        sn = torch.as_tensor(sd_noise, dtype=F64, device=DEV)
        self.sw = torch.as_tensor(sd_w, dtype=F64, device=DEV)
        d = W * sn ** 2  # the measured conormal as a twist in the noise metric
        self.d = d / torch.sqrt((W * d).sum(-1, keepdim=True)).clamp(min=1e-12)
        self.t = torch.linspace(-tmax, tmax, grid, dtype=F64, device=DEV)
        self.bisect, self.robust, self.tmax = bisect, robust, tmax

    def root(self, T):
        """t (B, K): phi(T Exp(-t d)) = 0, the sign change nearest t = 0 (+-tmax where there is none)."""
        f = self.sep(T[..., None, :, :] @ se3_exp(-self.t[:, None] * self.d[..., None, :]))  # (B, K, grid)
        cross = (f[..., :-1] > 0) & (f[..., 1:] <= 0)
        mid = (self.t[:-1] + self.t[1:]) / 2
        score = torch.where(cross, mid.abs().expand_as(cross), torch.full_like(f[..., :-1], math.inf))
        j = score.argmin(-1)
        has = cross.any(-1)
        lo, hi = self.t[j], self.t[j + 1]
        for _ in range(self.bisect):
            m = (lo + hi) / 2
            pos = self.sep(T @ se3_exp(-m[..., None] * self.d)) > 0
            lo, hi = torch.where(pos, m, lo), torch.where(pos, hi, m)
        far = torch.where(f[..., self.t.numel() // 2] > 0, self.tmax, -self.tmax)
        return torch.where(has, (lo + hi) / 2, far), has

    def _r(self, X):
        T = inv(X)[:, None] @ self.Z
        t, has = self.root(T)
        Th = T @ se3_exp(-t[..., None] * self.d)
        phi, G = self.feats.grad(Th)
        best, _, _ = whiten_lsq(self.W, G, self.sw, self.feats.pairs, phi < phi.amin(-1, keepdim=True) + ACTIVE)
        return torch.cat([t[..., None], cauchy(best, self.robust)], -1)


class Lines(XOnly):
    def __init__(self, sep, Z, W, sd_noise, sd_prior, sd_w, sigma_phi, span=100.0, step=0.1, eps=0.3,
                 floor_deg=2.0, robust=11.3, bisect=20):
        self.sep, self.Z, self.W = sep, Z, W
        self.B, self.K = Z.shape[:2]
        self.sp = torch.as_tensor(sd_prior, dtype=F64, device=DEV)
        sn = torch.as_tensor(sd_noise, dtype=F64, device=DEV)
        f, tau = W[..., :3], W[..., 3:]
        fn = f.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        self.n = f / fn
        self.p0 = torch.cross(self.n, tau, dim=-1) / fn
        self.sig_n = torch.sqrt(sn[3] ** 2 + (float(sd_w[0]) / fn[..., 0]) ** 2 + math.radians(floor_deg) ** 2)
        self.sigma_phi = sigma_phi
        self.s = torch.arange(-span, span + step, step, dtype=F64, device=DEV)
        self.step, self.eps, self.robust, self.bisect = step, eps, robust, bisect
        self.wp = WPts(sep)

    def _r(self, X):
        T = inv(X)[:, None] @ self.Z
        R, t = T[..., :3, :3], T[..., :3, 3]
        n = (R @ self.n[..., None])[..., 0]
        p = (R @ self.p0[..., None])[..., 0] + t
        phi = self.sep(T)
        out = torch.empty(self.B, self.K, 4, dtype=F64, device=DEV)
        out[..., 0] = phi / self.sigma_phi
        for b in range(self.B):
            f = self.wp.hole_sdf(p[b, :, None] + self.s[:, None] * n[b, :, None])  # (K, S)
            leave = (f[:, :-1] < 0) & (f[:, 1:] >= 0)  # out of the material along n
            lo = self.s[:-1].expand_as(leave)
            # every crossing, refined; the one whose normal fits best
            idx = torch.nonzero(leave)
            if len(idx) == 0:
                out[b, :, 1:] = 0
                continue
            k, j = idx[:, 0], idx[:, 1]
            a, c = self.s[j], self.s[j] + self.step
            for _ in range(self.bisect):
                m = (a + c) / 2
                fm = self.wp.hole_sdf(p[b, k] + m[:, None] * n[b, k])
                a, c = torch.where(fm < 0, m, a), torch.where(fm < 0, c, m)
            q = p[b, k] + ((a + c) / 2)[:, None] * n[b, k] + self.eps * n[b, k]
            m_h = self.wp.hole_grad(q)
            r = (m_h - n[b, k]) / self.sig_n[b, k][:, None]
            cst = (r ** 2).sum(-1)
            best = torch.full((self.K,), math.inf, dtype=F64, device=DEV).scatter_reduce(0, k, cst, "amin")
            pick = cst <= best[k]
            rb = torch.zeros(self.K, 3, dtype=F64, device=DEV)
            rb[k[pick]] = r[pick]
            miss = ~torch.isfinite(best)
            rb[miss] = 0
            out[b, :, 1:] = cauchy(rb, self.robust)
        return out


class WPts:
    """The hole's signed distance and its gradient in the CIAMR hole frame."""

    def __init__(self, sep):
        self.sep = sep

    def hole_sdf(self, q):
        if self.sep.geometry == "peg":
            from peg_probe import sd_boxes, HOLE_BOXES, Y_TOP
            boxes = torch.as_tensor(HOLE_BOXES, dtype=F32, device=DEV)
            qf = q.to(F32)
            return sd_boxes(torch.hypot(qf[..., 0], qf[..., 2]), qf[..., 1] + Y_TOP, boxes).double()
        return self.sep.model.sdf(q.float()).double()

    def hole_grad(self, q, h=0.02):
        E = torch.eye(3, dtype=F64, device=DEV) * h
        g = torch.stack([(self.hole_sdf(q + E[i]) - self.hole_sdf(q - E[i])) / (2 * h) for i in range(3)], -1)
        return g / g.norm(dim=-1, keepdim=True).clamp(min=1e-9)


class Labels(XOnly):
    """The M-step objective at fixed responsibilities: per contact its TOP labels' residuals, each scaled by the
    square root of its weight. E-step: responsibilities(X, temperature)."""
    TOP = 6

    def __init__(self, feats, Z, W, sd_prior, sd_w, sigma_phi, use_wrench=True, pair_cost=2.0):
        self.feats, self.Z, self.W = feats, Z, W
        self.B, self.K = Z.shape[:2]
        self.sp = torch.as_tensor(sd_prior, dtype=F64, device=DEV)
        self.sw = torch.as_tensor(sd_w, dtype=F64, device=DEV)
        self.sigma_phi, self.use_wrench, self.pair_cost = sigma_phi, use_wrench, pair_cost
        self.lab = None  # (B, K, TOP) label indices
        self.wt = None  # (B, K, TOP) weights

    def label_residuals(self, X, labels=None):
        """Residuals (B, K, nlab, 9) of every label (or of the labels given, (B, K, n))."""
        T = inv(X)[:, None] @ self.Z
        phi, G = self.feats.grad(T) if self.use_wrench else (self.feats(T), None)
        Fn = self.feats.n
        pairs = self.feats.pairs
        P = len(pairs)
        lab_i = torch.cat([torch.arange(Fn, device=DEV), pairs[:, 0]])
        lab_j = torch.cat([torch.full((Fn,), -1, device=DEV, dtype=torch.long), pairs[:, 1]])
        if labels is not None:
            li, lj = lab_i[labels], lab_j[labels]  # (B, K, n)
        else:
            li, lj = lab_i.expand(self.B, self.K, -1), lab_j.expand(self.B, self.K, -1)
        n = li.shape[-1]
        r = torch.zeros(self.B, self.K, n, 9, dtype=F64, device=DEV)
        pi = phi.gather(-1, li)
        pj = phi.gather(-1, lj.clamp(min=0))
        r[..., 0] = pi / self.sigma_phi
        r[..., 1] = torch.where(lj >= 0, pj / self.sigma_phi, torch.zeros_like(pj))
        # other features must not penetrate
        neg = phi.clamp(max=0) ** 2  # (B, K, F)
        tot = neg.sum(-1, keepdim=True)
        own = neg.gather(-1, li) + torch.where(lj >= 0, neg.gather(-1, lj.clamp(min=0)), torch.zeros_like(pi))
        r[..., 2] = torch.sqrt((tot - own).clamp(min=0)) / self.sigma_phi
        if self.use_wrench:
            a = G / self.sw
            b = (self.W / self.sw)[..., None, :]
            ai = a.gather(-2, li[..., None].expand(*li.shape, 6))
            aj = a.gather(-2, lj.clamp(min=0)[..., None].expand(*lj.shape, 6))
            A11, A22, A12 = (ai * ai).sum(-1), (aj * aj).sum(-1), (ai * aj).sum(-1)
            b1, b2 = (ai * b).sum(-1), (aj * b).sum(-1)
            det = (A11 * A22 - A12 ** 2).clamp(min=1e-12)
            l1 = torch.where(lj >= 0, (A22 * b1 - A12 * b2) / det, b1 / A11.clamp(min=1e-12)).clamp(min=0)
            l2 = torch.where(lj >= 0, ((A11 * b2 - A12 * b1) / det).clamp(min=0), torch.zeros_like(l1))
            r[..., 3:] = b - l1[..., None] * ai - l2[..., None] * aj
        return r, (lj >= 0)

    def responsibilities(self, X, temp):
        r, is_pair = self.label_residuals(X)
        c = 0.5 * (r ** 2).sum(-1) + self.pair_cost * is_pair
        w = torch.softmax(-c / temp, -1)
        top = w.topk(self.TOP, -1)
        self.lab = top.indices
        self.wt = top.values / top.values.sum(-1, keepdim=True)
        return c

    def _r(self, X):
        r, _ = self.label_residuals(X, self.lab)
        return (r * self.wt[..., None].sqrt()).flatten(-2)


def em_labels(obj, X0, temps=(8.0, 4.0, 2.0, 1.0), iters=40):
    X = X0
    for tau in temps:
        obj.responsibilities(X, tau)
        X = F.lm(obj, X, iters=iters)["X"]
    obj.responsibilities(X, temps[-1])
    fit = F.lm(obj, X, iters=iters)
    return fit


# ---------------------------------------------------------------- labels with latent poses (hard EM)

EPS_H = 0.01  # mm: SD of the other features' non-penetration (hinge)


class _LabelSep:
    """The label's first feature as a separation (fg_contact.project_ray's interface)."""

    def __init__(self, feats, li):
        self.feats, self.li = feats, li

    def _pick(self, f):
        idx = self.li.view(*self.li.shape, *[1] * (f.dim() - 3), 1).expand(*f.shape[:-1], 1)
        return f.gather(-1, idx).squeeze(-1)

    def __call__(self, T):
        return self._pick(self.feats(T))

    def grad(self, T):
        phi, G = self.feats.grad(T)
        g = torch.stack([self._pick(G[..., k]) for k in range(6)], -1)
        return self._pick(phi), g


class LabelGraph:
    """fg_contact.Graph's latent-pose and wrench factors with each contact's label fixed: one feature i, or a pair
    (i, j). phi_i(T*) = 0 (and phi_j), the other features >= 0 (hinge), W = lambda_i G_i + lambda_j G_j with
    lambda >= 0 (a pair: the wrench cone of a two-point contact). Locals: nu (6), lambda_i, lambda_j."""
    latent_pose, wrench = True, True
    L = 8
    lam_idx = [6, 7]

    def __init__(self, feats, Z, W, sd_noise, sd_prior, sd_w, li, lj):
        self.feats, self.Z, self.W = feats, Z, W
        self.B, self.K = Z.shape[:2]
        self.sn = torch.as_tensor(sd_noise, dtype=F64, device=DEV)
        self.sp = torch.as_tensor(sd_prior, dtype=F64, device=DEV)
        self.sw = torch.as_tensor(sd_w, dtype=F64, device=DEV)
        self.li, self.lj = li, lj
        self.pair = lj >= 0
        self.sep = _LabelSep(feats, li)
        self.w_scale = 1.0
        self.robust = None

    def tool(self, X, loc):
        return inv(X)[:, None] @ self.Z @ se3_exp(-loc[..., :6])

    def _sel(self, A, idx):
        """A (B, K, F, ...) at per-contact feature idx (B, K)."""
        return A.gather(2, idx.view(self.B, self.K, 1, *[1] * (A.dim() - 3)).expand(self.B, self.K, 1,
                                                                                    *A.shape[3:])).squeeze(2)

    def lam_ls(self, X, loc):
        _, G = self.feats.grad(self.tool(X, loc))
        a = self._sel(G, self.li) / self.sw
        c = self._sel(G, self.lj.clamp(min=0)) / self.sw
        b = self.W / self.sw
        A11, A22, A12 = (a * a).sum(-1), (c * c).sum(-1), (a * c).sum(-1)
        b1, b2 = (a * b).sum(-1), (c * b).sum(-1)
        det = (A11 * A22 - A12 ** 2).clamp(min=1e-12)
        l1 = torch.where(self.pair, (A22 * b1 - A12 * b2) / det, b1 / A11.clamp(min=1e-12)).clamp(min=0)
        l2 = torch.where(self.pair, ((A11 * b2 - A12 * b1) / det).clamp(min=0), torch.zeros_like(l1))
        out = loc.clone()
        out[..., 6], out[..., 7] = l1, l2
        return out

    def init_locals(self, X):
        return self.lam_ls(X, torch.zeros(self.B, self.K, self.L, dtype=F64, device=DEV))

    def residuals(self, X, loc, jac=False):
        T = self.tool(X, loc)
        rp = so3_twist_log(X) / self.sp
        B, K = self.B, self.K
        if jac:
            hs = steps(F.H2)
            P = se3_exp(torch.cat([torch.diag(hs), -torch.diag(hs)]))
            phi13, G13 = self.feats.grad(torch.cat([T[..., None, :, :], T[..., None, :, :] @ P], -3))
            phi, G = phi13[..., 0, :], G13[..., 0, :, :]
            G2 = ((G13[..., 1:7, :, :] - G13[..., 7:, :, :]) / (2 * hs[:, None, None])).permute(0, 1, 3, 4, 2)
        else:
            phi, G = self.feats.grad(T)
        pi, pj = self._sel(phi, self.li), self._sel(phi, self.lj.clamp(min=0))
        Gi, Gj = self._sel(G, self.li), self._sel(G, self.lj.clamp(min=0))
        pm = self.pair.double()
        lam_i, lam_j = loc[..., 6], loc[..., 7]
        sw = self.sw * self.w_scale
        own = torch.zeros_like(phi, dtype=torch.bool)
        own.scatter_(2, self.li[..., None], True)
        own = own | (torch.zeros_like(own).scatter_(2, self.lj.clamp(min=0)[..., None], True) & self.pair[..., None])
        neg = torch.where(own, torch.zeros_like(phi), phi.clamp(max=0))
        hinge = torch.sqrt((neg ** 2).sum(-1) + 1e-18)
        rw = (self.W - lam_i[..., None] * Gi - lam_j[..., None] * Gj) / sw
        r = torch.cat([loc[..., :6] / self.sn, (pi / F.EPS)[..., None], (pm * pj / F.EPS)[..., None],
                       (hinge / EPS_H)[..., None], rw, ((1 - pm) * lam_j / 1e-3)[..., None]], -1)  # 16 rows
        if not jac:
            return r, rp
        AdTi = adjoint(inv(T))
        z = lambda *s: torch.zeros(B, K, *s, dtype=F64, device=DEV)
        JL, JG = z(16, 8), z(16, 6)
        JL[..., :6, :6] = torch.diag_embed((1 / self.sn).expand(B, K, 6))
        JL[..., 6, :6] = -Gi / F.EPS
        JG[..., 6, :] = -(Gi[..., None, :] @ AdTi)[..., 0, :] / F.EPS
        JL[..., 7, :6] = -pm[..., None] * Gj / F.EPS
        JG[..., 7, :] = -pm[..., None] * (Gj[..., None, :] @ AdTi)[..., 0, :] / F.EPS
        gh = (neg[..., None] * G).sum(2) / hinge[..., None]  # d hinge / d e (body), e the tool's perturbation
        JL[..., 8, :6] = -gh / EPS_H
        JG[..., 8, :] = -(gh[..., None, :] @ AdTi)[..., 0, :] / EPS_H
        G2i, G2j = self._sel(G2, self.li), self._sel(G2, self.lj.clamp(min=0))
        H = lam_i[..., None, None] * G2i + lam_j[..., None, None] * G2j
        JL[..., 9:15, :6] = H / sw[:, None]
        JG[..., 9:15, :] = (H @ AdTi) / sw[:, None]
        JL[..., 9:15, 6] = -Gi / sw
        JL[..., 9:15, 7] = -Gj / sw
        JL[..., 15, 7] = (1 - pm) / 1e-3
        return r, rp, JG, JL

    def cost(self, X, loc):
        r, rp = self.residuals(X, loc)
        return 0.5 * ((r ** 2).sum((1, 2)) + (rp ** 2).sum(1))


def candidates(feats, Z, X, n_single=3, near=0.5):
    """Per contact the labels to try: its n_single nearest features at the measured pose and their pairs (a pair
    only if both lie within `near` mm of the nearest): lists of (li, lj, valid) tensors (B, K)."""
    phi = feats(inv(X)[:, None] @ Z)
    order = phi.argsort(-1)[..., :n_single]
    close = phi.gather(-1, order) < phi.amin(-1, keepdim=True) + near
    out = [(order[..., a], torch.full_like(order[..., a], -1), close[..., a]) for a in range(n_single)]
    for a in range(n_single):
        for b in range(a + 1, n_single):
            out.append((order[..., a], order[..., b], close[..., a] & close[..., b]))
    return out


def label_em(feats, Z, W, sd_noise, sd_prior, sd_w, X0, rounds=4, iters=60, pair_cost=2.0, score_iters=8,
             log=None):
    """Hard EM over contact labels with latent poses: per round each contact's candidate labels are scored by their
    relaxed per-contact cost at X (a pair pays pair_cost), the best kept, then LM over X with the labels fixed."""
    X = X0
    prev = None
    for rnd in range(rounds):
        cost, locs, labs = [], [], []
        for li, lj, valid in candidates(feats, Z, X):
            g = LabelGraph(feats, Z, W, sd_noise, sd_prior, sd_w, li, lj)
            loc = F.init_relax(g, X, n=score_iters)
            r, _ = g.residuals(X, loc)
            c = 0.5 * (r ** 2).sum(-1) + pair_cost * (lj >= 0)
            cost.append(torch.where(valid, c, torch.full_like(c, math.inf)))
            locs.append(loc)
            labs.append((li, lj))
        cost = torch.stack(cost, -1)
        k = cost.argmin(-1)
        li = torch.stack([l[0] for l in labs], -1).gather(-1, k[..., None])[..., 0]
        lj = torch.stack([l[1] for l in labs], -1).gather(-1, k[..., None])[..., 0]
        loc = torch.stack(locs, 2).gather(2, k[..., None, None].expand(*k.shape, 1, 8))[:, :, 0]
        g = LabelGraph(feats, Z, W, sd_noise, sd_prior, sd_w, li, lj)
        fit = F.lm(g, X, iters=iters, relax_iters=2, loc0=loc)
        X = fit["X"]
        changed = None if prev is None else float(((li != prev[0]) | (lj != prev[1])).double().mean())
        if log:
            log(f"    round {rnd}: pairs {float((lj >= 0).double().mean()):.2f}, labels changed {changed}")
        if prev is not None and changed == 0:
            break
        prev = (li, lj)
    fit["labels"] = (li, lj)
    return fit


# ---------------------------------------------------------------- primitives: the wrench's contact point on the hole

def peg_primitives():
    """The hole's exposed faces and convex edges from its profile boxes (model hole frame, (r, y) plane): faces
    (kind 0 cylinder r = a, y in [b0, b1]; kind 1 plane y = a, r in [b0, b1]) with their outward normal's sign, and
    edges (kind 2 circle r = a, y = b) with their two faces' outward normals in (r, y)."""
    from peg_probe import sd_boxes
    from peg_hole_analytic import HOLE_BOXES
    hb = torch.as_tensor(HOLE_BOXES, dtype=F64, device=DEV)
    sd = lambda r, y: float(sd_boxes(torch.tensor([r], dtype=F64, device=DEV), torch.tensor([y], dtype=F64,
                                                                                            device=DEV), hb)[0])
    e = 0.01
    prims = []
    for r0, r1, y0, y1 in HOLE_BOXES.tolist():
        for kind, a, lo, hi, sgn in [(0, r0, y0, y1, -1), (0, r1, y0, y1, 1), (1, y0, r0, r1, -1), (1, y1, r0, r1, 1)]:
            if kind == 0 and a == 0:
                continue
            m = (lo + hi) / 2
            out = sd(a + sgn * e, m) if kind == 0 else sd(m, a + sgn * e)
            if out > 0:
                prims.append(("face", kind, a, lo, hi, sgn))
        for rc, yc, sr, sy in [(r0, y0, -1, -1), (r0, y1, -1, 1), (r1, y0, 1, -1), (r1, y1, 1, 1)]:
            if rc == 0:
                continue
            if sd(rc + sr * e, yc + sy * e) > 0 and sd(rc + sr * e, yc - sy * e) > 0 and sd(rc - sr * e, yc + sy * e) > 0:
                prims.append(("edge", 2, rc, yc, sr, sy))
    return prims


class Prims(XOnly):
    """Each contact's point on the tool (the wrench's line where it enters the tool: fg_contact.WrenchPoints) and
    the line's direction, carried to the hole frame by the measured pose and X^-1, against the hole's primitives:
    face, point on it (1) and its outward normal (2); convex edge, point on it (2), the normal across it (1) and
    inside its normal fan (2, hinges). Max-mixture over primitives and candidate points, Cauchy per contact. Peg:
    peg_primitives(); hook: the eyelet's SDF as one surface (the normal read a little off it along the line, so an
    edge's fan fits). Optionally the Gaussian separation at the measured pose (proprio)."""

    def __init__(self, sep, Z, W, sd_noise, sd_prior, sd_w, sigma_phi=None, robust=16.8, eps=0.3, scale=(1.0, 1.0)):
        self.sep, self.Z = sep, Z
        self.B, self.K = Z.shape[:2]
        self.sp = torch.as_tensor(sd_prior, dtype=F64, device=DEV)
        sn = torch.as_tensor(sd_noise, dtype=F64, device=DEV)
        wp = F.WrenchPoints(sep, Z, W, sd_noise, sd_prior, sd_w)
        self.P, self.N, self.ok = wp.P, wp.N, wp.ok  # trial frame (B, K, C, 3), (B, K, 3)
        fn = W[..., :3].norm(dim=-1)
        sig_c = float(sd_w[3]) / fn  # the line's offset across it: torque noise over force
        lever = wp.c.norm(dim=-1)
        self.sig_q = torch.sqrt(sig_c[..., None] ** 2 + sn[0] ** 2 + (sn[3] * lever) ** 2) * scale[0]  # (B, K, C)
        self.sig_n = torch.sqrt(sn[3] ** 2 + (float(sd_w[0]) / fn) ** 2) * scale[1]  # (B, K)
        self.sigma_phi, self.robust, self.eps = sigma_phi, robust, eps
        self.hole = WPts(sep)
        if sep.geometry == "peg":
            from peg_probe import Y_TOP
            self.y_off = Y_TOP
            self.prims = peg_primitives()

    def _block(self, X):
        """Whitened residuals (B, K, C, M, 5) of every candidate point against every primitive."""
        Xi = inv(X)
        q = (Xi[:, None, None, :3, :3] @ self.P[..., None])[..., 0] + Xi[:, None, None, :3, 3]  # (B, K, C, 3)
        nh = (Xi[:, None, :3, :3] @ self.N[..., None])[..., 0]  # (B, K, 3)
        sq, sn, sn3 = self.sig_q, self.sig_n[..., None], self.sig_n[..., None, None]
        if self.sep.geometry != "peg":
            d = self.hole.hole_sdf(q)
            m = self.hole.hole_grad(q + self.eps * nh[:, :, None])
            r = torch.cat([(d / sq)[..., None], (m - nh[:, :, None]) / sn3, torch.zeros_like(q[..., :1])], -1)
            return r[..., None, :]
        y = q[..., 1] + self.y_off
        rho = torch.hypot(q[..., 0], q[..., 2]).clamp(min=1e-9)
        er = torch.stack([q[..., 0] / rho, torch.zeros_like(rho), q[..., 2] / rho], -1)
        ey = torch.tensor([0.0, 1.0, 0.0], dtype=F64, device=DEV).expand_as(er)
        et = torch.stack([-q[..., 2] / rho, torch.zeros_like(rho), q[..., 0] / rho], -1)
        nq = nh[:, :, None].expand_as(er)
        out = []
        for p in self.prims:
            if p[0] == "face":
                _, kind, a, lo, hi, sgn = p
                if kind == 0:
                    d, along, nf = rho - a, y, sgn * er
                else:
                    d, along, nf = y - a, rho, sgn * ey
                rng = along.clamp(lo, hi) - along
                rn = (nq - nf) / sn3
                out.append(torch.cat([(d / sq)[..., None], (rng / sq)[..., None], rn], -1))
            else:
                _, _, rc, yc, sr, sy = p
                rt = (nq * et).sum(-1) / sn
                fa = (nq * er).sum(-1) * sr  # the normal must lie in the fan between the two faces' normals
                fb = (nq * ey).sum(-1) * sy
                out.append(torch.stack([(rho - rc) / sq, (y - yc) / sq, rt, fa.clamp(max=0) / sn,
                                        fb.clamp(max=0) / sn], -1))
        return torch.stack(out, -2)

    def _r(self, X):
        r = self._block(X)  # (B, K, C, M, 5)
        c = (r ** 2).sum(-1)
        c = torch.where(self.ok[..., None], c, torch.full_like(c, math.inf))
        B, K, C, M = c.shape
        k = c.view(B, K, C * M).argmin(-1)
        best = r.view(B, K, C * M, 5).gather(2, k[..., None, None].expand(B, K, 1, 5))[:, :, 0]
        best = torch.where(self.ok.any(-1)[..., None], cauchy(best, self.robust), torch.zeros_like(best))
        if self.sigma_phi is None:
            return best
        T = inv(X)[:, None] @ self.Z
        return torch.cat([best, (self.sep(T) / self.sigma_phi)[..., None]], -1)


def calibrate_prims(sep, held_m, sd_noise, sd_prior, sd_w, level, seed=0, n=1000):
    """Scales (point, normal) for Prims' noise model from held-out contacts at the truth (X = I) under the bench's
    pose noise and the wrench noise: the RMS of each row group before the kernel (never from the trials)."""
    import fg_bench as FB
    rng = np.random.default_rng([seed, 41])
    T = held_m[:n]
    Zh = T @ __import__("ciamr").se3_exp(rng.standard_normal((len(T), 6)) * np.r_[[sd_noise[0] * 1e-3] * 3,
                                                                                [sd_noise[3]] * 3])
    Z = torch.as_tensor(FB.to_mm(Zh)[None], dtype=F64, device=DEV)
    W = FB.wrenches(sep, FB.to_mm(T)[None], level, seed + 7, "uniform-noise")
    obj = Prims(sep, Z, W, sd_noise, sd_prior, sd_w)
    r = obj._block(torch.eye(4, dtype=F64, device=DEV)[None])
    c = (r ** 2).sum(-1)
    c = torch.where(obj.ok[..., None], c, torch.full_like(c, math.inf))
    B, K, C, M = c.shape
    k = c.view(B, K, C * M).argmin(-1)
    best = r.view(B, K, C * M, 5).gather(2, k[..., None, None].expand(B, K, 1, 5))[:, :, 0][obj.ok.any(-1)]
    if sep.geometry == "peg":  # rows: point (0, 1 for an edge), normal (2-4 for a face, 2 for an edge)
        sd = float(best[:, :2].pow(2).mean().sqrt())
        sn = float(best[:, 2:].pow(2).mean().sqrt())
    else:
        sd = float(best[:, 0].pow(2).mean().sqrt())
        sn = float(best[:, 1:4].pow(2).mean().sqrt() * math.sqrt(3 / 2))  # 3 rows, 2 degrees of freedom
    return max(sd, 1.0), max(sn, 1.0)

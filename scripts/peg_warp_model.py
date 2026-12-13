"""The cylindrical peg and hole as a Warp kernel: exact signed separation of the two solids of revolution (the
profiles of peg_hole_analytic.py: no fillets, the square plate as a disc), with the interface of pose_filters.py's
estimators (hook_points, fast_separations), batched pair queries, guarded moves and Jacobian rows.

Why not warp_contact.py's mesh model: its separation is the least distance-field value over dense surface samples,
pruned by 1-Lipschitz bounds, which suits a thin wire (the hook) but not these parts: a face on a face or the peg
in the bore puts thousands of samples within the bound, and it ran at 0.03M pairs/s against ~10M here. It remains
the reference for the meshes' extra features (the square plate's corners, bolt holes, fillets).

Separation (as peg_probe.PegHoleModel, which is the torch version and the check): the least of the peg's tip and
shoulder edge circles in the hole solid, the hole's convex edge circles (bore rim, outer rim, step edge, plate
edge) in the peg solid, each a coarse search over N_COARSE angles refined by golden section, and side against side
of the convex cylinders where their closest points are interior to both.

Frames and poses: peg_probe.py's (hole at g: mm, rotation vector deg, robot frame; peg poses (k, 7: mm, wxyz),
origin at the tip-face centre, +y up the peg).
"""

import math

import numpy as np
import torch
import warp as wp

from peg_probe import HOLE_BOXES, PEG_BOXES, PEG_CIRCLES, HOLE_CIRCLES, PEG_SIDES, HOLE_SIDES, TOL_SCALE
from warp_contact import quat_from_rotvec_deg

wp.init()
N_COARSE = 64
GOLDEN_ITERS = 24


@wp.func
def _sd_boxes(r: float, y: float, boxes: wp.array(dtype=wp.vec4)):
    best = float(1.0e9)
    for k in range(boxes.shape[0]):
        b = boxes[k]
        hx = 0.5 * (b[1] - b[0])
        hy = 0.5 * (b[3] - b[2])
        dx = wp.abs(r - b[0] - hx) - hx
        dy = wp.abs(y - b[2] - hy) - hy
        ox = wp.max(dx, 0.0)
        oy = wp.max(dy, 0.0)
        best = wp.min(best, wp.sqrt(ox * ox + oy * oy) + wp.min(wp.max(dx, dy), 0.0))
    return best


@wp.func
def _circle_value(kind: int, h: float, rad: float, s: float, c: wp.vec3, u: wp.vec3, e1: wp.vec3, e2: wp.vec3,
                  hole: wp.array(dtype=wp.vec4), peg: wp.array(dtype=wp.vec4)):
    cs = wp.cos(s)
    sn = wp.sin(s)
    if kind == 0:  # a peg circle at lambda = h in the hole solid
        p = c + h * u + rad * (cs * e1 + sn * e2)
        return _sd_boxes(wp.sqrt(p[0] * p[0] + p[2] * p[2]), p[1], hole)
    q = wp.vec3(rad * cs, h, rad * sn)  # a hole circle at height h in the peg solid
    v = q - c
    lam = wp.dot(v, u)
    return _sd_boxes(wp.length(v - lam * u), lam, peg)


@wp.func
def _circle_min(kind: int, h: float, rad: float, c: wp.vec3, u: wp.vec3, e1: wp.vec3, e2: wp.vec3,
                hole: wp.array(dtype=wp.vec4), peg: wp.array(dtype=wp.vec4)):
    step = 2.0 * wp.pi / float(N_COARSE)
    best = float(1.0e9)
    bi = int(0)
    for i in range(N_COARSE):
        v = _circle_value(kind, h, rad, float(i) * step, c, u, e1, e2, hole, peg)
        if v < best:
            best = v
            bi = i
    g = 0.6180339887498949
    a = (float(bi) - 1.0) * step
    b = (float(bi) + 1.0) * step
    x1 = b - g * (b - a)
    x2 = a + g * (b - a)
    f1 = _circle_value(kind, h, rad, x1, c, u, e1, e2, hole, peg)
    f2 = _circle_value(kind, h, rad, x2, c, u, e1, e2, hole, peg)
    for _ in range(GOLDEN_ITERS):
        if f1 < f2:
            b = x2
            x2 = x1
            f2 = f1
            x1 = b - g * (b - a)
            f1 = _circle_value(kind, h, rad, x1, c, u, e1, e2, hole, peg)
        else:
            a = x1
            x1 = x2
            f1 = f2
            x2 = a + g * (b - a)
            f2 = _circle_value(kind, h, rad, x2, c, u, e1, e2, hole, peg)
    return wp.min(best, wp.min(f1, f2))


@wp.func
def _separation(rel: wp.transform, hole: wp.array(dtype=wp.vec4), peg: wp.array(dtype=wp.vec4),
                circles: wp.array(dtype=wp.vec3), peg_sides: wp.array(dtype=wp.vec3),
                hole_sides: wp.array(dtype=wp.vec3)):
    """Separation of the peg at rel (its pose in the hole frame)."""
    c = wp.transform_get_translation(rel)
    u = wp.normalize(wp.quat_rotate(wp.transform_get_rotation(rel), wp.vec3(0.0, 1.0, 0.0)))
    helper = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(u[0]) >= 0.9:
        helper = wp.vec3(0.0, 0.0, 1.0)
    e1 = wp.normalize(helper - wp.dot(helper, u) * u)
    e2 = wp.cross(u, e1)
    best = float(1.0e9)
    for k in range(circles.shape[0]):
        cc = circles[k]
        best = wp.min(best, _circle_min(int(cc[0]), cc[1], cc[2], c, u, e1, e2, hole, peg))
    den = u[0] * u[0] + u[2] * u[2]
    if den > 1.0e-6:
        lam = -(u[0] * c[0] + u[2] * c[2]) / den  # the peg axis' point closest to the hole axis
        q = c + lam * u
        dist = wp.sqrt(q[0] * q[0] + q[2] * q[2])
        for i in range(peg_sides.shape[0]):
            ps = peg_sides[i]
            if lam > ps[0] and lam < ps[1]:
                for j in range(hole_sides.shape[0]):
                    hs = hole_sides[j]
                    if q[1] > hs[0] and q[1] < hs[1] and dist > hs[2]:
                        best = wp.min(best, dist - ps[2] - hs[2])
    return best


@wp.kernel
def _sep_grid(g: wp.array(dtype=wp.transform), p: wp.array(dtype=wp.transform), hole: wp.array(dtype=wp.vec4),
              peg: wp.array(dtype=wp.vec4), circles: wp.array(dtype=wp.vec3), peg_sides: wp.array(dtype=wp.vec3),
              hole_sides: wp.array(dtype=wp.vec3), out: wp.array2d(dtype=float)):
    n, k = wp.tid()
    rel = wp.transform_multiply(wp.transform_inverse(g[n]), p[k])
    out[n, k] = _separation(rel, hole, peg, circles, peg_sides, hole_sides)


@wp.kernel
def _sep_pairs(g: wp.array(dtype=wp.transform), p: wp.array(dtype=wp.transform), hole: wp.array(dtype=wp.vec4),
               peg: wp.array(dtype=wp.vec4), circles: wp.array(dtype=wp.vec3), peg_sides: wp.array(dtype=wp.vec3),
               hole_sides: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    n = wp.tid()
    rel = wp.transform_multiply(wp.transform_inverse(g[n]), p[n])
    out[n] = _separation(rel, hole, peg, circles, peg_sides, hole_sides)


@wp.kernel
def _guarded(g: wp.array(dtype=wp.transform), p: wp.array(dtype=wp.transform), d: wp.array(dtype=wp.vec3),
             travel: float, tol: float, iters: int, hole: wp.array(dtype=wp.vec4), peg: wp.array(dtype=wp.vec4),
             circles: wp.array(dtype=wp.vec3), peg_sides: wp.array(dtype=wp.vec3),
             hole_sides: wp.array(dtype=wp.vec3), s_out: wp.array(dtype=float), hit: wp.array(dtype=int)):
    """Sphere tracing of the peg from p along d (robot frame) to its first contact with the hole at g: the
    separation falls at most 1 mm per mm of travel."""
    n = wp.tid()
    gi = wp.transform_inverse(g[n])
    q = wp.transform_get_rotation(p[n])
    p0 = wp.transform_get_translation(p[n])
    s = float(0.0)
    v = _separation(wp.transform_multiply(gi, p[n]), hole, peg, circles, peg_sides, hole_sides)
    ok = int(0)
    if v > tol:
        for _ in range(iters):
            s = s + wp.max(v, 0.0) * 0.999 + 1.0e-5
            if s > travel:
                break
            v = _separation(wp.transform_multiply(gi, wp.transform(p0 + s * d[n], q)), hole, peg, circles,
                            peg_sides, hole_sides)
            if v <= tol:
                ok = 1
                break
    s_out[n] = s
    hit[n] = ok


def _quat_mul(a, b):
    """Hamilton products of quaternions (..., 4: x, y, z, w), torch."""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def _quat_rotate(q, v):
    qv = q[..., :3]
    t = 2 * torch.cross(qv, v, dim=-1)
    return v + q[..., 3:] * t + torch.cross(qv, t, dim=-1)


class PegWarpModel:
    """Separations of peg poses from the hole at many poses at once (module docstring)."""

    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        self.wdev = "cuda:0"
        f = lambda x, dt: wp.array(np.asarray(x, np.float32), dtype=dt, device=self.wdev)
        self.consts = [f(HOLE_BOXES, wp.vec4), f(PEG_BOXES, wp.vec4),
                       f([[0, lam, r] for lam, r in PEG_CIRCLES] + [[1, y, r] for y, r in HOLE_CIRCLES], wp.vec3),
                       f(PEG_SIDES, wp.vec3), f(HOLE_SIDES, wp.vec3)]

    def _stream(self):
        return wp.stream_from_torch(torch.cuda.current_stream(self.device))

    @staticmethod
    def transforms_g(g):
        """Hole poses g (N, 6: mm, rotation vector deg) -> transforms (N, 7: p, quaternion xyzw), torch."""
        return torch.cat([g[:, :3], quat_from_rotvec_deg(g[:, 3:])], -1).contiguous()

    @staticmethod
    def transforms_p(poses):
        """Peg poses (k, 7: mm, wxyz) -> transforms (k, 7: p, quaternion xyzw), torch."""
        return torch.cat([poses[:, :3], poses[:, 4:], poses[:, 3:4]], -1).contiguous()

    def hook_points(self, poses):
        """Recorded peg poses (k, 7: mm, wxyz) in the form fast_separations takes."""
        return self.transforms_p(torch.as_tensor(np.asarray(poses), dtype=torch.float32, device=self.device))

    def fast_separations(self, g, pts, top=None, chunk=2 ** 24, shift=None):
        """Separations (N, k) mm of peg samples pts (hook_points) from holes at poses g (N, 6, torch)."""
        assert shift is None, "the min-bias correction is not supported"
        tg = self.transforms_g(torch.as_tensor(g, dtype=torch.float32, device=self.device))
        out = torch.empty(len(tg), len(pts), dtype=torch.float32, device=self.device)
        per = max(1, chunk // max(1, len(pts)))
        for a in range(0, len(tg), per):
            o = out[a:a + per]
            wp.launch(_sep_grid, dim=(len(o), len(pts)),
                      inputs=[wp.from_torch(tg[a:a + per], dtype=wp.transform), wp.from_torch(pts, dtype=wp.transform),
                              *self.consts, wp.from_torch(o)], device=self.wdev, stream=self._stream())
        return out

    separations = fast_separations

    def pair_transforms(self, tg, tp):
        """Separations (B,) of peg transforms tp from hole transforms tg (B, 7 each: p, quaternion xyzw)."""
        out = torch.empty(len(tg), dtype=torch.float32, device=self.device)
        wp.launch(_sep_pairs, dim=len(tg), inputs=[wp.from_torch(tg.contiguous(), dtype=wp.transform),
                                                    wp.from_torch(tp.contiguous(), dtype=wp.transform), *self.consts,
                                                    wp.from_torch(out)], device=self.wdev, stream=self._stream())
        return out

    def pair_separations(self, g, poses):
        """Separations (B,) of peg pose b (B, 7: mm, wxyz) from the hole at g[b] (B, 6)."""
        g = torch.as_tensor(g, dtype=torch.float32, device=self.device)
        poses = torch.as_tensor(poses, dtype=torch.float32, device=self.device)
        return self.pair_transforms(self.transforms_g(g), self.transforms_p(poses))

    def guarded(self, g, start, d, travel, tol=1e-4, iters=400):
        """Guarded moves of pegs from start poses (B, 7: mm, wxyz) along unit directions d (B, 3), robot frame,
        against holes at g (B, 6). Returns (travel to contact (B,), contact (B,) bool); no contact if the start
        already touches or penetrates, or nothing is met within travel."""
        tg = self.transforms_g(torch.as_tensor(g, dtype=torch.float32, device=self.device))
        tp = self.transforms_p(torch.as_tensor(start, dtype=torch.float32, device=self.device))
        d = torch.as_tensor(d, dtype=torch.float32, device=self.device).contiguous()
        s = torch.empty(len(tg), dtype=torch.float32, device=self.device)
        hit = torch.empty(len(tg), dtype=torch.int32, device=self.device)
        wp.launch(_guarded, dim=len(tg), inputs=[wp.from_torch(tg, dtype=wp.transform),
                                                  wp.from_torch(tp, dtype=wp.transform),
                                                  wp.from_torch(d, dtype=wp.vec3), float(travel), float(tol), iters,
                                                  *self.consts, wp.from_torch(s), wp.from_torch(hit)],
                  device=self.wdev, stream=self._stream())
        return s, hit.bool()

    def rows(self, g, poses, h=0.01):
        """Jacobian rows (B, 6) of the separations of peg poses (B, 7: mm, wxyz) from holes at g (B, 6), in body-frame
        twists of g (g exp(xi), pose_identifiability.py's convention) per tolerance unit (TOL_SCALE), by central
        differences of step h tolerance units. Also the separations (B,)."""
        g = torch.as_tensor(g, dtype=torch.float32, device=self.device)
        tp = self.transforms_p(torch.as_tensor(poses, dtype=torch.float32, device=self.device))
        tg = self.transforms_g(g)
        B = len(tg)
        scale = torch.as_tensor(TOL_SCALE, dtype=torch.float32, device=self.device) * h
        xi = torch.cat([torch.diag(scale), -torch.diag(scale)])  # (12, 6): +-h along each axis
        half = xi[:, 3:] / 2
        dq = torch.cat([torch.sin(half.norm(dim=-1, keepdim=True)) * half / half.norm(dim=-1, keepdim=True).clamp(min=1e-12),
                        torch.cos(half.norm(dim=-1, keepdim=True))], -1)  # exp of the rotation part
        q = _quat_mul(tg[:, None, 3:].expand(B, 12, 4), dq[None].expand(B, 12, 4))
        t = tg[:, None, :3] + _quat_rotate(tg[:, None, 3:].expand(B, 12, 4), xi[None, :, :3].expand(B, 12, 3))
        sep = self.pair_transforms(torch.cat([t, q], -1).reshape(-1, 7), tp[:, None].expand(B, 12, 7).reshape(-1, 7))
        sep = sep.view(B, 12)
        return (sep[:, :6] - sep[:, 6:]) / (2 * h), self.pair_transforms(tg, tp)

"""Contact probing of the cylindrical peg and hole: a GPU separation model with the interface of pose_filters.py's
estimators, guarded probe moves, the probes' information, and pose errors.

World: the robot holds the peg, its pose known; the pose g (6: x, y, z mm, rotation vector deg) of the hole in the
robot's frame is unknown, uniform within +-PRIOR_BOUND per axis about the believed pose (the robot's frame is the
believed hole frame, as for the hook). Both parts are the solids of revolution of peg_hole_analytic.py (the hole's
square plate as a disc), so the hole's turn about its own axis (its y axis) is unobservable: 5 of g's 6 degrees of
freedom can be estimated, and errors are measured without it (axis_error).

Peg poses (k, 7: mm, wxyz): the peg frame's origin at the tip-face centre, its y axis up the peg, away from the tip
(the hole's y axis points out of the bore). Assembled, the peg frame sits at (0, BORE_FLOOR_Y, 0) in the hole frame.

Separation of a peg pose from the hole at g, the least of
  edges     the peg's tip and shoulder edge circles against the hole solid, and the hole's convex edge circles
            (bore rim, outer rim, step edge, plate edge) against the peg solid: peg_hole_analytic.py's contact
            circles, each sampled at N_COARSE angles and refined about its least sample;
  sides     side against side of the convex cylinders (peg tip and shaft against the hole's tube, base and plate):
            the distance of their axis segments minus the radii, where the closest points are interior to both.
            Skew cylinders touch along their sides, where no edge circle lies (a probe against the tube's outer
            wall); peg_hole_analytic.py leaves this out, since inside its insertion workspace it never happens.
Signed: < 0 interpenetrating. Exact up to the circle sampling (check_model: within ~1e-3 mm of the analytic model
where that applies, and of a dense surface sampling where it does not).

Probes: a guarded move of the peg, held upright in the believed frame, along a straight line until it first touches
the true hole (sphere tracing on the separation, which falls at most 1 mm per mm of travel). An action (ACTION_LO
.. ACTION_HI) aims the tip-face centre at (rho cos phi, y, rho sin phi) of the believed frame, approaching from
elevation theta (0 horizontal, towards the axis; 90 deg straight down): start BACK mm before the aim point, travel
up to 2 BACK.

Information: Jacobian rows of the separation in body-frame twists of g (pose_identifiability.py's convention, g
exp(xi)), per tolerance unit (TOL_SCALE: TOL mm, TOL deg), by autograd at the argmin of each term.
"""

import math

import numpy as np
import torch

from contact_gpu import rotvec_to_matrix
from peg_hole_analytic import HOLE_BOXES, PEG_BOXES, TIP_R, TIP_LEN, SHOULDER_R, BORE_R, TOP_R, Y_TOP, Y_FLOOR
from peg_hole_model import HOLE_PLATE, HOLE_RINGS, PEG_CYLINDERS, PEG_TIP_Y

PRIOR_BOUND = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0])  # mm, deg
TOL = (0.5, 1.0)  # correct: the bore entry within 0.5 mm per axis, the axis within 1 deg (the clearance is 0.5 mm)
TOL_SCALE = np.array([TOL[0]] * 3 + [math.radians(TOL[1])] * 3)  # one tolerance unit as a twist (mm, rad)
ENTRY = np.array([0.0, Y_TOP, 0.0])  # the bore entry's centre, hole frame: where errors are measured
BACK = 15.0  # mm: a probe starts this far before its aim point and travels up to twice it
ACTION_LO = np.array([0.0, -math.pi, 5.0, 0.0])  # rho mm, phi rad, y mm, theta rad
ACTION_HI = np.array([45.0, math.pi, 100.0, math.pi / 2])

STEP_Y, STEP_R = HOLE_RINGS[1][1], HOLE_RINGS[1][3]
PLATE_Y, PLATE_R = HOLE_PLATE[1], HOLE_PLATE[2]
PEG_CIRCLES = [(0.0, TIP_R), (TIP_LEN, SHOULDER_R)]  # (lambda from the tip face, radius)
HOLE_CIRCLES = [(Y_TOP, BORE_R), (Y_TOP, TOP_R), (STEP_Y, STEP_R), (PLATE_Y, PLATE_R)]  # (y, radius)
SHAFT_LEN = PEG_TIP_Y - PEG_CYLINDERS[1][0]  # lambda of the shaft's top
PEG_SIDES = [(0.0, TIP_LEN, TIP_R), (TIP_LEN, SHAFT_LEN, SHOULDER_R)]  # convex peg sides: (lambda0, lambda1, r)
HOLE_SIDES = [(HOLE_RINGS[2][0], Y_TOP, TOP_R), (HOLE_RINGS[0][0], STEP_Y, STEP_R), (0.0, PLATE_Y, PLATE_R)]
N_COARSE, N_FINE = 64, 16


def sd_boxes(r, y, boxes):
    """Signed distance in the (radius, height) plane to a union of rectangles boxes (B, 4: r0, r1, y0, y1)."""
    cr, hr = (boxes[:, 0] + boxes[:, 1]) / 2, (boxes[:, 1] - boxes[:, 0]) / 2
    cy, hy = (boxes[:, 2] + boxes[:, 3]) / 2, (boxes[:, 3] - boxes[:, 2]) / 2
    dx = (r[..., None] - cr).abs() - hr
    dy = (y[..., None] - cy).abs() - hy
    out = torch.hypot(dx.clamp(min=0), dy.clamp(min=0)) + torch.maximum(dx, dy).clamp(max=0)
    return out.amin(-1)


def _refine(f, n, idx_coarse):
    """Angles (..., N_FINE) about each coarse argmin: one coarse step either side."""
    step = 2 * math.pi / n
    return (idx_coarse[..., None] * step + torch.linspace(-step, step, N_FINE, device=idx_coarse.device))


def _parabola(v):
    """Least of samples v (..., m) with a parabolic correction about the least one (convex triples only)."""
    i = v.argmin(-1, keepdim=True)
    f0 = v.gather(-1, i)
    fm = v.gather(-1, (i - 1).clamp(min=0))
    fp = v.gather(-1, (i + 1).clamp(max=v.shape[-1] - 1))
    den = fm - 2 * f0 + fp
    corr = torch.where(den > 1e-9, (fp - fm) ** 2 / (8 * den.clamp(min=1e-9)), torch.zeros_like(den))
    return (f0 - corr.clamp(max=(torch.minimum(fm, fp) - f0).clamp(min=0))).squeeze(-1)


class PegHoleModel:
    """Separations of peg poses from the hole at many poses at once (module docstring)."""

    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        f = dict(dtype=torch.float32, device=self.device)
        self.hole_boxes = torch.as_tensor(HOLE_BOXES, **f)
        self.peg_boxes = torch.as_tensor(PEG_BOXES, **f)
        s = torch.arange(N_COARSE, **f) * (2 * math.pi / N_COARSE)
        self.cs, self.sn = torch.cos(s), torch.sin(s)

    def hook_points(self, poses):
        """Peg poses (k, 7: mm, wxyz) in the robot's frame -> (k, 2, 3): tip-face centre, unit axis up the peg."""
        poses = torch.as_tensor(np.asarray(poses), dtype=torch.float32, device=self.device)
        from contact_gpu import quat_to_matrix
        R = quat_to_matrix(poses[:, 3:])
        return torch.stack([poses[:, :3], R[:, :, 1]], 1)

    def separations(self, g, pts, chunk=2 ** 18):
        """Separations (N, k) mm of peg samples pts (k, 2, 3) (hook_points) from holes at poses g (N, 6: mm,
        rotation vector deg, torch). Differentiable in g."""
        R = rotvec_to_matrix(torch.deg2rad(g[:, 3:]))
        per = max(1, chunk // max(1, len(pts)))
        return torch.cat([self.separations_rt(R[a:a + per], g[a:a + per, :3], pts[None, :, 0], pts[None, :, 1])
                          for a in range(0, len(g), per)])

    def fast_separations(self, g, pts, top=None, chunk=2 ** 18, shift=None):
        assert shift is None, "the min-bias correction is not supported"
        with torch.no_grad():
            return self.separations(g, pts, chunk)

    def separations_rt(self, R, t, p, a):
        """Separations (N, k) of pegs with tip centres p and axes a (N or 1, k, 3), robot frame, from holes with
        orientations R (N, 3, 3) and positions t (N, 3)."""
        c = torch.einsum("nba,nkb->nka", R, p - t[:, None])  # tip centre in the hole frame
        u = torch.einsum("nba,nkb->nka", R, a.expand(len(R), -1, -1))
        u = u / u.norm(dim=-1, keepdim=True)
        helper = torch.where((u[..., :1].abs() < 0.9), torch.tensor([1.0, 0, 0], device=u.device),
                             torch.tensor([0, 0, 1.0], device=u.device))
        e1 = helper - (helper * u).sum(-1, keepdim=True) * u
        e1 = e1 / e1.norm(dim=-1, keepdim=True)
        e2 = torch.cross(u, e1, dim=-1)
        terms = []
        for lam, rad in PEG_CIRCLES:  # peg edge circles in the hole solid
            def peg_circle(cs, sn):
                q = (c + lam * u)[..., None, :] + rad * (cs[..., None] * e1[..., None, :] + sn[..., None] * e2[..., None, :])
                return sd_boxes(torch.hypot(q[..., 0], q[..., 2]), q[..., 1], self.hole_boxes)
            terms.append(self._circle_min(peg_circle))
        for yh, rad in HOLE_CIRCLES:  # hole edge circles in the peg solid
            def hole_circle(cs, sn):
                q = torch.stack([rad * cs, torch.full_like(cs, yh), rad * sn], -1)
                v = q - c[..., None, :]
                lam = (v * u[..., None, :]).sum(-1)
                w = (v - lam[..., None] * u[..., None, :]).norm(dim=-1)
                return sd_boxes(w, lam, self.peg_boxes)
            terms.append(self._circle_min(hole_circle))
        uy = u[..., 1]
        den = u[..., 0] ** 2 + u[..., 2] ** 2  # 1 - uy^2, without the cancellation
        for l0, l1, rp in PEG_SIDES:  # convex sides on convex sides
            lam = -(u[..., 0] * c[..., 0] + u[..., 2] * c[..., 2]) / den.clamp(min=1e-12)  # closest to the hole axis
            lam_c = lam.clamp(l0, l1)
            for y0, y1, rh in HOLE_SIDES:
                yy = c[..., 1] + lam_c * uy
                q = c + lam_c[..., None] * u
                dist = torch.hypot(q[..., 0], q[..., 2])
                ok = (lam > l0) & (lam < l1) & (yy > y0) & (yy < y1) & (dist > rh) & (den > 1e-6)
                terms.append(torch.where(ok, dist - rp - rh, torch.full_like(dist, math.inf)))
        return torch.stack(terms, -1).amin(-1)

    def _circle_min(self, fn):
        """Least of fn over a circle's angle: N_COARSE samples, then N_FINE about the least one, parabolic."""
        coarse = fn(self.cs, self.sn)
        i = coarse.argmin(-1)
        s = _refine(coarse, N_COARSE, i)
        return _parabola(fn(torch.cos(s), torch.sin(s)))

    def rows(self, g, p, a):
        """Jacobian rows (N, k, 6) of the separations of pegs (p, a: N, k, 3, robot frame) from holes at g (N, 6),
        in body-frame twists of g per tolerance unit (TOL_SCALE), by autograd. Also the separations (N, k)."""
        g = torch.as_tensor(g, dtype=torch.float32, device=self.device)
        N, k = p.shape[:2]
        R0 = rotvec_to_matrix(torch.deg2rad(g[:, 3:]))
        xi = torch.zeros(N, k, 6, device=self.device, requires_grad=True)
        scale = torch.as_tensor(TOL_SCALE, dtype=torch.float32, device=self.device)
        x = xi * scale
        W = torch.zeros(N, k, 3, 3, device=self.device)
        W = W + torch.stack([torch.stack([torch.zeros_like(x[..., 3]), -x[..., 5], x[..., 4]], -1),
                             torch.stack([x[..., 5], torch.zeros_like(x[..., 3]), -x[..., 3]], -1),
                             torch.stack([-x[..., 4], x[..., 3], torch.zeros_like(x[..., 3])], -1)], -2)
        R = R0[:, None] @ (torch.eye(3, device=self.device) + W)  # first order: exact derivative at xi = 0
        t = g[:, None, :3] + torch.einsum("nab,nkb->nka", R0, x[..., :3])
        sep = self.separations_rt(R.reshape(-1, 3, 3), t.reshape(-1, 3), p.reshape(-1, 1, 3),
                                  a.reshape(-1, 1, 3)).view(N, k)
        J, = torch.autograd.grad(sep.sum(), xi)
        return J, sep.detach()


def action_lines(actions):
    """Actions (B, 4) in [-1, 1] -> (start tip centre (B, 3), unit direction (B, 3)) in the believed frame."""
    lo = torch.as_tensor(ACTION_LO, dtype=torch.float32, device=actions.device)
    hi = torch.as_tensor(ACTION_HI, dtype=torch.float32, device=actions.device)
    rho, phi, y, th = (lo + (actions.clamp(-1, 1) + 1) / 2 * (hi - lo)).unbind(-1)
    aim = torch.stack([rho * torch.cos(phi), y, rho * torch.sin(phi)], -1)
    d = torch.stack([-torch.cos(th) * torch.cos(phi), -torch.sin(th), -torch.cos(th) * torch.sin(phi)], -1)
    return aim - BACK * d, d


def guarded(model, g, start, d, travel=2 * BACK, tol=1e-4, iters=400):
    """Guarded moves of the upright peg from start along d (B, 3, robot frame) against holes at g (B, 6), all at
    once: (travel to first contact (B,), contact (B,) bool). No contact: the start already touches or penetrates,
    or nothing is met within travel."""
    with torch.no_grad():
        R = rotvec_to_matrix(torch.deg2rad(g[:, 3:]))
        a = torch.tensor([[[0.0, 1.0, 0.0]]], device=model.device)
        def sep(s):
            return model.separations_rt(R, g[:, :3], (start + s[:, None] * d)[:, None], a)[:, 0]
        s = torch.zeros(len(g), device=model.device)
        v = sep(s)
        live = v > tol
        start_ok = live.clone()
        for _ in range(iters):
            if not live.any():
                break
            s = torch.where(live, s + v.clamp(min=0) * 0.999 + 1e-5, s)
            v = torch.where(live, sep(s), v)
            live = live & (v > tol) & (s < travel)
        hit = start_ok & (v <= tol) & (s <= travel)
        return s, hit


MODES = ["in the bore", "on the rim", "on the step", "on the plate", "beside the tube", "beside the base",
         "beside the plate"]
SIDE_MODES = MODES[4:]  # the peg outside the hole, to its side, pressing on an outer wall


def _peg_surface(step=0.5):
    """Points on the peg's tip and shaft surfaces (peg frame: tip-face centre at the origin, axis +y)."""
    pts = []
    for lam0, lam1, r in PEG_SIDES:
        for lam in np.arange(lam0, lam1 + 1e-9, step):
            th = np.linspace(0, 2 * np.pi, max(8, int(2 * np.pi * r / step)), endpoint=False)
            pts.append(np.stack([r * np.cos(th), np.full_like(th, lam), r * np.sin(th)], 1))
    for lam, r0, r1 in [(0.0, 0.0, TIP_R), (TIP_LEN, TIP_R, SHOULDER_R)]:
        for r in np.arange(r0, r1 + 1e-9, step):
            th = np.linspace(0, 2 * np.pi, max(1, int(2 * np.pi * r / step)), endpoint=False)
            pts.append(np.stack([r * np.cos(th), np.full_like(th, lam), r * np.sin(th)], 1))
    return np.concatenate(pts)


def contact_modes(poses, g, device="cuda", points=False):
    """Contact mode (MODES index, (k,)) of upright-or-tilted peg poses (k, 7: mm, wxyz, robot frame) touching the hole
    at g (6): from the peg surface point closest to the hole (in the hole frame) and the hole's outward normal there:
    inside the bore radius below the rim, in the bore; else a normal mostly radial, beside the tube, base or plate
    by height; else mostly vertical, on the rim, step or plate. points: also that point's radius and height (k,), (k,)."""
    from scipy.spatial.transform import Rotation
    boxes = torch.as_tensor(HOLE_BOXES, dtype=torch.float32, device=device)
    surf = torch.as_tensor(_peg_surface(), dtype=torch.float32, device=device)
    Rg = Rotation.from_rotvec(np.deg2rad(g[3:]))
    R = torch.as_tensor((Rg.inv() * Rotation.from_quat(poses[:, 3:], scalar_first=True)).as_matrix(),
                        dtype=torch.float32, device=device)
    t = torch.as_tensor(Rg.inv().apply(poses[:, :3] - g[:3]), dtype=torch.float32, device=device)
    out, pts = [], []
    for a in range(0, len(poses), 64):
        q = torch.einsum("kab,nb->kna", R[a:a + 64], surf) + t[a:a + 64, None]
        r, y = torch.hypot(q[..., 0], q[..., 2]), q[..., 1]
        i = sd_boxes(r, y, boxes).argmin(1)
        rr, yy = r.gather(1, i[:, None])[:, 0], y.gather(1, i[:, None])[:, 0]
        h = 1e-3
        nr = sd_boxes(rr + h, yy, boxes) - sd_boxes(rr - h, yy, boxes)
        ny = sd_boxes(rr, yy + h, boxes) - sd_boxes(rr, yy - h, boxes)
        bore = (rr < BORE_R) & (yy < Y_TOP)
        side = nr.abs() >= ny.abs()
        height = torch.where(yy > STEP_Y, 0, torch.where(yy > PLATE_Y, 1, 2))
        mode = torch.where(bore, 0, torch.where(side, 4 + height, 1 + height))
        out.append(mode)
        pts.append(torch.stack([rr, yy], 1))
    modes = torch.cat(out).cpu().numpy() if out else np.zeros(0, int)
    if not points:
        return modes
    rr, yy = (torch.cat(pts).cpu().numpy().T if pts else np.zeros((2, 0)))
    return modes, rr, yy


def peg_poses(tip):
    """Upright peg poses (k, 7: mm, wxyz) with tip-face centres tip (k, 3)."""
    tip = np.asarray(tip, np.float64)
    return np.concatenate([tip, np.tile([1.0, 0.0, 0.0, 0.0], (len(tip), 1))], 1)


def axis_error(g_true, g_est):
    """Errors (..., 4) of estimates g_est of holes at g_true (..., 6): the true bore entry in the estimated hole frame
    minus its own position (x, y, z mm) and the angle between the axes (deg); the turn about the axis is left out."""
    from scipy.spatial.transform import Rotation
    g_true, g_est = np.atleast_2d(g_true), np.atleast_2d(g_est)
    Rt, Re = Rotation.from_rotvec(np.deg2rad(g_true[:, 3:])), Rotation.from_rotvec(np.deg2rad(g_est[:, 3:]))
    entry = Re.inv().apply(Rt.apply(ENTRY) + g_true[:, :3] - g_est[:, :3]) - ENTRY
    axes = np.einsum("ka,ka->k", Rt.apply([0.0, 1.0, 0.0]), Re.apply([0.0, 1.0, 0.0]))
    return np.concatenate([entry, np.degrees(np.arccos(np.clip(axes, -1, 1)))[:, None]], 1)


def within(err, tol=TOL):
    return np.all(np.abs(err[..., :3]) <= tol[0], -1) & (err[..., 3] <= tol[1])

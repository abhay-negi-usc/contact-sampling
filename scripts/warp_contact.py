"""Signed separation of two rigid meshes on the GPU with NVIDIA Warp: the contact model of the estimators
(pose_filters.py's interface: hook_points, fast_separations), probes and their information.

Each part's exact signed distance (BVH closest point, winding-number sign) on a grid of H mm, read trilinearly
(beyond its grid: CAP); each part's dense surface samples, plus samples along its sharp edges (dihedral angle
above SHARP_DEG), in 5 mm cells and 1 mm sub-cells. The separation of a pose is the least of the moving part's
samples in the fixed part's field and, two-sided, the fixed part's samples in the moving part's field (a sharp rim
between the other part's samples is then not missed), capped at CAP. A cell is skipped when its centre's distance
minus its radius cannot beat the best so far: a distance field is 1-Lipschitz. (The hook/eyelet prototype of this,
one-sided: ~2.2M poses/s, within 0.008 mm of the exact mesh distance; see check_model for this one.)

Poses: the fixed part at g (N, 6: mm, rotation vector deg) in the robot's frame (the estimated pose), the moving
part's samples (k, 7: mm, quaternion wxyz) in the robot's frame (the recorded poses). Each mesh is given in its
part's own frame.
"""

import math

import numpy as np
import torch
import trimesh
import warp as wp

CAP = 5.0  # mm: separations are capped here
SLACK = 0.01
SHARP_DEG = 30.0

wp.init()


@wp.struct
class Field:
    grid: wp.array3d(dtype=float)
    origin: wp.vec3
    inv_h: float


@wp.struct
class Samples:
    c1: wp.array(dtype=wp.vec3)
    r1: wp.array(dtype=float)
    s1: wp.array(dtype=int)
    e1: wp.array(dtype=int)
    c2: wp.array(dtype=wp.vec3)
    r2: wp.array(dtype=float)
    s2: wp.array(dtype=int)
    e2: wp.array(dtype=int)
    pts: wp.array(dtype=wp.vec3)


@wp.kernel
def _sdf_grid(mesh: wp.uint64, origin: wp.vec3, h: float, cap: float, out: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    p = origin + wp.vec3(float(i) * h, float(j) * h, float(k) * h)
    q = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0e6)
    d = cap
    if q.result:
        d = q.sign * wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v))
    out[i, j, k] = wp.min(d, cap)


@wp.func
def _sdf_at(f: Field, p: wp.vec3, cap: float):
    g = (p - f.origin) * f.inv_h
    if g[0] < 0.0 or g[1] < 0.0 or g[2] < 0.0:
        return cap
    i = int(g[0])
    j = int(g[1])
    k = int(g[2])
    if i >= f.grid.shape[0] - 1 or j >= f.grid.shape[1] - 1 or k >= f.grid.shape[2] - 1:
        return cap
    fx = g[0] - float(i)
    fy = g[1] - float(j)
    fz = g[2] - float(k)
    c00 = f.grid[i, j, k] * (1.0 - fx) + f.grid[i + 1, j, k] * fx
    c10 = f.grid[i, j + 1, k] * (1.0 - fx) + f.grid[i + 1, j + 1, k] * fx
    c01 = f.grid[i, j, k + 1] * (1.0 - fx) + f.grid[i + 1, j, k + 1] * fx
    c11 = f.grid[i, j + 1, k + 1] * (1.0 - fx) + f.grid[i + 1, j + 1, k + 1] * fx
    return (c00 * (1.0 - fy) + c10 * fy) * (1.0 - fz) + (c01 * (1.0 - fy) + c11 * fy) * fz


@wp.func
def _least(f: Field, s: Samples, R: wp.mat33, t: wp.vec3, best: float, cap: float, slack: float):
    """Least field value over the samples s moved by (R, t), pruned against best."""
    for a in range(s.c1.shape[0]):
        if _sdf_at(f, R * s.c1[a] + t, cap) - s.r1[a] - slack < best:
            for b in range(s.s1[a], s.e1[a]):
                if _sdf_at(f, R * s.c2[b] + t, cap) - s.r2[b] - slack < best:
                    for c in range(s.s2[b], s.e2[b]):
                        best = wp.min(best, _sdf_at(f, R * s.pts[c] + t, cap))
    return best


@wp.func
def _relative(g: wp.transform, p: wp.transform):
    """Moving part's pose p in the frame of the fixed part at g."""
    return wp.transform_multiply(wp.transform_inverse(g), p)


@wp.func
def _separation(rel: wp.transform, fixed: Field, fixed_s: Samples, moving: Field, moving_s: Samples,
                two_sided: int, cap: float, slack: float):
    R = wp.quat_to_matrix(wp.transform_get_rotation(rel))
    t = wp.transform_get_translation(rel)
    best = _least(fixed, moving_s, R, t, cap, cap, slack)
    if two_sided != 0:
        Ri = wp.transpose(R)
        best = _least(moving, fixed_s, Ri, -(Ri * t), best, cap, slack)
    return best


@wp.kernel
def _sep_grid(g: wp.array(dtype=wp.transform), p: wp.array(dtype=wp.transform), fixed: Field, fixed_s: Samples,
              moving: Field, moving_s: Samples, two_sided: int, cap: float, slack: float,
              out: wp.array2d(dtype=float)):
    n, k = wp.tid()
    out[n, k] = _separation(_relative(g[n], p[k]), fixed, fixed_s, moving, moving_s, two_sided, cap, slack)


@wp.kernel
def _sep_pairs(g: wp.array(dtype=wp.transform), p: wp.array(dtype=wp.transform), fixed: Field, fixed_s: Samples,
               moving: Field, moving_s: Samples, two_sided: int, cap: float, slack: float,
               out: wp.array(dtype=float)):
    n = wp.tid()
    out[n] = _separation(_relative(g[n], p[n]), fixed, fixed_s, moving, moving_s, two_sided, cap, slack)


@wp.kernel
def _guarded(g: wp.array(dtype=wp.transform), p: wp.array(dtype=wp.transform), d: wp.array(dtype=wp.vec3),
             travel: float, tol: float, iters: int, fixed: Field, fixed_s: Samples, moving: Field,
             moving_s: Samples, two_sided: int, cap: float, slack: float, s_out: wp.array(dtype=float),
             hit: wp.array(dtype=int)):
    """Sphere tracing of the moving part from p along d (robot frame) to the first contact with the fixed part."""
    n = wp.tid()
    q = wp.transform_get_rotation(p[n])
    p0 = wp.transform_get_translation(p[n])
    s = float(0.0)
    v = _separation(_relative(g[n], p[n]), fixed, fixed_s, moving, moving_s, two_sided, cap, slack)
    ok = int(0)
    if v > tol:
        for _ in range(iters):
            s = s + wp.max(v, 0.0) * 0.999 + 1.0e-5
            if s > travel:
                break
            v = _separation(_relative(g[n], wp.transform(p0 + s * d[n], q)), fixed, fixed_s, moving, moving_s,
                            two_sided, cap, slack)
            if v <= tol:
                ok = 1
                break
    s_out[n] = s
    hit[n] = ok


def sharp_edge_points(mesh, step, sharp_deg=SHARP_DEG):
    """Points every step mm along the mesh's edges whose faces meet at more than sharp_deg."""
    sharp = mesh.face_adjacency_angles > np.radians(sharp_deg)
    edges = mesh.vertices[mesh.face_adjacency_edges[sharp]]
    out = []
    for a, b in edges:
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
        out.append(a + np.linspace(0, 1, n)[:, None] * (b - a))
    return np.concatenate(out) if out else np.zeros((0, 3))


def hierarchy(P):
    """Samples P sorted into 5 mm cells and 1 mm sub-cells: (P, c1, r1, s1, e1, c2, r2, s2, e2)."""
    k2 = np.floor(P / 1.0).astype(np.int64)
    k1 = np.floor(k2 / 5.0).astype(np.int64)
    order = np.lexsort((k2[:, 2], k2[:, 1], k2[:, 0], k1[:, 2], k1[:, 1], k1[:, 0]))
    P, k1, k2 = P[order], k1[order], k2[order]
    s2 = np.flatnonzero(np.r_[True, (np.diff(k2, axis=0) != 0).any(1)])
    e2 = np.r_[s2[1:], len(P)]
    c2 = np.array([P[a:b].mean(0) for a, b in zip(s2, e2)])
    r2 = np.array([np.linalg.norm(P[a:b] - c, axis=1).max() for a, b, c in zip(s2, e2, c2)])
    g1 = k1[s2]
    s1 = np.flatnonzero(np.r_[True, (np.diff(g1, axis=0) != 0).any(1)])
    e1 = np.r_[s1[1:], len(s2)]
    c1, r1 = [], []
    for a, b in zip(s1, e1):
        pp = P[s2[a]:e2[b - 1]]
        c = pp.mean(0)
        c1.append(c)
        r1.append(np.linalg.norm(pp - c, axis=1).max())
    return P, np.array(c1), np.array(r1), s1, e1, c2, r2, s2, e2


def quat_from_rotvec_deg(rv):
    """Quaternions (N, 4: x, y, z, w) of rotation vectors (N, 3) deg, torch."""
    th = torch.deg2rad(rv.norm(dim=-1, keepdim=True))
    axis = rv / rv.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.cat([axis * torch.sin(th / 2), torch.cos(th / 2)], -1)


class WarpContactModel:
    """Separations of a moving part (samples: recorded poses) from a fixed part at many poses (module docstring)."""

    def __init__(self, fixed_mesh, moving_mesh, h=0.1, n_fixed=300000, n_moving=200000, edge_step=0.05,
                 margin=6.0, moving_box=None, two_sided=True, device="cuda", seed=0):
        """moving_box: (lo, hi) (3,) mm of the moving part's grid, its own frame (default: its bounds + margin);
        its field reads CAP outside, where the other direction still sees contacts."""
        self.device = torch.device(device)
        self.wdev = "cuda:0" if self.device.type == "cuda" else "cpu"
        self.two_sided = int(two_sided)
        self.meshes = {}
        self.fields, self.samples = [], []
        for mesh, n, box in ((fixed_mesh, n_fixed, None), (moving_mesh, n_moving, moving_box)):
            wm = wp.Mesh(points=wp.array(mesh.vertices, dtype=wp.vec3, device=self.wdev),
                         indices=wp.array(mesh.faces.flatten().astype(np.int32), dtype=int, device=self.wdev),
                         support_winding_number=True)
            self.meshes[len(self.meshes)] = wm
            lo, hi = (mesh.bounds[0] - margin, mesh.bounds[1] + margin) if box is None else map(np.asarray, box)
            shape = tuple(int(v) for v in np.ceil((hi - lo) / h).astype(int) + 1)
            grid = wp.zeros(shape, dtype=float, device=self.wdev)
            wp.launch(_sdf_grid, dim=shape, inputs=[wm.id, wp.vec3(*lo), float(h), CAP, grid], device=self.wdev)
            f = Field()
            f.grid, f.origin, f.inv_h = grid, wp.vec3(*lo), 1.0 / h
            self.fields.append(f)
            P = np.concatenate([trimesh.sample.sample_surface_even(mesh, n, seed=seed)[0],
                                sharp_edge_points(mesh, edge_step)])
            P, c1, r1, s1, e1, c2, r2, s2, e2 = hierarchy(P)
            s = Samples()
            arr = lambda x, dt: wp.array(np.ascontiguousarray(x), dtype=dt, device=self.wdev)
            s.c1, s.r1, s.s1, s.e1 = arr(c1, wp.vec3), arr(r1.astype(np.float32), float), \
                arr(s1.astype(np.int32), int), arr(e1.astype(np.int32), int)
            s.c2, s.r2, s.s2, s.e2 = arr(c2, wp.vec3), arr(r2.astype(np.float32), float), \
                arr(s2.astype(np.int32), int), arr(e2.astype(np.int32), int)
            s.pts = arr(P, wp.vec3)
            self.samples.append(s)
        wp.synchronize()
        self.n_samples = [s.pts.shape[0] for s in self.samples]
        self.grid_shapes = [f.grid.shape for f in self.fields]

    def _args(self):
        return [self.fields[0], self.samples[0], self.fields[1], self.samples[1], self.two_sided, CAP, SLACK]

    @staticmethod
    def transforms_g(g):
        """Fixed-part poses g (N, 6: mm, rotation vector deg, torch) -> (N, 7) transforms (p, quaternion xyzw)."""
        g = torch.as_tensor(g, dtype=torch.float32)
        return torch.cat([g[:, :3], quat_from_rotvec_deg(g[:, 3:])], -1).contiguous()

    @staticmethod
    def transforms_p(poses):
        """Sample poses (k, 7: mm, wxyz) -> (k, 7) transforms (p, quaternion xyzw)."""
        poses = torch.as_tensor(poses, dtype=torch.float32)
        return torch.cat([poses[:, :3], poses[:, 4:], poses[:, 3:4]], -1).contiguous()

    def hook_points(self, poses):
        """Recorded poses (k, 7: mm, wxyz) in the form fast_separations takes."""
        return self.transforms_p(torch.as_tensor(np.asarray(poses), dtype=torch.float32)).to(self.device)

    def fast_separations(self, g, pts, top=None, chunk=2 ** 22, shift=None):
        """Separations (N, k) mm of samples pts (hook_points) from the fixed part at poses g (N, 6, torch)."""
        assert shift is None, "the min-bias correction is not supported"
        tg = self.transforms_g(g.to(self.device))
        out = torch.empty(len(tg), len(pts), dtype=torch.float32, device=self.device)
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None
        per = max(1, chunk // max(1, len(pts)))
        for a in range(0, len(tg), per):
            o = out[a:a + per]
            wp.launch(_sep_grid, dim=(len(o), len(pts)),
                      inputs=[wp.from_torch(tg[a:a + per], dtype=wp.transform), wp.from_torch(pts, dtype=wp.transform),
                              *self._args(), wp.from_torch(o)], device=self.wdev, stream=stream)
        return out

    separations = fast_separations

    def pair_separations(self, g, poses):
        """Separations (B,) of sample pose b (B, 7: mm, wxyz, torch) from the fixed part at g[b] (B, 6)."""
        tg, tp = self.transforms_g(g.to(self.device)), self.transforms_p(poses.to(self.device))
        out = torch.empty(len(tg), dtype=torch.float32, device=self.device)
        wp.launch(_sep_pairs, dim=len(tg), inputs=[wp.from_torch(tg, dtype=wp.transform),
                                                    wp.from_torch(tp, dtype=wp.transform), *self._args(),
                                                    wp.from_torch(out)],
                  device=self.wdev, stream=wp.stream_from_torch(torch.cuda.current_stream(self.device)))
        return out

    def guarded(self, g, start, d, travel, tol=1e-4, iters=400):
        """Guarded moves: the moving part from start poses (B, 7: mm, wxyz) along unit directions d (B, 3), robot
        frame, against the fixed part at g (B, 6), until the separation falls to tol (sphere tracing). Returns
        (travel to contact (B,), contact (B,) bool); no contact if the start already touches or nothing is met."""
        tg = self.transforms_g(torch.as_tensor(g, dtype=torch.float32).to(self.device))
        tp = self.transforms_p(torch.as_tensor(start, dtype=torch.float32).to(self.device))
        d = torch.as_tensor(d, dtype=torch.float32, device=self.device).contiguous()
        s = torch.empty(len(tg), dtype=torch.float32, device=self.device)
        hit = torch.empty(len(tg), dtype=torch.int32, device=self.device)
        wp.launch(_guarded, dim=len(tg), inputs=[wp.from_torch(tg, dtype=wp.transform),
                                                  wp.from_torch(tp, dtype=wp.transform),
                                                  wp.from_torch(d, dtype=wp.vec3), float(travel), float(tol), iters,
                                                  *self._args(), wp.from_torch(s), wp.from_torch(hit)],
                  device=self.wdev, stream=wp.stream_from_torch(torch.cuda.current_stream(self.device)))
        return s, hit.bool()

    def exact(self, g, poses, n_moving=None):
        """Reference: exact mesh distances (BVH) of every sample of each part to the other part, without fields or
        pruning (slow): separations (B,) of pairs (g[b], poses[b]) as in pair_separations."""
        from scipy.spatial.transform import Rotation
        out = []
        for gb, pb in zip(np.asarray(g, np.float64), np.asarray(poses, np.float64)):
            Rg, Rp = Rotation.from_rotvec(np.deg2rad(gb[3:])), Rotation.from_quat(pb[3:], scalar_first=True)
            rel_R, rel_t = Rg.inv() * Rp, Rg.inv().apply(pb[:3] - gb[:3])
            best = CAP
            for side in range(1 + self.two_sided):
                pts = self.samples[1 - side].pts.numpy().astype(np.float64)
                x = rel_R.apply(pts) + rel_t if side == 0 else rel_R.inv().apply(pts - rel_t)
                best = min(best, float(_exact_least(self.meshes[side], x, self.wdev)))
            out.append(best)
        return np.array(out)


@wp.kernel
def _exact_points(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    q = wp.mesh_query_point_sign_winding_number(mesh, x[i], 1.0e6)
    out[i] = 1.0e6
    if q.result:
        out[i] = q.sign * wp.length(x[i] - wp.mesh_eval_position(mesh, q.face, q.u, q.v))


def _exact_least(mesh, x, dev):
    xs = wp.array(x.astype(np.float32), dtype=wp.vec3, device=dev)
    out = wp.zeros(len(x), dtype=float, device=dev)
    wp.launch(_exact_points, dim=len(x), inputs=[mesh.id, xs, out], device=dev)
    return out.numpy().min()


ASSET = "/home/rp/abhay_ws/contact-sampling/assets/cylinder/"


def peg_hole_model(h=0.1, **kw):
    """The cylindrical peg (moving) and hole (fixed) STLs. Hole frame: the STL's (axis +y, bore opening at
    y = 75). Peg frame: origin at the tip-face centre, +y up the peg away from the tip (the STL turned 180 deg
    about x, tip at the origin); its field covers the tip and shaft (the flange's samples still meet the hole's
    field)."""
    hole = trimesh.load(ASSET + "cylinder_real_hole.stl")
    peg = trimesh.load(ASSET + "cylinder_real_peg.stl")
    tip_y = float(peg.bounds[1][1])
    peg.apply_transform(trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]))
    peg.apply_translation([0.0, tip_y, 0.0])
    box = (np.array([-23.5, -6.0, -23.5]), np.array([23.5, 81.5, 23.5]))
    return WarpContactModel(hole, peg, h=h, moving_box=box, **kw)

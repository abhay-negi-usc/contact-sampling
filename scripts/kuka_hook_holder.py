#!/usr/bin/env python3
"""The hook's holder on the KUKA cell's flange, which the cell sims and the table check did not model (user,
2026-11-04): a collar round the hook's shaft, 13.0 mm across and 12.75 mm high, its lower face 39.8 mm above the
crook's outside bottom; above it the adapter, 80 mm across, on the flange axis up to the flange face.

Both are cylinders in the flange frame. The collar follows the CAD shaft's axis (hook frame x = -3.06 + 0.0241 z,
y = 0: 1.4 deg off the hook's z). The adapter reaches --adapter-mm below the flange face, by default down to the
collar's top (65 mm on this mount). The robot's own runs say an 80 mm adapter cannot reach that far (`audit`). At
real contacts the measured poses put the hook at most 2.5 mm into the CAD eyelet (the arm's elasticity and the
calibration), but such an adapter would sit 5-20 mm inside it: in campaign_v7/20261104_064707_unc5 trial 7 the
eyelet's top passed 20 mm inside its wall, 40-49 mm below the flange, at 8 N, and the trial assembled. Ending 40 mm
below the flange, it overlaps by at most 1.0 mm (one trial).

The collar matters on this cell. In the 100-trial exact campaign (campaign_v7/20261103_032703) it overlaps the
eyelet's top bar in 90 trials (up to 2.6 mm, as the hook's own contacts), where the policy lays the hook nearly flat
(pitch 85-88 deg) with the crook 41-50 mm to the side and the shaft across the bar. Where only the collar overlaps,
the robot reads >= 6 N in 17% / 41% / 70% of settled samples (exact, the two +-5 mm runs), against 6% / 7% / 11%
with the collar 0-3 mm short. The reference paths keep it >= 7 mm clear. In Newton (newton_v7/holder_ab_20261104_*)
the policy brings the collar onto the bar in 56 of 100 exact trials and assembles all 100, as without the holder.

    audit RUN_DIR...                  the holder's and the hook's clearance to the eyelet and the table along
                                      recorded episodes (robot or Newton), against the measured contact force
    newton [--adapter-mm L] ARGS...   kuka_hook_newton.py run ARGS with the holder as SDF colliders on the flange
                                      and in the table clearance

newton adds the holder from outside, leaving kuka_hook_newton.py unchanged: the holder's meshes go on the body that
receives the shape labelled "hook", and D.Clearance gains the holder's rims (a cylinder's lowest point lies on one).
kuka_hook_newton_view.py draws the holder itself (its --adapter-mm, --no-holder).

    /media/rp/Elements1/abhay_ws/envs/newton_hook/bin/python kuka_hook_holder.py newton --adapter-mm 40 \
        --flange-to-hook -22.13 -22.13 112.24 0 180 0 --success-flange ... --cases 0-99 --fast --live-view off
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import kuka_hook_deploy as D

CROOK_WIRE_MM = 5.26  # the hook's origin (inside of the crook) above the crook's outside bottom (hardware_v7.sh HZ)
SHAFT_X0_MM, SHAFT_DXDZ = -3.060, 0.02413  # the CAD shaft's axis in the hook frame (cross-sections at z 28-67 mm)
COLLAR_D_MM, COLLAR_H_MM, COLLAR_BOTTOM_MM = 13.0, 12.75, 39.8  # bottom: above the crook's outside bottom
ADAPTER_D_MM = 80.0
COLOUR = (0.35, 0.35, 0.38)
PARTS = Path(__file__).resolve().parents[1] / "assets" / "hook"
INCH, HOOK_YAW_DEG, EYELET_YAW_DEG = 0.0254, 180.0, 90.0  # hook_eyelet_model's


def cylinders(T_fh, adapter_mm=None):
    """The holder as [(name, end a, end b, radius)] in the flange frame (m). adapter_mm: how far the adapter reaches
    below the flange face (None: down to the collar's top)."""
    def shaft(z_mm):
        return T_fh[:3, :3] @ (np.array([SHAFT_X0_MM + SHAFT_DXDZ * z_mm, 0.0, z_mm]) * 1e-3) + T_fh[:3, 3]
    z0 = COLLAR_BOTTOM_MM - CROOK_WIRE_MM
    a, b = shaft(z0), shaft(z0 + COLLAR_H_MM)
    L = b[2] if adapter_mm is None else adapter_mm * 1e-3
    return [("collar", a, b, COLLAR_D_MM / 2e3), ("adapter", np.array([0.0, 0.0, L]), np.zeros(3), ADAPTER_D_MM / 2e3)]


def rims(cyls, n=360):
    """Points on every cylinder's two rims (flange frame, m)."""
    out = []
    for _, a, b, r in cyls:
        ax = (b - a) / np.linalg.norm(b - a)
        u = np.cross(ax, [1.0, 0.0, 0.0] if abs(ax[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(ax, u)
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)
        out += [a + ring, b + ring]
    return np.concatenate(out)


def tri_mesh(a, b, r, edge=1e-3):
    """A cylinder as a closed triangle mesh, its edges <= edge (m) so that SDF contact samples its faces (None: as
    few triangles as drawing needs)."""
    import trimesh
    if edge is None:
        return trimesh.creation.cylinder(radius=r, segment=np.stack([a, b]), sections=96)
    m = trimesh.creation.cylinder(radius=r, segment=np.stack([a, b]), sections=max(32, int(2 * np.pi * r / edge)))
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=edge)
    return trimesh.Trimesh(v, f, process=True)


def patch_clearance(adapter_mm):
    """D.Clearance with the holder's rims among the hook's points (the table check)."""
    init = D.Clearance.__init__

    def __init__(self, points, T_fh, table_mm):
        init(self, points, T_fh, table_mm)
        self.hook_f = np.vstack([self.hook_f, rims(cylinders(T_fh, adapter_mm))])

    D.Clearance.__init__ = __init__


def newton_meshes(T_fh, adapter_mm, edge=1e-3):
    """[(name, newton.Mesh)] of the holder in the flange frame (tri_mesh's edge)."""
    import newton
    out = []
    for name, a, b, r in cylinders(T_fh, adapter_mm):
        m = tri_mesh(a, b, r, edge)
        out.append((name, newton.Mesh(m.vertices.astype(np.float32), np.asarray(m.faces, dtype=np.int32).reshape(-1))))
    return out


def patch_newton(adapter_mm, sdf_resolution):
    """Every Newton builder that adds the shape labelled "hook" (NewtonCell's) also adds the holder to its body."""
    import newton
    import warp as wp
    import kuka_hook_newton as N
    add = newton.ModelBuilder.add_shape_mesh

    def add_shape_mesh(self, body, *, label=None, cfg=None, xform=None, **kw):
        s = add(self, body, label=label, cfg=cfg, xform=xform, **kw)
        if label == "hook":
            for name, m in newton_meshes(N.tf_np(np.array(xform)), adapter_mm):
                m.build_sdf(max_resolution=sdf_resolution, narrow_band_range=(-0.002, 0.002), margin=cfg.gap)
                add(self, body, xform=wp.transform_identity(), mesh=m, cfg=cfg, label=f"holder_{name}")
            print(f"holder: collar and adapter ({'to the collar' if adapter_mm is None else f'{adapter_mm:g} mm'} "
                  f"below the flange) on the flange body", flush=True)
        return s

    newton.ModelBuilder.add_shape_mesh = add_shape_mesh


def cmd_newton(a, rest):
    import kuka_hook_newton as N
    patch_newton(a.adapter_mm, a.sdf_resolution)
    patch_clearance(a.adapter_mm)
    sys.argv = ["kuka_hook_newton.py", "run", *rest]
    N.main()


# ---------------------------------------------------------------- audit
def cmd_audit(a):
    import trimesh
    import warp as wp

    @wp.kernel
    def cylinder_sd(P: wp.array(dtype=wp.vec3), T: wp.array(dtype=wp.mat44), c0: wp.vec3, ax: wp.vec3, L: float,
                    r: float, out: wp.array(dtype=float)):
        i, j = wp.tid()
        q = wp.transform_point(T[i], P[j])
        v = q - c0
        h = wp.dot(v, ax)
        dr = wp.length(v - h * ax) - r
        da = wp.max(-h, h - L)
        d = wp.sqrt(wp.max(dr, 0.0) * wp.max(dr, 0.0) + wp.max(da, 0.0) * wp.max(da, 0.0))
        if dr <= 0.0 and da <= 0.0:
            d = wp.max(dr, da)
        wp.atomic_min(out, i, d)

    @wp.kernel
    def mesh_sd(mesh: wp.uint64, P: wp.array(dtype=wp.vec3), T: wp.array(dtype=wp.mat44), out: wp.array(dtype=float)):
        i, j = wp.tid()
        q = wp.transform_point(T[i], P[j])
        hit = wp.mesh_query_point_sign_winding_number(mesh, q, 50.0)  # the normal's sign flips at the thin edges
        if hit.result:
            wp.atomic_min(out, i, hit.sign * wp.length(q - wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)))

    def part(name, yaw):
        m = trimesh.load(PARTS / f"{name}.stl", force="mesh")
        m.vertices = m.vertices * INCH * 1e3 @ Rotation.from_euler("z", yaw, degrees=True).as_matrix().T
        return m

    wp.init()
    eye, hook = part("eyelet", EYELET_YAW_DEG), part("hook", HOOK_YAW_DEG)
    P_eye = wp.array(trimesh.sample.sample_surface(eye, 150000, seed=0)[0].astype(np.float32), dtype=wp.vec3)
    P_hook = trimesh.sample.sample_surface(hook, 30000, seed=1)[0]
    eye_mesh = wp.Mesh(points=wp.array(eye.vertices.astype(np.float32), dtype=wp.vec3),
                       indices=wp.array(eye.faces.astype(np.int32).ravel(), dtype=int))
    names = ["hook", "collar", "adapter"]
    for run in a.runs:
        rows, per_trial = [], []
        for f in sorted(glob.glob(f"{run}/episode_*.npz")):
            z = np.load(f)
            if "chunk_T" not in z.files:
                continue
            T_fh = z["T_fh"].copy()
            T_fh[:3, 3] *= 1e3
            cyls = [(n, p * 1e3, q * 1e3, r * 1e3) for n, p, q, r in cylinders(z["T_fh"], a.adapter_mm)]
            t, st = z["chunk_t"], z["chunk_step"]
            last = np.array([t[st == s].max() for s in st])
            T_bf = z["chunk_T"].copy()
            T_bf[:, :3, 3] *= 1e3
            T_true = z["T_true"].copy()
            T_true[:3, 3] *= 1e3
            T_fe = np.linalg.inv(T_bf) @ T_true  # eyelet -> flange
            Tw = wp.array(T_fe.astype(np.float32), dtype=wp.mat44)
            out = wp.full(len(T_fe), 1e9, dtype=float)
            hook_f = wp.array((P_hook @ T_fh[:3, :3].T + T_fh[:3, 3]).astype(np.float32), dtype=wp.vec3)
            wp.launch(mesh_sd, dim=(len(T_fe), hook_f.shape[0]),
                      inputs=[eye_mesh.id, hook_f, wp.array(np.linalg.inv(T_fe).astype(np.float32), dtype=wp.mat44), out])
            c = [out.numpy()]
            table = []
            for _, p, q, r in cyls:
                L = float(np.linalg.norm(q - p))
                o = wp.full(len(T_fe), 1e9, dtype=float)
                wp.launch(cylinder_sd, dim=(len(T_fe), P_eye.shape[0]),
                          inputs=[P_eye, Tw, wp.vec3(*p), wp.vec3(*((q - p) / L)), L, r, o])
                c.append(o.numpy())
                ends = np.stack([T_bf[:, :3, :3] @ p + T_bf[:, :3, 3], T_bf[:, :3, :3] @ q + T_bf[:, :3, 3]])
                axz = (ends[1, :, 2] - ends[0, :, 2]) / L
                table.append(ends[..., 2].min(0) - r * np.sqrt(np.clip(1 - axz ** 2, 0, 1)) - a.table_mm)
            C = np.stack(c, 1)
            F = np.linalg.norm(z["chunk_w_hook"][:, :3], axis=1)
            rows.append(np.column_stack([C, F])[t >= last - 0.1])  # settled: each chunk's last 0.1 s
            per_trial.append((C.min(0), np.min(table, 1)))
        if not per_trial:
            print(f"{run}: no episodes with chunk samples")
            continue
        mins, tabs = np.array([p[0] for p in per_trial]), np.array([p[1] for p in per_trial])
        print(f"\n{run}: {len(per_trial)} episodes; adapter "
              f"{'to the collar' if a.adapter_mm is None else f'{a.adapter_mm:g} mm below the flange'}")
        print(f"  {'part':8s} {'overlaps eyelet':>16s} {'deepest mm':>10s} {'table min mm':>12s}")
        for k, n in enumerate(names):
            tab = f"{tabs[:, k - 1].min():12.1f}" if k else f"{'-':>12s}"
            print(f"  {n:8s} {np.sum(mins[:, k] < 0):9d} trials {mins[:, k].min():10.1f} {tab}")
        R = np.concatenate(rows)
        Fm = R[:, -1]

        def force(label, s):
            if s.sum() < 5:
                print(f"  {label:52s} n {s.sum():6d}")
            else:
                print(f"  {label:52s} n {s.sum():6d}  |F| median {np.median(Fm[s]):4.1f} N, >= 6 N {np.mean(Fm[s] >= 6):.2f}")
        print("  settled samples, measured contact force:")
        force("free space (everything > 3 mm clear)", np.all(R[:, :3] > 3, 1))
        force("hook touching (< 0.3 mm)", R[:, 0] < 0.3)
        for k in (1, 2):
            force(f"{names[k]} overlapping (< -0.5 mm), hook > 3 mm clear", (R[:, k] < -0.5) & (R[:, 0] > 3))
            force(f"{names[k]} 0-3 mm short, hook > 3 mm clear", (R[:, k] >= 0) & (R[:, k] < 3) & (R[:, 0] > 3))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    au = sub.add_parser("audit", help="the holder's clearance along recorded episodes, against the force")
    au.add_argument("runs", nargs="+", help="run directories with episode_*.npz (robot campaign or Newton)")
    au.add_argument("--table-mm", type=float, default=33.0)
    nw = sub.add_parser("newton", help="kuka_hook_newton.py run with the holder; other arguments pass through")
    nw.add_argument("--sdf-resolution", type=int, default=256, help="the holder's SDF (passed on to the run too)")
    for s in sub.choices.values():
        s.add_argument("--adapter-mm", type=float, help="how far the adapter reaches below the flange face (default: "
                                                        "down to the collar's top)")
    a, rest = p.parse_known_args()
    if a.cmd == "audit":
        if rest:
            p.error(f"unrecognized arguments: {' '.join(rest)}")
        cmd_audit(a)
    else:
        if "--sdf-resolution" in sys.argv:
            rest += ["--sdf-resolution", str(a.sdf_resolution)]
        cmd_newton(a, rest)


if __name__ == "__main__":
    main()

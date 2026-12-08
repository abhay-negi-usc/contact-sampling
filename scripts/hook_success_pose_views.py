#!/usr/bin/env python3
"""Pictures of the hook's success (assembled) pose as the simulation defines it, for placing the hook there by hand.

The definition (hook_eyelet_model.py; sunrise-wrapper's reference trajectories end at it too): the hook's pose in the
eyelet frame is the identity. The hook frame's origin is the inside bottom of the crook, its shaft along +z; at the
identity the loop's top wire rests in the bottom of the crook (CAD clearance ~0.06 mm; 1 mm higher the hook would be
0.94 mm into the wire), the shaft stands vertical, the hook's plane (eyelet x-z) is square to the loop's (eyelet
y-z), and the crook sits at the middle of the wire (eyelet y = 0). The hook's tip side is eyelet +x, its shank -x.

The views are drawn in the robot base's directions, from the eyelet frame the mount and the success flange pose put
in the base (by default the v7 cell's, hardware_v7.sh, calibrated 2026-11-02), so "from the robot base" means
standing behind the robot looking at the eyelet. The v7 holder's collar round the shaft is drawn for orientation
(kuka_hook_holder.py), and the eyelet's stem is cut off below --stem-cut-mm.

Writes to --out: views.png (four views), sections.png (cuts through the hook's plane and the loop's plane, with the
numbers), rotate.gif and its frames in frames/.

    /home/rp/miniconda3/envs/mujoco_env/bin/python scripts/hook_success_pose_views.py --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import hook_warp_contact as W  # noqa: E402  (the parts exactly as the contact model loads them)

V7_MOUNT = [-22.13, -22.13, 112.24, 0.0, 180.0, 0.0]
V7_SUCCESS = [546.04, -259.61, 206.34, -94.03, 1.24, -179.90]
CENTRELINES = W.ASSET_DIR / "centrelines.npz"
# kuka_hook_holder.py: a collar 13.0 mm across and 12.75 mm high round the shaft, its lower face 39.8 mm above the
# crook's outside bottom; the shaft's axis in the hook frame is x = -3.06 + 0.0241 z, y = 0
COLLAR_D, COLLAR_H, COLLAR_ABOVE = 13.0, 12.75, 39.8
HOOK_C, EYE_C, COLLAR_C = (0.85, 0.45, 0.15), (0.35, 0.55, 0.85), (0.6, 0.6, 0.6)


def kuka_tf(p):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("ZYX", p[3:], degrees=True).as_matrix()
    T[:3, 3] = np.asarray(p[:3], float)
    return T


def collar_mesh(crook_bottom_z):
    z0 = crook_bottom_z + COLLAR_ABOVE
    axis = np.array([0.0241, 0.0, 1.0])
    axis /= np.linalg.norm(axis)
    c = np.array([-3.06 + 0.0241 * (z0 + COLLAR_H / 2), 0.0, z0 + COLLAR_H / 2])
    m = trimesh.creation.cylinder(radius=COLLAR_D / 2, height=COLLAR_H, sections=48)
    T = np.eye(4)
    T[:3, :3] = Rotation.align_vectors([axis], [[0, 0, 1.0]])[0].as_matrix()
    T[:3, 3] = c
    m.apply_transform(T)
    return m


def crop(m, zmin):
    keep = (m.vertices[m.faces][:, :, 2] > zmin).all(axis=1)
    return trimesh.Trimesh(m.vertices, m.faces[keep], process=False)


def shaded(m, R, color, light=(0.3, -0.5, 0.8), alpha=1.0):
    tri = m.vertices[m.faces] @ R.T
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    lam = 0.35 + 0.65 * np.abs(n @ (np.asarray(light) / np.linalg.norm(light)))
    fc = np.clip(np.asarray(color)[None] * lam[:, None], 0, 1)
    pc = Poly3DCollection(tri, facecolors=np.c_[fc, np.full(len(fc), alpha)], edgecolors="none")
    return pc


def draw3d(ax, parts, R, lim, view, title, R_be_axes):
    for m, col, a in parts:
        ax.add_collection3d(shaded(m, R, col, alpha=a))
    o = np.zeros(3)
    for k, (name, col) in enumerate(zip("xyz", ("r", "g", "b"))):
        v = R @ (np.eye(3)[k] * 14.0)
        ax.quiver(*o, *v, color=col, lw=2, arrow_length_ratio=0.18)
        ax.text(*(v * 1.18), f"eyelet {name}", color=col, fontsize=8, ha="center")
    (x0, x1), (y0, y1), (z0, z1) = lim
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(z0, z1)
    ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0))
    ax.set_proj_type("ortho")
    ax.view_init(*view)
    ax.set_xlabel("base x (mm)", fontsize=8)
    ax.set_ylabel("base y (mm)", fontsize=8)
    ax.set_zlabel("base z (mm)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=10)


def section_segments(m, origin, normal):
    """Line segments where the plane cuts the mesh's triangles (no path assembly needed for drawing)."""
    tri = m.vertices[m.faces]
    d = (tri - origin) @ normal
    segs = []
    for (a, b, c), (da, db, dc) in zip(tri, d):
        pts = []
        for p, q, dp, dq in ((a, b, da, db), (b, c, db, dc), (c, a, dc, da)):
            if (dp < 0) != (dq < 0):
                t = dp / (dp - dq)
                pts.append(p + t * (q - p))
        if len(pts) == 2:
            segs.append(pts)
    return np.array(segs)


def draw_section(ax, hook, eye, collar, normal, axes, labels, title, notes, xlim, ylim):
    for m, col in ((eye, EYE_C), (hook, HOOK_C), (collar, COLLAR_C)):
        s = section_segments(m, np.zeros(3), np.asarray(normal, float))
        for p, q in s:
            ax.plot([p[axes[0]], q[axes[0]]], [p[axes[1]], q[axes[1]]], color=col, lw=1.4)
    ax.plot(0, 0, "k+", ms=12, mew=2)
    for x, y, txt, kw in notes:
        ax.annotate(txt, (x, y), fontsize=8, **kw)
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(alpha=0.3)
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_title(title, fontsize=10)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("/home/rp/abhay_ws/sim_local/success_pose"))
    p.add_argument("--flange-to-hook", type=float, nargs=6, default=V7_MOUNT, help="KUKA mm, deg")
    p.add_argument("--success-flange", type=float, nargs=6, default=V7_SUCCESS, help="KUKA mm, deg")
    p.add_argument("--stem-cut-mm", type=float, default=-32.0, help="eyelet frame z below which the stem is not drawn")
    p.add_argument("--no-collar", action="store_true")
    p.add_argument("--frames", type=int, default=36)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    hook = W._load_part("hook", W.HOOK_YAW_DEG)
    eye = crop(W._load_part("eyelet", W.EYELET_YAW_DEG), a.stem_cut_mm)
    cl = np.load(CENTRELINES)
    hc, lc, rh, rl = cl["hook"], cl["loop"], float(cl["hook_radius"]), float(cl["loop_radius"])
    crook_out = float(hc[:, 2].min() - rh)  # the crook's outside bottom (hook frame z)
    collar = collar_mesh(crook_out)
    top = lc[np.argmax(lc[:, 2])]
    tip = hc[-1]

    T_be = kuka_tf(a.success_flange) @ kuka_tf(a.flange_to_hook)  # mm
    R = T_be[:3, :3]  # eyelet axes in base (plot axes = base directions, origin at the eyelet)
    parts = [(eye, EYE_C, 1.0), (hook, HOOK_C, 1.0)] + ([] if a.no_collar else [(collar, COLLAR_C, 0.55)])
    P = np.vstack([m.vertices for m, _, _ in parts]) @ R.T
    pad = 4.0
    lim = [(P[:, k].min() - pad, P[:, k].max() + pad) for k in range(3)]
    # where the base axes point in the eyelet frame, for the labels
    dirs = {f"base {s}{n}": R.T @ (sg * np.eye(3)[k]) for k, n in enumerate("xyz") for s, sg in (("+", 1), ("-", -1))}

    def eyelet_name(v):
        k = int(np.argmax(np.abs(v)))
        return f"{'+' if v[k] > 0 else '-'}eyelet {'xyz'[k]}"

    base_to_eye = {k: eyelet_name(v) for k, v in dirs.items() if k[5] == "+"}
    head = ("Success pose as the simulation defines it: hook frame = eyelet frame. The loop's top wire rests in the bottom "
            "of the crook,\nthe shaft is vertical, the hook's plane is square to the loop's, and the crook sits mid-wire. "
            f"Base directions from the success flange {np.round(a.success_flange, 2).tolist()}")

    fig = plt.figure(figsize=(22, 9.5))
    zlim = (max(lim[2][0], -24.0), min(lim[2][1], 52.0))  # the seat, the collar; not the whole stem and shank
    lim_side = [lim[0], lim[1], zlim]
    lim_top = [(-17.0, 17.0), (-17.0, 17.0), (-6.0, 6.0)]  # straight down: z does not show, keep the box flat
    views = [((0, 180), "from the robot base (looking along base +x)", lim_side),
             ((0, 90), "from the base +y side (looking along base -y)", lim_side),
             ((90, -90), "from above (looking down base -z)", lim_top),
             ((22, 215), "oblique", lim_side)]
    for i, (v, t, L) in enumerate(views):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        draw3d(ax, parts, R, L, v, t, dirs)
    fig.suptitle(head, fontsize=10)
    fig.text(0.01, 0.01, "axes: " + ", ".join(f"{k} = {v}" for k, v in base_to_eye.items())
             + f";  eyelet origin in base {np.round(T_be[:3, 3], 1).tolist()} mm"
             + ("" if a.no_collar else ";  grey: the v7 holder's collar round the shaft"), fontsize=9)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.05, wspace=0.05)
    fig.savefig(a.out / "views.png", dpi=110)
    plt.close(fig)

    # sections through the hook's plane (eyelet y = 0) and the loop's plane (eyelet x = 0)
    fig, axs = plt.subplots(1, 2, figsize=(15, 8.5))
    gap = np.linalg.norm(hc[np.argmin(hc[:, 2])] - top) - rh - rl
    nx = eyelet_name(R.T @ np.array([1.0, 0, 0]))
    draw_section(
        axs[0], hook, eye, collar, (0, 1, 0), (0, 2),
        (f"eyelet x (mm)  [{'+eyelet x'} = base {next(k[5:] for k, v in dirs.items() if eyelet_name(v) == '+eyelet x')}]",
         "eyelet z (mm)  [= base +z, up]"),
        "cut through the hook's plane (eyelet y = 0): the top wire in the crook",
        [(0.6, -1.2, "origin: inside bottom of the crook", {}),
         (top[0] + 3.2, top[2] + 0.3, f"loop's top wire (centre z {top[2]:+.2f} mm, r {rl:.2f})", {}),
         (tip[0] - 1, tip[2] + 1.5, "hook tip (eyelet +x side)", {}),
         (-15.5, 20, "shank (eyelet -x side)", {}),
         (-15.5, -9, f"crook outside bottom z {crook_out:+.2f} mm\nwire r {rh:.2f} mm (hook), {rl:.2f} mm (loop)", {})],
        (-17, 17), (-22, 26))
    draw_section(
        axs[1], hook, eye, collar, (1, 0, 0), (1, 2),
        (f"eyelet y (mm)  [{'+eyelet y'} = base {next(k[5:] for k, v in dirs.items() if eyelet_name(v) == '+eyelet y')}]",
         "eyelet z (mm)  [= base +z, up]"),
        "cut through the loop's plane (eyelet x = 0): the crook centred under the top wire",
        [(0.8, -4.6, "crook (hook wire cut)", {}),
         (4.5, 5.5, "loop's top wire", {}),
         (-17, -21, f"loop inner width {2 * (np.abs(lc[:, 1]).max() - rl):.1f} mm, "
                    f"inner height {top[2] - rl - (lc[:, 2].min() + rl):.1f} mm", {})],
        (-18, 18), (-24, 12))
    fig.suptitle(f"CAD success pose: the hook's and the loop's wires {gap:+.2f} mm apart by their centrelines "
                 "(the meshes: +0.06 mm). The + is the eyelet (and hook) frame origin.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.out / "sections.png", dpi=110)
    plt.close(fig)

    # rotating view (frames kept)
    fdir = a.out / "frames"
    fdir.mkdir(exist_ok=True)
    from PIL import Image
    imgs = []
    for i in range(a.frames):
        fig = plt.figure(figsize=(6.5, 7))
        ax = fig.add_subplot(111, projection="3d")
        draw3d(ax, parts, R, lim, (18, 180 + 360 * i / a.frames), f"success pose, azimuth {360 * i / a.frames:.0f} deg "
               "from the robot base", dirs)
        f = fdir / f"frame_{i:03d}.png"
        fig.savefig(f, dpi=80)
        plt.close(fig)
        imgs.append(Image.open(f).convert("P", palette=Image.ADAPTIVE))
    imgs[0].save(a.out / "rotate.gif", save_all=True, append_images=imgs[1:], duration=120, loop=0)
    (a.out / "views.json").write_text(json.dumps({
        "flange_to_hook": a.flange_to_hook, "success_flange": a.success_flange, "base_axes_in_eyelet": base_to_eye,
        "eyelet_origin_base_mm": T_be[:3, 3].round(2).tolist(), "centreline_gap_mm": float(gap),
        "loop_top_wire_centre_z_mm": float(top[2]), "crook_outside_bottom_z_mm": crook_out}, indent=1))
    print(f"wrote {a.out}/views.png, sections.png, rotate.gif, frames/ ({a.frames})")
    print("base axes in the eyelet frame:", base_to_eye)


if __name__ == "__main__":
    main()

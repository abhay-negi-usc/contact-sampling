#!/usr/bin/env python3
"""Data for the contact-splat visualization: 3-D slices through the 6-D pose chart g (splat_map.py), with the
exact contact surface, the splat field and the splats cut by the slice.

Scenes:
- peg: the tilt-lateral lens, axes x, z, rx at depth y = -15 mm (spin 0, rz 0). The peg is turned, so contact does
  not depend on its spin: each splat is shown moved along spin onto the slice;
- hook: the free translations x, y, z at the seating orientation of trajectory point 207.

Two stages (Warp and scikit-image live in different environments):
    grids  (conda env mujoco_env): per scene, the exact separation and the splat field on an N^3 grid, plus every
           splat whose window reaches the slice (q < Q_SHOW), as a disk on its own patch: centre, axes, opacity and
           its errors against the exact model.
    json   (any Python with scikit-image): zero-level meshes (marching cubes), quantised grids and disks, to
           OUT/viz_data.json.

    python scripts/splat_viz_export.py grids --out DIR
    python3 scripts/splat_viz_export.py json --out DIR
"""

import argparse
import base64
import json
import math

import numpy as np

N = 64
Q_SHOW = 16.0  # windows within 4 sigma of the slice
MAPS = {"1.5k": None, "24k": "_dense24000"}
CLIP = 0.5  # mm-eq: the quantised grids' range


def scenes(geo_hook):
    import ciamr as C
    R, t = geo_hook.rot[207].as_matrix(), geo_hook.pos[207]
    phi = C.so3_log(R)
    g0 = np.r_[C.so3_jl_inv(phi) @ t, C.Config().s_r * 1e3 * phi]
    return {
        "peg": dict(geometry="peg", g0=np.r_[0, -15.0, 0, 0, 0, 0], axes=[0, 2, 3],
                    half=np.r_[0.7, 0.7, 1.8], free=[4]),
        "hook": dict(geometry="hook", g0=g0, axes=[0, 1, 2], half=np.r_[4.5, 4.5, 4.5], free=[]),
    }


def patch(y, b, H):
    """Splat signed distances: y (..., 6) in the splat's frame."""
    t = y.copy()
    t[..., 0] = 0
    Ht = np.einsum("...ab,...b->...a", H, t)
    h = np.einsum("...a,...a->...", b, t) + 0.5 * np.einsum("...a,...a->...", t, Ht)
    gr = b + Ht
    return (y[..., 0] - h) / np.sqrt(1 + np.einsum("...a,...a->...", gr, gr))


def disks(m, sc, geo):
    """The splats whose windows reach the slice, as disks on their own patches (slice coordinates, mm-eq)."""
    import splat_map as SM
    P = np.zeros((6, 3))
    P[sc["axes"], [0, 1, 2]] = 1
    E, isc, mu = m["E"], m["isc"], m["mu"].copy()
    mu[:, sc["free"]] = sc["g0"][sc["free"]]  # a symmetry axis (the peg's spin): every splat moved onto the slice
    W = np.einsum("nab,nb,nbc->nac", np.swapaxes(E, 1, 2), isc ** 2, E)  # window precision in g
    A = P.T @ W @ P  # (n, 3, 3)
    r = sc["g0"] - mu
    s = -np.linalg.solve(A, np.einsum("ab,nbc,nc->na", P.T, W, r)[..., None])[..., 0]
    gs = sc["g0"] + s @ P.T
    q = np.einsum("na,nab,nb->n", gs - mu, W, gs - mu)
    keep = (q < Q_SHOW) & np.all(np.abs(s) < 1.1 * sc["half"], 1)
    idx = np.flatnonzero(keep)
    E, mu, b, H, A, s = E[idx], mu[idx], m["b"][idx], m["H"][idx], A[idx], s[idx]

    def f_at(sv):
        g = sc["g0"] + sv @ P.T
        return patch(np.einsum("nab,nb->na", E, g - mu), b, H)

    def grad_g(sv, h=1e-4):
        g = sc["g0"] + sv @ P.T
        out = np.zeros((len(sv), 6))
        for a in range(6):
            e = np.zeros(6)
            e[a] = h
            out[:, a] = (patch(np.einsum("nab,nb->na", E, g + e - mu), b, H) -
                         patch(np.einsum("nab,nb->na", E, g - e - mu), b, H)) / (2 * h)
        return out

    for _ in range(3):  # onto the splat's own zero set, along its normal in the slice
        u = grad_g(s) @ P
        nu = np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
        s = s - (f_at(s) / nu[:, 0])[:, None] * u / nu
    gn = grad_g(s)
    u = gn @ P
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    Cw = np.linalg.inv(A)  # the window's extent within the slice
    Tp = np.eye(3)[None] - u[:, :, None] * u[:, None]
    Ct = Tp @ Cw @ Tp
    w, V = np.linalg.eigh(Ct)  # w[0] ~ 0 along u
    gc = sc["g0"] + s @ P.T
    Tm = SM.poses(gc)
    Tm[:, :3, 3] *= 1e3
    sep = geo.separation(Tm)
    nt, _ = SM.true_normals(geo, gc)
    gn6 = gn / np.linalg.norm(gn, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(np.einsum("na,na->n", gn6, nt), -1, 1)))
    gc_full = sc["g0"] + s @ P.T
    q = np.einsum("na,nab,nb->n", gc_full - mu, W[idx], gc_full - mu)
    return dict(c=s, u=u, a1=V[:, :, 2], a2=V[:, :, 1], r1=np.sqrt(np.maximum(w[:, 2], 0)),
                r2=np.sqrt(np.maximum(w[:, 1], 0)), alpha=np.exp(-0.5 * q), sep=sep, ang=ang)


def grids(args):
    import ciamr_contacts as CC
    import splat_map as SM
    geos = {"peg": CC.Peg(), "hook": CC.Hook((180, 235))}
    for name, sc in scenes(geos["hook"]).items():
        geo = geos[sc["geometry"]]
        lin = [np.linspace(-h, h, N) for h in sc["half"]]
        S = np.stack(np.meshgrid(*lin, indexing="ij"), -1).reshape(-1, 3)
        P = np.zeros((6, 3))
        P[sc["axes"], [0, 1, 2]] = 1
        G = sc["g0"] + S @ P.T
        T = SM.poses(G)
        T[:, :3, 3] *= 1e3
        out = dict(axes=np.array(sc["axes"]), half=sc["half"], g0=sc["g0"], sep=geo.separation(T).reshape(N, N, N))
        held = np.load(f"{args.contacts}/{sc['geometry']}.npz")
        for label, suffix in MAPS.items():
            md = np.load(f"{args.contacts}/{sc['geometry']}{suffix or ''}.npz")
            gr = SM.features(md["ref"])
            m = SM.build(md["ref"], md["ref_start"], md["ref_twist"], md["ref_travel"], 32, 2, 0.5,
                         normals=SM.true_normals(geo, gr)[0])
            F = SM.SplatField(m)
            f = np.concatenate([SM.field_at(F, G[i:i + 65536]) for i in range(0, len(G), 65536)])
            out[f"f_{label}"] = f.reshape(N, N, N)
            for k, v in disks(m, sc, geo).items():
                out[f"d_{label}_{k}"] = v
            out[f"n_{label}"] = len(md["ref"])
            print(f"{name} {label}: {len(out[f'd_{label}_c'])} splats reach the slice; free share of the grid "
                  f"{np.mean(out['sep'] > 0):.2f}", flush=True)
        np.savez(f"{args.out}/{name}_grids.npz", **out)


def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype).tobytes()).decode()


def to_json(args):
    from skimage.measure import marching_cubes
    data = {}
    for name in ("peg", "hook"):
        d = np.load(f"{args.out}/{name}_grids.npz")
        half = d["half"]
        step = 2 * half / (N - 1)

        def mesh(vol):
            v, fc, _, _ = marching_cubes(vol, 0.0, spacing=tuple(step))
            return dict(v=b64(v - half, np.float32), f=b64(fc, np.uint32), nv=len(v), nf=len(fc))

        sc = dict(axes=d["axes"].tolist(), half=half.tolist(), N=N, clip=CLIP,
                  exact=mesh(d["sep"]), grid_exact=b64(np.clip(np.round(d["sep"] / CLIP * 127), -127, 127), np.int8))
        for label in MAPS:
            dk = {k[len(f"d_{label}_"):]: d[k] for k in d.files if k.startswith(f"d_{label}_")}
            order = np.argsort(-dk["alpha"])
            sc[label] = dict(
                n_ref=int(d[f"n_{label}"]), mesh=mesh(d[f"f_{label}"]),
                grid=b64(np.clip(np.round(d[f"f_{label}"] / CLIP * 127), -127, 127), np.int8),
                disks=dict(n=len(order), c=b64(dk["c"][order], np.float32), u=b64(dk["u"][order], np.float32),
                           a1=b64(dk["a1"][order], np.float32), r1=b64(dk["r1"][order], np.float32),
                           r2=b64(dk["r2"][order], np.float32), alpha=b64(dk["alpha"][order], np.float32),
                           sep=b64(np.abs(dk["sep"][order]), np.float32), ang=b64(dk["ang"][order], np.float32)))
            print(f"{name} {label}: exact mesh {sc['exact']['nf']} faces, splat mesh {sc[label]['mesh']['nf']}, "
                  f"{len(order)} disks; disk |sep| median {np.median(np.abs(dk['sep'])):.4f} mm, normal error "
                  f"median {np.median(dk['ang']):.1f} deg")
        data[name] = sc
    with open(f"{args.out}/viz_data.json", "w") as fh:
        json.dump(data, fh, separators=(",", ":"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["grids", "json"])
    p.add_argument("--contacts", default="/media/rp/Elements1/abhay_ws/contact-sampling/splat")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    grids(args) if args.stage == "grids" else to_json(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Simulated contact exploration during partial insertion, for CIAMR (ciamr.py) and its baselines: the peg at
contact with the hole (or the hook with the eyelet), hole frame, as the robot records it when a binary contact event
fires. Each sample: a partially inserted start pose, then a guarded move along a random body twist (translation
plus tilt) until the parts first touch (march on the separation, then bisection).

  peg   peg_warp_model (exact separation of the solids of revolution). Start: upright, the tip-face centre on the
        bore axis DEPTH mm below the entry, turned about the axis by up to +-TURN deg; moves: lateral translation
        and tilt about the peg's lateral axes. Frame: the hole frame moved to the bore entry (y the hole axis).
  hook  contact_gpu (eyelet SDF, hook as balls). Start: a pose on the max-separation assembly trajectory,
        interpolated, within --hook-range (default THREADED: the final seating segment, the hook through the eyelet;
        80 235 is the whole threaded path, a 60 deg swing); moves: any translation and rotation. Frame: the eyelet
        frame (the assembled hook at the identity).

Poses out: (..., 4, 4), m, hole frame. Writes OUT/<geometry>.npz: ref (n_ref) and online (trials, per_trial) poses,
separations at contact (mm) and the move lengths.

    python scripts/ciamr_contacts.py --geometry peg hook --out DIR
"""

import argparse
import math
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ciamr import se3_exp, so3_exp, so3_log

DEPTH = (5.0, 30.0)  # mm below the bore entry
TURN = 10.0  # deg about the hole axis
THREADED = (180, 235)  # max-separation trajectory indices: the hook through the eyelet, seating (24 deg, 3.5 mm)
TILT_ARM = 20.0  # mm: a unit tilt rate moves points this far per unit of travel
STEP = 0.05  # mm-equivalent march step
TRAVEL = {"peg": 3.0, "hook": 10.0}
BISECT = 30


def to_wxyz(T):
    """(n, 4, 4) mm -> (n, 7: mm, wxyz)."""
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat()  # xyzw
    return np.concatenate([T[:, :3, 3], q[:, 3:], q[:, :3]], 1)


class Geometry:
    def separation(self, T):
        """Separations (n,) mm of part poses T (n, 4, 4) mm in the hole frame."""
        raise NotImplementedError

    def contacts(self, n, rng, chunk=4096):
        """n contact poses (n, 4, 4) mm, hole frame, their separations and move lengths."""
        out, sep, travel = [], [], []
        while sum(len(o) for o in out) < n:
            m = min(chunk, int(1.3 * (n - sum(len(o) for o in out))) + 16)
            P0, u = self.starts(m, rng), self.directions(m, rng)
            s = np.arange(0, TRAVEL[self.name] + STEP, STEP)
            S = np.stack([self.separation(P0 @ se3_exp(si * u)) for si in s], 1)  # (m, steps)
            hit = (S <= 0).any(1) & (S[:, 0] > 0)
            k = np.argmax(S <= 0, 1)
            lo, hi = s[np.maximum(k - 1, 0)], s[k]
            for _ in range(BISECT):
                mid = (lo + hi) / 2
                pen = self.separation(P0 @ se3_exp(mid[:, None] * u)) <= 0
                hi, lo = np.where(pen, mid, hi), np.where(pen, lo, mid)
            T = P0 @ se3_exp(lo[:, None] * u)  # the last free pose, within 2^-30 of contact
            out.append(T[hit])
            sep.append(self.separation(T[hit]))
            travel.append(lo[hit])
        return np.concatenate(out)[:n], np.concatenate(sep)[:n], np.concatenate(travel)[:n]


class Peg(Geometry):
    name, axis, sym_axis = "peg", 1, np.array([0.0, 1.0, 0.0])

    def __init__(self):
        import peg_probe as P
        from peg_warp_model import PegWarpModel
        self.model, self.top = PegWarpModel(), P.Y_TOP
        self.frame = np.eye(4)
        self.frame[1, 3] = P.Y_TOP  # the bore entry in the hole frame

    def separation(self, T):
        T = self.frame @ T
        return self.model.pair_separations(np.zeros((len(T), 6)), to_wxyz(T)).cpu().numpy().astype(float)

    def starts(self, n, rng):
        T = np.zeros((n, 4, 4))
        T[:, :3, :3] = Rotation.from_euler("y", rng.uniform(-TURN, TURN, n), degrees=True).as_matrix()
        T[:, 1, 3] = -rng.uniform(*DEPTH, n)
        T[:, 3, 3] = 1
        return T

    def directions(self, n, rng):
        w = rng.uniform(0, 1, n)[:, None]
        a, b = rng.uniform(0, 2 * np.pi, (2, n))
        v = np.stack([np.cos(a), np.zeros(n), np.sin(a)], 1)
        om = np.stack([np.cos(b), np.zeros(n), np.sin(b)], 1)
        return np.concatenate([w * v, (1 - w) * om / TILT_ARM], 1)


class Hook(Geometry):
    name, axis, sym_axis = "hook", 2, None

    def __init__(self, threaded=THREADED):
        import hook_eyelet_model as H
        self.threaded = threaded
        from contact_gpu import GpuContactModel
        self.model = GpuContactModel()
        _, pos, quat = H.load_trajectory(H.ASSET_DIR / "hook_assembly_max_separation_trajectory.csv")
        self.pos = pos * 1e3
        self.rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
        self.frame = np.eye(4)

    def separation(self, T, chunk=8192):
        out = []
        for a in range(0, len(T), chunk):
            pts = self.model.hook_points(to_wxyz(T[a:a + chunk]))
            out.append(self.model.separations(torch.zeros(1, 6, device=self.model.device), pts)[0].cpu().numpy())
        return np.concatenate(out).astype(float)

    def starts(self, n, rng):
        f = rng.uniform(*self.threaded, n)
        i = np.floor(f).astype(int)
        frac = f - i
        T = np.zeros((n, 4, 4))
        T[:, :3, 3] = (1 - frac[:, None]) * self.pos[i] + frac[:, None] * self.pos[i + 1]
        R0, R1 = self.rot[i].as_matrix(), self.rot[i + 1].as_matrix()
        T[:, :3, :3] = R0 @ so3_exp(frac[:, None] * so3_log(np.swapaxes(R0, 1, 2) @ R1))
        T[:, 3, 3] = 1
        return T

    def directions(self, n, rng):
        w = rng.uniform(0, 1, n)[:, None]
        v = rng.standard_normal((n, 3))
        om = rng.standard_normal((n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        om /= np.linalg.norm(om, axis=1, keepdims=True)
        return np.concatenate([w * v, (1 - w) * om / TILT_ARM], 1)


GEOMETRIES = {"peg": Peg, "hook": Hook}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry", nargs="+", default=list(GEOMETRIES), choices=list(GEOMETRIES))
    p.add_argument("--n-ref", type=int, default=1500)
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--per-trial", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hook-range", type=int, nargs=2, default=list(THREADED), help="trajectory indices of the starts")
    p.add_argument("--suffix", default="", help="appended to the output's name (e.g. _long)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    for name in args.geometry:
        geo = GEOMETRIES[name](tuple(args.hook_range)) if name == "hook" else GEOMETRIES[name]()
        t0 = time.perf_counter()
        ref, ref_sep, ref_travel = geo.contacts(args.n_ref, np.random.default_rng([args.seed, 1]))
        on, on_sep, on_travel = geo.contacts(args.trials * args.per_trial, np.random.default_rng([args.seed, 2]))
        def to_m(T):
            T = T.copy()
            T[..., :3, 3] *= 1e-3
            return T

        np.savez(f"{args.out}/{name}{args.suffix}.npz", ref=to_m(ref), online=to_m(on).reshape(args.trials, args.per_trial, 4, 4),
                 ref_sep=ref_sep, online_sep=on_sep.reshape(args.trials, args.per_trial), ref_travel=ref_travel,
                 online_travel=on_travel.reshape(args.trials, args.per_trial), axis=geo.axis,
                 sym_axis=np.zeros(3) if geo.sym_axis is None else geo.sym_axis, args=str(vars(args)))
        print(f"{name}: {len(ref)} reference + {on.shape[0]} online contacts in {time.perf_counter() - t0:.0f} s; "
              f"separation at contact {np.percentile(np.r_[ref_sep, on_sep], [0, 50, 100]).round(4)} mm; travel "
              f"{np.percentile(ref_travel, [5, 50, 95]).round(2)} mm-eq", flush=True)


if __name__ == "__main__":
    main()

"""Radius-weighted clearance bound for sets of hook poses (crown_reach.py).

For every pose within translation t and rotation th (rad, any axis, about the hook origin) of a sampled pose X, each
hook point q (hook frame, origin at the crook) moves by at most t + th |q|, and the eyelet's signed distance is
1-Lipschitz, so the set's separation is at least

    wsep(X, th) - t,     wsep(X, th) = min over hook surface points q of  sdf(X q) - th |q|.

Weighting by |q| is much tighter than charging every point the farthest one's lever (r_max ~ 68 mm, the top of the
shaft): near the loop the closest points are on the crook and tip, 10-20 mm from the origin. Same point hierarchy
and pruning as hook_warp_contact.closest, with the cell bound sdf(X c) - r - th (|c| + r).
"""

import numpy as np
import warp as wp

from hook_warp_contact import Geo, WarpContact, pose_at, sdf


@wp.kernel
def _wsep(poses: wp.array2d(dtype=float), g: Geo, theta: wp.array(dtype=float), cap: float,
          out: wp.array(dtype=float)):
    i = wp.tid()
    X = pose_at(poses, i)
    th = theta[i]
    best = cap
    slack = float(0.01)  # trilinear interpolation is not exactly 1-Lipschitz
    for a in range(g.c1.shape[0]):
        ca = g.c1[a]
        if sdf(g, wp.transform_point(X, ca)) - g.r1[a] - th * (wp.length(ca) + g.r1[a]) - slack < best:
            for b in range(g.s1[a], g.e1[a]):
                cb = g.c2[b]
                if sdf(g, wp.transform_point(X, cb)) - g.r2[b] - th * (wp.length(cb) + g.r2[b]) - slack < best:
                    for c in range(g.s2[b], g.e2[b]):
                        q = g.pts[c]
                        d = sdf(g, wp.transform_point(X, q)) - th * wp.length(q)
                        if d < best:
                            best = d
    out[i] = best - slack


class WeightedSep(WarpContact):
    def wsep(self, poses, theta):
        """min_q sdf(X q) - theta |q| for poses (n, 6: mm, rotation vector deg) and theta (n,) rad; values above the
        exact range are reported as self.cap (a lower bound)."""
        n = len(poses)
        out = np.empty(n, np.float32)
        th = np.ascontiguousarray(theta, dtype=np.float32)
        for a, b in self._batches(n):
            o = wp.empty(b - a, dtype=float, device=self.dev)
            wp.launch(_wsep, dim=b - a, inputs=[self._p(poses[a:b]), self.g,
                                                wp.array(th[a:b], dtype=float, device=self.dev), self.cap, o],
                      device=self.dev)
            out[a:b] = o.numpy()
        return out

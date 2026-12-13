"""The hook's sim-only contact/route MODE GRAPH (sim_modes: 316,845 CAD roadmap poses, 7 route modes, no real data)
and which mode a hook pose is in, for the live displays (kuka_hook_smc.draw_plot, kuka_hook_newton_view.py).

Modes: each roadmap pose's route mode (sim_modes/route_labels.npz: where and how its shortest low-contact path to the
assembled pose threads the loop). Edges: the roadmap's own transitions between modes (a pose whose next pose on its
path lies in another mode), weighted by their count. A hook pose (x, y, z mm, rotation vector deg, eyelet frame) is
in the mode of its nearest roadmap pose (rotation counted at LEVER mm per deg); `dist` says how far that pose is
(mm-eq: far = the hook is off the roadmap, e.g. well clear of the eyelet, and the mode means little).

    MG = ModeGraph();  m, d = MG.classify(h6)   # mode index, distance
    MG.draw(ax, true_mode, believed_mode)       # matplotlib
"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

SIM_MODES = Path("/home/rp/abhay_ws/sim_local/sim_modes")
LEVER = 30.0 * np.pi / 180  # mm per deg (validate_goal_field's arc length)
FAR_MM = 15.0               # farther than this from every roadmap pose: "clear" (not in contact with the eyelet)
SHORT = {"mid/front": "mid / front", "mid/front/back-off-y": "back off -y", "-y/front": "-y / front",
         "threaded": "threaded", "+y/front": "+y / front", "mid/front/back-off+y": "back off +y", "other": "other"}
# layout (x, y) per route-mode signature: the approach on the left/right/middle, backing-off below, threaded on top
LAYOUT = {"-y/front": (-1.3, -0.5), "mid/front": (0.0, 0.25), "+y/front": (1.3, -0.5), "threaded": (0.0, 1.3),
          "mid/front/back-off-y": (-0.5, -0.75), "mid/front/back-off+y": (0.5, -0.75), "other": (0.0, -1.6)}
MIN_EDGE = 10  # transitions: fewer than this are not drawn


class ModeGraph:
    def __init__(self, root=SIM_MODES):
        n = np.load(root / "nodes.npz")
        r = np.load(root / "route_labels.npz", allow_pickle=True)
        self.label, self.names = r["label"], [str(s) for s in r["names"]]
        P = n["poses"].astype(float)
        self.tree = cKDTree(np.c_[P[:, :3], P[:, 3:] * LEVER])
        pred, lab = n["pred"], self.label
        ok = pred >= 0
        a, b = lab[ok], lab[pred[ok]]
        k = len(self.names)
        self.W = np.zeros((k, k), int)
        np.add.at(self.W, (a[a != b], b[a != b]), 1)
        self.goal_mode = int(lab[0])  # node 0 is the goal (pre-assembly)
        self.pos = np.array([LAYOUT.get(s, (0.0, -2.0)) for s in self.names])
        self.short = [SHORT.get(s, s) for s in self.names]

    def classify(self, h6):
        """(mode index or -1 if farther than FAR_MM from the roadmap, distance mm-eq)."""
        h = np.asarray(h6, float)
        d, i = self.tree.query(np.r_[h[:3], h[3:] * LEVER])
        return (int(self.label[i]) if d <= FAR_MM else -1), float(d)

    def name(self, m):
        return "clear of the eyelet" if m < 0 else self.short[m]

    def edges(self):
        """[(i, j, count)] undirected, count = both directions."""
        S = self.W + self.W.T
        return [(i, j, int(S[i, j])) for i in range(len(S)) for j in range(i + 1, len(S)) if S[i, j] >= MIN_EDGE]

    def draw(self, ax, true_mode=None, bel_mode=None, title="mode graph (sim only)"):
        """The graph on a matplotlib axes: modes as circles (the goal's mode ringed gold), edges by transition count;
        the TRUE mode filled blue, the BELIEVED mode ringed green (both: blue with a green ring)."""
        E = self.edges()
        cmax = max(c for _, _, c in E) if E else 1
        for i, j, c in E:
            (x0, y0), (x1, y1) = self.pos[i], self.pos[j]
            ax.plot([x0, x1], [y0, y1], "-", color="0.6", lw=0.6 + 3.0 * np.log1p(c) / np.log1p(cmax), zorder=1)
        for m, (x, y) in enumerate(self.pos):
            fc = "#4f7fd9" if m == true_mode else "white"
            ec = "#2fa84f" if m == bel_mode else ("#d4a017" if m == self.goal_mode else "0.3")
            lw = 3.5 if m == bel_mode else (2.5 if m == self.goal_mode else 1.0)
            ax.scatter([x], [y], s=900, c=fc, edgecolors=ec, linewidths=lw, zorder=3)
            ax.text(x, y - 0.32, self.short[m], ha="center", va="top", fontsize=8, zorder=4)
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-2.0, 1.7)
        ax.set_aspect("equal")
        ax.axis("off")
        tm = "--" if true_mode is None else self.name(true_mode)
        bm = "--" if bel_mode is None else self.name(bel_mode)
        ax.set_title(f"{title}\ntrue: {tm}   believed: {bm}", fontsize=9)
        ax.text(1.7, 1.65, "fill blue = true\nring green = believed\nring gold = goal's mode", ha="right", va="top",
                fontsize=7, color="0.3")

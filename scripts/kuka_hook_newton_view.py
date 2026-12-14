#!/usr/bin/env python3
"""The hook cell in Newton's OpenGL viewer, as cable-assembly's sim/scripts/live_view_gl.py shows its BNC cell: the iiwa
14 (Menagerie's model, set from joints by forward kinematics on the CPU: nothing is simulated here), the hook (CAD) on
its flange, the eyelet (CAD) and the table.

It shows whatever streams to it (kuka_hook_live.LiveView, UDP 6009): the robot (kuka_hook_deploy robot,
kuka_hook_probe, kuka_hand_guide) or the Newton cell (kuka_hook_newton run); or it replays a recorded run
(episode_NNN.npz, robot or Newton), each step's joints and its 10 ms flange samples, with the run's log lines.

    /media/rp/Elements1/abhay_ws/envs/newton_hook/bin/python scripts/kuka_hook_newton_view.py \
        --flange-to-hook ... --success-flange ...           # live; start the run in any order
    ... --replay RUN_DIR [--episode N] [--speed 0.5] [--loop]
    hook_rl/deploy/hardware_v7.sh view | replay RUN_DIR        (this cell's mount and seat)
    --headless --duration-s 5 --screenshot out.png [--start-s 12]

THE SCENE (robot base frame): the arm (from measured joints it puts the flange within 0.16 mm / 0.11 deg of Sunrise's
measured pose); the hook (orange) at the run's mount (known: it rides the flange) and its holder (grey: the collar
round the shaft and the 80 mm adapter, kuka_hook_holder; --adapter-mm, --no-holder); the REAL EYELET (blue) at the
run's true pose; and, when the run's belief differs from it by > 0.5 mm / 0.5 deg, the ESTIMATED EYELET (green,
translucent): the believed pose the policy acts in, named by a legend while both are drawn. It moves when the belief
does (a closed-loop estimate, kuka_hook_smc: live as it happens, and in replays from the episode's per-step belief)
and merges with the real one when the estimate is right. The table's top at --table-mm over --table-xy (its extent
a guess: set the bench's). Nothing else of the cell (fixtures, cables) is modelled. The panel: LIVE / NO DATA /
REPLAY, the run's last log line, the hook in the real and in the estimated eyelet frame, the estimate's error, the
arm's lowest point above the table. ESTIMATOR ERROR (open at the start; the panel's checkbox, --no-estimator-plot to
start without): a window plotting each of the trial's eyelet estimates' error from the real eyelet against the call
(call 0 the prior): only the axes the estimator solves for, signed, and their combined error (|x y z| mm; with
--est-axes 6dof also the rotation's, and its angle). Known axes (the rotation, under xyz) and the fit's residuals are
left out. Live from the run's stream (kuka_hook_live est), in a replay from the run's trials.jsonl (robot) or
summary.json (Newton) up to the step shown.
Out of sync the arm is drawn grey. Mouse: left-drag orbits, right-drag pans, wheel zooms; H hides the panels.
"""

import argparse
import json
import math
import os
import re
import socket
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--flange-to-hook", type=float, nargs=6, help="KUKA mm, deg (live; a replay reads its run's)")
parser.add_argument("--success-flange", type=float, nargs=6, help="KUKA mm, deg: the taught (calibrated) pose")
parser.add_argument("--replay", help="an episode_NNN.npz or a run directory")
parser.add_argument("--episode", type=int, help="with a run directory: only this episode")
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--loop", action="store_true")
parser.add_argument("--start-s", type=float, default=0.0, help="replay from this time")
parser.add_argument("--port", type=int, default=6009)
parser.add_argument("--bind", default="127.0.0.1", help="0.0.0.0 for a run on another PC")
parser.add_argument("--table-mm", type=float, default=33.0)
parser.add_argument("--table-xy", type=float, nargs=4, default=[0.25, 1.0, -0.7, 0.3], metavar=("X0", "X1", "Y0", "Y1"),
                    help="the table's extent, base frame, m (a guess: set the bench's)")
parser.add_argument("--eye", type=float, nargs=3, default=(1.35, 0.55, 0.75), help="camera position, m")
parser.add_argument("--lookat", type=float, nargs=3, default=(0.42, -0.15, 0.2), help="camera target, m")
parser.add_argument("--size", type=int, nargs=2, default=(1600, 900))
parser.add_argument("--fps", type=float, default=60.0)
parser.add_argument("--stale-s", type=float, default=2.0, help="live: no sample for this long = NO DATA")
parser.add_argument("--results-root", default="/home/rp/abhay_ws/sunrise-wrapper-abhay/results",
                    help="success tracker: where a paper-pipeline run's trial_*/metadata.json are, for the average time "
                         "per trial when its tally does not carry it (runs started before 2026-12-12 16:00)")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--duration-s", type=float)
parser.add_argument("--screenshot", help="on exit, save the view to this png")
parser.add_argument("--screenshot-ui", action="store_true", help="include the panels in the screenshot even when headless")
parser.add_argument("--cuda", action="store_true", help="let Warp use CUDA (default: hidden; the FK runs on the CPU)")
parser.add_argument("--adapter-mm", type=float, help="how far the holder's adapter reaches below the flange face "
                                                     "(default: down to the collar, kuka_hook_holder)")
parser.add_argument("--no-holder", action="store_true", help="don't draw the hook's holder")
parser.add_argument("--estimator-plot", action="store_true", help="(the default now) open the estimator error window")
parser.add_argument("--no-estimator-plot", action="store_true", help="start with the estimator error window closed")
parser.add_argument("--part", choices=("hook", "clip", "bnc"), default="hook",
                    help="the parts drawn (2026-12-12): hook + eyelet (contact-sampling meshes), or clip + rail (the checked "
                         "CAD, --cad-dir), or BNC plug + socket (2026-12-13: calibration.yaml's BNC CAD); --flange-to-hook / "
                         "--success-flange are then the part's mount and seat")
parser.add_argument("--cad-dir", default=None,
                    help="--part clip: Clip.obj and Rail.obj (metres, assembled placement; default sunrise-wrapper-abhay "
                         "assets/cad/clip); --part bnc: bnc_peg.stl and bnc_hole.stl (mm; default assets/cad/BNC)")
parser.add_argument("--mode-labels", default=None,
                    help="graph panel: labelled contact poses (contact_cone_modes.py npz: pose x y z mm a b c deg, labels); "
                         "default per --part: sim_local/viewer_clip/cone_clip_w0.npz, sim_local/viewer_bnc/cone_bnc_w0.npz")
parser.add_argument("--mode-transitions", default=None,
                    help="graph panel: mode transitions in the sim sweeps (cone_transitions.py json)")
parser.add_argument("--mode-frame-g", type=float, nargs=3, default=None, metavar=("GX", "GZ", "GB"),
                    help="graph panel: the labelled poses' frame offset T(G) = [Ry(gb deg), (gx, 0, gz) mm] (the clip "
                         "maps' G2), undone so they are in the CAD (calibrated) frame; 0 0 0 for none (default: clip -0.25 0 -1, "
                         "bnc 0 0 0: its CODA map is in the CAD frame)")
parser.add_argument("--mode-radius", type=float, default=3.0, help="graph panel: mm-eq to the nearest labelled pose, else free")
parser.add_argument("--mode-panel", choices=("cone", "route", "graph", "both", "none"), default=None,
                    help="contact-mode panel: cone = the data-driven constraint-cone + HDBSCAN modes the controller's sim "
                         "modal recovery uses (hook default, 2026-12-12); route = the older sim-only route-mode graph; "
                         "graph = the constraint-cone + HDBSCAN modes as a transition graph (clip default; --mode-labels, "
                         "--mode-transitions)")
parser.add_argument("--mode-bank", default="/home/rp/abhay_ws/sim_local/auto_traj/deploy_hook/bank.npz",
                    help="cone panel: the modal bank (labelled mode poses; auto_traj_modal_bank.py)")
parser.add_argument("--estimate", choices=("hook", "eyelet", "both"), default="eyelet",
                    help="how the estimate is drawn (green, translucent): the ESTIMATED EYELET (default; the only "
                         "uncertain part: the hook is known on the flange), or as another view of the same error the "
                         "estimated hook (true eyelet x inv(estimated eyelet) x hook: on the real hook when the estimate "
                         "is right), or both")
args = parser.parse_args()
if args.mode_panel is None:
    args.mode_panel = {"clip": "graph", "bnc": "graph"}.get(args.part, "cone")
_MODES = {"clip": ("/home/rp/abhay_ws/sim_local/viewer_clip/cone_clip_w0.npz",
                   "/home/rp/abhay_ws/sim_local/viewer_clip/transitions_clip.json", [-0.25, 0.0, -1.0]),
          # BNC (2026-12-13): constraint cone + HDBSCAN on the CODA sim map bnc_sim_cad_m1.csv (contact_cone_modes.py,
          # cone_transitions.py on gpu1 work/cone_bnc_cad): 8 modes, CAD frame
          "bnc": ("/home/rp/abhay_ws/sim_local/viewer_bnc/cone_bnc_w0.npz",
                  "/home/rp/abhay_ws/sim_local/viewer_bnc/transitions_bnc.json", [0.0, 0.0, 0.0])}
_md = _MODES.get(args.part, _MODES["clip"])
args.mode_labels = args.mode_labels or _md[0]
args.mode_transitions = args.mode_transitions or _md[1]
args.mode_frame_g = args.mode_frame_g if args.mode_frame_g is not None else _md[2]
if args.cad_dir is None:
    args.cad_dir = "/home/rp/abhay_ws/sunrise-wrapper-abhay/assets/cad/" + ("BNC" if args.part == "bnc" else "clip")
if args.part == "bnc":
    args.no_holder = True
    if tuple(args.eye) == (1.35, 0.55, 0.75) and tuple(args.lookat) == (0.42, -0.15, 0.2):  # aim at the socket
        args.eye, args.lookat = (1.10, 0.37, 0.44), (0.69, -0.01, 0.08)
if args.part == "clip":
    args.no_holder = True
    if tuple(args.eye) == (1.35, 0.55, 0.75) and tuple(args.lookat) == (0.42, -0.15, 0.2):  # the hook's defaults: aim at the rail
        args.eye, args.lookat = (1.05, 0.25, 0.42), (0.64, -0.13, 0.06)
if not args.cuda:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before Warp loads: no CUDA context, the GPU left to the run

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
import warp as wp  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import newton  # noqa: E402
from newton.viewer import ViewerGL  # noqa: E402

import kuka_hook_deploy as D  # noqa: E402
import kuka_hook_holder as HD  # noqa: E402
import kuka_hook_live as L  # noqa: E402
from kuka_hook_newton import EYELET_YAW_DEG, HOOK_YAW_DEG, INCH, PARTS, SEED_Q_DEG, tf_np, tf_wp  # noqa: E402

IIWA_XML = Path("/home/rp/abhay_ws/peg_in_hole_dm_env/assets/kuka_iiwa_14/iiwa14.xml")  # kuka_hook_sim's
COLOURS = {"hook": (0.95, 0.55, 0.15), "eyelet": (0.25, 0.45, 0.85), "table": (0.62, 0.52, 0.40),
           "estimate": (0.30, 0.85, 0.45), "holder": HD.COLOUR}
BELIEF_OPACITY = 0.45
STATUS = {"live": (0.4, 0.87, 0.4, 1.0), "replay": (1.0, 0.73, 0.2, 1.0), "stale": (1.0, 0.4, 0.33, 1.0),
          "waiting": (0.67, 0.67, 0.67, 1.0)}
FOV_DEG = 36.0


def kuka(v):
    return D.kuka_tf(np.asarray(v[:3]) * 1e-3, v[3:])


def part(name, yaw_deg):
    m = trimesh.load(PARTS / f"{name}.stl", force="mesh")
    v = (m.vertices * INCH) @ Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix().T
    return newton.Mesh(v.astype(np.float32), np.asarray(m.faces, dtype=np.int32).reshape(-1))


def build_model():
    b = newton.ModelBuilder()
    b.add_mjcf(str(IIWA_XML), floating=False, ignore_classes=("collision",))  # its visual meshes only
    b.add_ground_plane(height=0.0)
    if args.table_mm > 0:
        x0, x1, y0, y1 = args.table_xy
        h = args.table_mm * 5e-4
        b.add_shape_box(-1, xform=wp.transform(wp.vec3((x0 + x1) / 2, (y0 + y1) / 2, h), wp.quat_identity()),
                        hx=(x1 - x0) / 2, hy=(y1 - y0) / 2, hz=h, color=COLOURS["table"], label="table")
    return b.finalize(device="cpu")


class Tint:
    """The arm in its colours while in sync, grey while not (what is drawn is then where it was)."""

    def __init__(self, model):
        self.model, self.colors = model, model.shape_color.numpy().copy()
        arm = model.shape_body.numpy() >= 0
        self.grey = self.colors.copy()
        self.grey[arm] = (0.42 + 0.3 * (self.colors[arm] @ np.array([0.299, 0.587, 0.114])))[:, None]
        self.synced = None

    def show(self, synced):
        if synced != self.synced:
            self.synced = synced
            self.model.shape_color.assign(self.colors if synced else self.grey)


CLIP_MESH_TO_FRAME = (np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float), np.array([-1.613, 0.0, 5.248]))  # calibration.yaml


def clip_part(name):
    """A checked clip CAD mesh (metres, assembled placement) in the clip hole / peg frame (calibration.yaml: mesh_to_frame)."""
    m = trimesh.load(Path(args.cad_dir) / name, force="mesh")
    R, t = CLIP_MESH_TO_FRAME
    v = ((m.vertices * 1000.0) @ R.T + t) * 1e-3
    return newton.Mesh(v.astype(np.float32), np.asarray(m.faces, dtype=np.int32).reshape(-1)), v


BNC_MESH_TO_FRAME = (np.eye(3), np.array([-5.0, 5.0, 0.0]))  # calibration.yaml families.BNC.cad (mm)


def bnc_part(name):
    """A BNC CAD mesh (mm, assembled placement) in the BNC hole / peg frame (calibration.yaml: mesh_to_frame)."""
    m = trimesh.load(Path(args.cad_dir) / name, force="mesh")
    R, t = BNC_MESH_TO_FRAME
    v = (m.vertices @ R.T + t) * 1e-3
    return newton.Mesh(v.astype(np.float32), np.asarray(m.faces, dtype=np.int32).reshape(-1)), v


class Parts:
    """The hook and its holder on the flange, the real eyelet and the estimated (believed) one: drawn each frame.
    --part clip: the clip on the flange and the rail (the same names are kept: hook = the part on the flange)."""

    def __init__(self):
        if args.part == "clip":
            (self.hook, self.peg_v), (self.eyelet, _) = clip_part("Clip.obj"), clip_part("Rail.obj")
        elif args.part == "bnc":
            (self.hook, self.peg_v), (self.eyelet, _) = bnc_part("bnc_peg.stl"), bnc_part("bnc_hole.stl")
        else:
            self.hook, self.eyelet = part("hook", HOOK_YAW_DEG), part("eyelet", EYELET_YAW_DEG)
            self.peg_v = None
        self.holder, self.belief_shown = {}, False  # holder meshes per mount (a replay's episodes carry their own)

    @staticmethod
    def _draw(viewer, name, mesh, T, colour, opacity=1.0, hidden=False):
        viewer.log_shapes(name, newton.GeoType.MESH, (1.0, 1.0, 1.0), wp.array([tf_wp(T)], dtype=wp.transform, device="cpu"),
                          colors=wp.array([wp.vec3(*colour)], dtype=wp.vec3, device="cpu"), geo_src=mesh, hidden=hidden,
                          opacities=wp.array([opacity], dtype=wp.float32, device="cpu"))

    def draw(self, viewer, T_flange, T_fh, T_true, T_bel):
        self._draw(viewer, "/hook", self.hook, T_flange @ T_fh, COLOURS["hook"])
        if not args.no_holder:
            key = T_fh.tobytes()
            if key not in self.holder:
                self.holder[key] = HD.newton_meshes(T_fh, args.adapter_mm, edge=None)
            for name, mesh in self.holder[key]:
                self._draw(viewer, f"/holder_{name}", mesh, T_flange, COLOURS["holder"])
        self._draw(viewer, "/eyelet", self.eyelet, T_true, COLOURS["eyelet"])
        off = T_bel is not None and (np.linalg.norm(T_bel[:3, 3] - T_true[:3, 3]) > 5e-4 or Rotation.from_matrix(
            T_bel[:3, :3] @ T_true[:3, :3].T).magnitude() > np.deg2rad(0.5))
        self._draw(viewer, "/belief", self.eyelet, T_bel if off else T_true, COLOURS["estimate"], BELIEF_OPACITY,
                   hidden=not off or args.estimate == "hook")
        T_hook = T_flange @ T_fh
        T_hook_est = T_true @ D.inv_tf(T_bel) @ T_hook if off else T_hook   # the hook as the estimate places it
        self._draw(viewer, "/belief_hook", self.hook, T_hook_est, COLOURS["estimate"], BELIEF_OPACITY,
                   hidden=not off or args.estimate == "eyelet")
        self.belief_shown = off


class Legend:
    """Which eyelet is which, while both are drawn (bottom right, clear of the panels)."""

    ROWS = (("hook", 1.0, {"clip": "real clip (measured)", "bnc": "real BNC plug (measured)"}.get(args.part, "real hook (measured)")),
            ("eyelet", 1.0, {"clip": "real rail (true pose)", "bnc": "real BNC socket (true pose)"}.get(args.part, "real eyelet (true pose)")),
            ("estimate", BELIEF_OPACITY, {"hook": "estimated hook (where the estimate puts it)",
                                          "eyelet": "estimated eyelet (belief: the pose the policy acts in)",
                                          "both": "estimate: hook and eyelet as the belief has them"}[args.estimate]))

    def __init__(self, parts):
        self.parts = parts

    def draw(self, imgui):
        if not self.parts.belief_shown:
            return
        size = imgui.get_io().display_size
        imgui.set_next_window_pos(imgui.ImVec2(size.x - 12, size.y - 12), imgui.Cond_.first_use_ever, imgui.ImVec2(1, 1))
        imgui.begin("Legend", None, imgui.WindowFlags_.always_auto_resize | imgui.WindowFlags_.no_collapse)
        for key, opacity, label in self.ROWS:
            imgui.color_button(f"##{key}", imgui.ImVec4(*COLOURS[key], opacity), imgui.ColorEditFlags_.no_tooltip,
                               imgui.ImVec2(16, 16))
            imgui.same_line()
            imgui.text(label)
        imgui.end()


class Estimates:
    """The estimator error window (module docstring): shown while self.shown, the trial's estimates (rows: call, step,
    x, y, z mm, rx, ry, rz deg, P, used; each the estimate's pose in the real eyelet's frame, so 0 is right) against the
    call, call 0 the prior. Only the axes the estimator solves for, each signed, and their combined error: the
    translation always; the rotation only when the estimates move it (--est-axes 6dof). With xyz every estimate keeps
    the prior's rotation, a known axis, so its rotation columns are all alike, and that is how it is told apart."""

    AXES = ("x", "y", "z", "rx", "ry", "rz")
    COMBINED = (0.92, 0.92, 0.92, 1.0)  # the combined error: light and heavier than the axes' lines
    ZERO = (0.6, 0.6, 0.6, 0.5)

    def __init__(self, shown):
        self.shown, self.title, self.rows, self.implot = shown, "", np.zeros((0, 10)), None

    def set(self, title, rows):
        self.title, self.rows = title, np.asarray(rows, dtype=float).reshape(-1, 10)

    def rotation_estimated(self):
        """The estimates move the rotation (6dof), rather than all keeping the prior's (xyz: a known axis)."""
        R = self.rows
        return len(R) > 1 and float(np.nanmax(np.ptp(R[:, 5:8], axis=0))) > 1e-3

    def _spec(self, imgui, weight, color=None, marker=True):
        s = self.implot.Spec()
        s.line_weight = weight
        if marker:
            s.marker, s.marker_size = self.implot.Marker_.circle, 2.5 if color is None else 3.5
        if color is not None:
            s.line_color = s.marker_fill_color = s.marker_line_color = imgui.ImVec4(*color)
        return s

    def draw(self, imgui):
        if not self.shown:
            return
        if self.implot is None:
            from imgui_bundle import implot
            implot.create_context()
            self.implot = implot
        P = self.implot
        size = imgui.get_io().display_size
        imgui.set_next_window_pos(imgui.ImVec2(12, size.y - 12), imgui.Cond_.first_use_ever, imgui.ImVec2(0, 1))
        imgui.set_next_window_size(imgui.ImVec2(560, 430), imgui.Cond_.first_use_ever)
        _, self.shown = imgui.begin("Estimator error", self.shown, imgui.WindowFlags_.no_collapse)
        R = self.rows
        imgui.text(self.title[:90] if self.title else "no estimates yet")
        if len(R):
            x = R[:, 0].astype(np.float64)
            rot = self.rotation_estimated()
            groups = [("position", "mm", (2, 3, 4), "|x y z|")] + ([("rotation", "deg", (5, 6, 7), "angle")] if rot else [])
            text_h = imgui.get_text_line_height_with_spacing() * 2 + 8
            h = max(120.0, (imgui.get_content_region_avail().y - text_h) / len(groups))
            x0, x1 = -0.3, max(1.0, x[-1]) + 0.3
            for name, unit, cols, comb_name in groups:
                E = np.ascontiguousarray(R[:, cols], dtype=np.float64)
                comb = np.linalg.norm(E, axis=1)
                if P.begin_plot(f"{name} error ({unit}; 0 = right)##{unit}", imgui.ImVec2(-1, h)):
                    lim = max(2.0, float(np.nanmax(comb))) * 1.15
                    P.setup_axes("estimate (0 = the prior)", unit)
                    P.setup_legend(P.Location_.north, P.LegendFlags_.outside | P.LegendFlags_.horizontal)  # off the data
                    P.setup_axis_limits(P.ImAxis_.x1, x0, x1, P.Cond_.always)
                    P.setup_axis_limits(P.ImAxis_.y1, -lim, lim, P.Cond_.always)
                    P.plot_line("##zero", np.array([x0, x1]), np.zeros(2), self._spec(imgui, 1.0, self.ZERO, marker=False))
                    # the combined first: an axis carrying all the error lies on it and stays visible
                    P.plot_line(f"combined {comb_name}", x, comb, self._spec(imgui, 3.0, self.COMBINED))
                    for j, c in enumerate(cols):
                        P.plot_line(self.AXES[c - 2], x, np.ascontiguousarray(E[:, j]), self._spec(imgui, 1.5))
                    P.end_plot()

            def off(r):
                return f"{np.linalg.norm(r[2:5]):.1f} mm" + (f", {np.linalg.norm(r[5:8]):.1f} deg" if rot else "")

            if len(R) > 1:
                imgui.text(f"estimate {int(R[-1, 0])} (contacts to step {int(R[-1, 1])}): off by {off(R[-1])}")
            imgui.text(f"the prior: off by {off(R[0])}")
        imgui.end()


def replay_estimates(run_dir, scenes):
    """{episode: rows with the step each estimate was taken at} from a run's records: trials.jsonl (the robot's campaign,
    trial = episode) or summary.json episodes (the Newton cell); each estimate's pose in the true frame from its g (the
    starting belief's frame) and the episode's truth and starting belief."""
    run_dir, recs = Path(run_dir), {}
    if (run_dir / "trials.jsonl").exists():
        recs = {r["trial"]: r for r in (json.loads(line) for line in (run_dir / "trials.jsonl").read_text().splitlines()
                                        if line.strip())}
    elif (run_dir / "summary.json").exists():
        recs = dict(enumerate(json.loads((run_dir / "summary.json").read_text()).get("episodes", [])))
    out = {}
    for ep, (T_fh, T_true, T_bel0, bel_steps) in scenes.items():
        if bel_steps is not None and len(bel_steps):
            T_bel0 = bel_steps[0]
        def err6(T):
            e = D.inv_tf(T_true) @ T
            return [*(e[:3, 3] * 1e3), *np.degrees(Rotation.from_matrix(e[:3, :3]).as_rotvec())]
        rows = [[0, 0, *err6(T_bel0), np.nan, 1, -1]]
        for i, r in enumerate(recs.get(ep, {}).get("est_list", [])):
            g = np.asarray(r["g"], dtype=float)
            rows.append([i + 1, r["step"], *err6(T_bel0 @ D.pose_tf(g[:3], g[3:])), r["p"], float(r["used_as_belief"]),
                         r.get("applied", r["step"])])
        out[ep] = np.array(rows, dtype=float)
    return out


class Stream:
    """kuka_hook_live's datagrams, read without blocking; the newest kept (and the newest estimates, which come with
    only some of them)."""

    def __init__(self, bind, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((bind, port))
        self.sock.setblocking(False)
        self.latest, self.sender, self.t_rx, self.arrivals = None, None, None, []
        self.est = self.tally = None
        self.modal = None  # the controller's last sim modal decision (kuka_hook_live docstring, modal)
        self.trial, self.clock_off = None, 0.0  # the trial's clock (kuka_hook_live.LiveView.trial); sender - viewer clocks

    def poll(self):
        got = False
        while True:
            try:
                data, addr = self.sock.recvfrom(65536)
            except (BlockingIOError, InterruptedError):
                return got
            try:
                msg = json.loads(data)
            except ValueError:
                continue
            q = msg.get("q") if isinstance(msg, dict) and msg.get("v") == 1 else None
            if not isinstance(q, list) or len(q) != 7 or not all(math.isfinite(x) for x in q):
                continue
            if self.sender != addr:
                print(f"[view] receiving from {addr[0]}:{addr[1]}", flush=True)
            self.latest, self.sender, self.t_rx = msg, addr, time.monotonic()
            if isinstance(msg.get("est"), dict):
                self.est = msg["est"]
            if isinstance(msg.get("tally"), dict):
                self.tally = msg["tally"]
            if isinstance(msg.get("modal"), dict):
                self.modal = msg["modal"]
            if isinstance(msg.get("trial"), dict):
                self.trial = msg["trial"]
            if isinstance(msg.get("t"), (int, float)):
                self.clock_off = time.time() - float(msg["t"])   # ~0 on one PC; the sender's clock on another
            self.arrivals.append(self.t_rx)
            got = True

    def rate_hz(self):
        now = time.monotonic()
        self.arrivals = [t for t in self.arrivals if now - t < 1.0]
        return len(self.arrivals)


def episode_lines(run_dir):
    """{episode: ({step: log line}, end line)} from a run's session.log."""
    out, ep = {}, None
    path = Path(run_dir) / "session.log"
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        m = re.match(r"=== episode (\d+)", line.strip())
        if m:
            ep = int(m.group(1))
            out[ep] = ({}, "")
        elif ep is not None:
            m = re.match(r"step\s+(\d+)\s", line)
            if m:
                out[ep][0][int(m.group(1))] = re.sub(r"\s+", " ", line.strip())
            elif line.startswith("{") and '"end"' in line:
                r = json.loads(line)
                out[ep] = (out[ep][0], f"end: {r['end']}" + (f" -> {r['outcome']}" if "outcome" in r else ""))
    return out


def timeline(paths, chain):
    """Replay frames [(t s, q, text, episode, step)] on the runs' own clock, and each episode's (T_fh, T_true,
    T_base_bel, its per-step belief or None)."""
    frames, scenes, clock = [], {}, 0.0
    for path in paths:
        ep = int(re.search(r"episode_(\d+)", path.name).group(1))
        lines, end = episode_lines(path.parent).get(ep, ({}, ""))
        z = np.load(path)
        scenes[ep] = (z["T_fh"], z["T_true"], z["T_base_bel"], z["bel_T"] if "bel_T" in z else None)
        q_steps = z["q"][:, :7]
        if "chunk_t" not in z:
            continue
        t, T, st = z["chunk_t"], z["chunk_T"], z["chunk_step"]
        t0 = t[0]
        q = q_steps[0]
        for k in range(len(q_steps)):
            text = f"episode {ep}  " + lines.get(k, f"step {k}")
            m = np.where(st == k)[0]
            ts = clock + (t[m[0]] - t0 if len(m) else (frames[-1][0] - clock + 1.0 if frames else 0.0))
            q = q_steps[k]
            frames.append((ts - 0.02, q, text, ep, k))
            if len(m):
                tk = t[m] - t[m[0]]
                keep = np.unique(np.searchsorted(tk, np.arange(0.0, tk[-1] + 1e-9, 1.0 / L.PATH_HZ)).clip(0, len(m) - 1))
                for i in keep:
                    q = chain.ik(T[m[i]], q)
                    frames.append((ts + tk[i], q, text, ep, k))
        clock = frames[-1][0] + 1.0
        frames.append((clock, q, f"episode {ep}  {end or 'ended'}", ep, len(q_steps) - 1))
        clock += 2.0
    return frames, scenes


def aim(viewer, eye, lookat):
    d = np.asarray(lookat, dtype=float) - np.asarray(eye, dtype=float)
    d /= np.linalg.norm(d)
    viewer.set_camera(wp.vec3(*map(float, eye)), math.degrees(math.asin(d[2])), math.degrees(math.atan2(d[1], d[0])))
    viewer.camera.fov = FOV_DEG


class Tracker:
    """The campaign's success tally (kuka_hook_campaign, live), top right: assembled / ran, rate and its 95% CI, the
    last outcomes (Y assembled, n failed, P paused, - skipped) and, for paper-pipeline runs, the average time per trial
    (all finished trials, and the assembled ones)."""

    def __init__(self, results_root=None):
        self.tally = None
        self.trial, self.clock_off = None, 0.0   # the trial timer (Stream.trial)
        self.results_root = Path(results_root) if results_root else None
        self._times_key, self._times = None, {}

    def _with_times(self, t):
        """The tally with the average time per trial added (mean_trial_s, mean_success_s), when it lacks them, from the
        run's trial_*/metadata.json under --results-root (trial_duration_s; read again only when 'ran' changes). Tallies
        from runs without such a directory (the SMC campaigns) are left as they are."""
        if t.get("mean_trial_s") is not None or self.results_root is None or not t.get("run"):
            return t
        key = (t["run"], t.get("ran"))
        if key != self._times_key:
            self._times_key, self._times = key, {}
            run = self.results_root / str(t["run"])
            if run.is_dir():
                dur, ok = [], []
                for f in sorted(run.glob("trial_*/metadata.json")):
                    try:
                        r = json.loads(f.read_text()).get("results") or {}
                    except (OSError, ValueError):  # a file being written
                        continue
                    d = r.get("trial_duration_s")
                    if r and isinstance(d, (int, float)) and math.isfinite(d):
                        dur.append(float(d))
                        if r.get("actual_success_end"):
                            ok.append(float(d))
                if dur:
                    self._times = {"mean_trial_s": sum(dur) / len(dur),
                                   "mean_success_s": (sum(ok) / len(ok)) if ok else None}
        return {**t, **self._times} if self._times else t

    @staticmethod
    def clock(sec):
        sec = max(0.0, float(sec))
        return f"{int(sec // 60)}:{int(sec % 60):02d}"

    def timer(self, now=None):
        """(label, time text, state, fraction of the limit or None, limit text) of the trial timer, or None. state:
        running, over (past the limit), ok, failed, ended."""
        t = self.trial
        if not isinstance(t, dict) or not isinstance(t.get("t0"), (int, float)):
            return None
        now = (time.time() if now is None else now) - self.clock_off
        end = t.get("end")
        el = (float(end) if isinstance(end, (int, float)) else now) - float(t["t0"])
        if not math.isfinite(el) or el < -5.0 or el > 86400.0:
            return None
        lim = t.get("limit")
        lim = float(lim) if isinstance(lim, (int, float)) and lim > 0 else None
        if isinstance(end, (int, float)):
            state = "ok" if t.get("ok") is True else ("failed" if t.get("ok") is False else "ended")
            tail = {"ok": "assembled", "failed": f"failed ({t.get('reason') or 'not assembled'})", "ended": "ended"}[state]
        else:
            state, tail = ("over" if lim is not None and el > lim else "running"), "running"
        _m = t.get("method")
        if not _m and self.tally:
            _o = self._alt_order(self.tally.get("run"))
            _m = _o[t["idx"] % len(_o)] if _o and isinstance(t.get("idx"), int) else None
        return (f"trial {t.get('idx', '?')}" + (f" {str(_m).upper()}" if _m else ""), self.clock(el), state, None if lim is None else min(1.0, max(0.0, el / lim)),
                tail + ("" if lim is None else f"  |  limit {self.clock(lim)}"))

    def draw_timer(self, imgui):
        tm = self.timer()
        if tm is None:
            return False
        label, text, state, frac, tail = tm
        col = {"running": (0.9, 0.9, 0.9, 1.0), "over": (1.0, 0.73, 0.2, 1.0), "ok": (0.4, 0.87, 0.4, 1.0),
               "failed": (1.0, 0.4, 0.33, 1.0), "ended": (0.67, 0.67, 0.67, 1.0)}[state]
        imgui.text(label)
        imgui.same_line()
        scaled = False
        try:
            imgui.set_window_font_scale(1.8)
            scaled = True
        except Exception:  # noqa: BLE001 -- an imgui without it: normal size
            pass
        imgui.text_colored(imgui.ImVec4(*col), text)
        if scaled:
            imgui.set_window_font_scale(1.0)
        if frac is not None:
            imgui.progress_bar(float(frac), imgui.ImVec2(230.0, 6.0), "")
        imgui.text_colored(imgui.ImVec4(0.67, 0.67, 0.67, 1.0), tail)
        return True

    def draw(self, imgui):
        if not self.tally and self.timer() is None:
            return
        from kuka_hook_smc import tally_text
        size = imgui.get_io().display_size
        imgui.set_next_window_pos(imgui.ImVec2(size.x - 12, 12), imgui.Cond_.first_use_ever, imgui.ImVec2(1, 0))
        imgui.begin("Success tracker", None, imgui.WindowFlags_.always_auto_resize | imgui.WindowFlags_.no_collapse)
        if self.draw_timer(imgui) and self.tally:
            imgui.separator()
        if not self.tally:
            imgui.end()
            return
        lines = tally_text(self._with_times(self.tally))
        rate = self.tally.get("rate")
        col = (0.4, 0.87, 0.4, 1.0) if rate is not None and rate >= 0.8 else (
            (1.0, 0.73, 0.2, 1.0) if rate is not None and rate >= 0.5 else (1.0, 0.4, 0.33, 1.0))
        imgui.text(lines[0])
        imgui.text_colored(imgui.ImVec4(*(col if rate is not None else (0.67, 0.67, 0.67, 1.0))), lines[1])
        for line in lines[2:]:
            imgui.text(line)
        try:
            self._draw_methods(imgui)
        except Exception as e:  # noqa: BLE001 -- never let the extra lines take the viewer down
            imgui.text(f"(per-method tally unavailable: {e!r})"[:80])
        imgui.end()

    RESULT_ROOTS = ("/home/rp/abhay_ws/sunrise-wrapper-a0/results",)   # besides --results-root (the BNC / CODA runs)

    def _run_dir(self, run):
        for root in ([self.results_root] if self.results_root is not None else []) + [Path(r) for r in self.RESULT_ROOTS]:
            d = Path(root) / str(run)
            if d.is_dir():
                return d
        return None

    def _alt_order(self, run):
        """The alternating run's method order (experiment_config.json: experiment_config.alternate.order), or None."""
        if getattr(self, "_order_key", None) != run:
            self._order_key, self._order = run, None
            d = self._run_dir(run) if run else None
            try:
                ec = json.loads((d / "experiment_config.json").read_text()).get("experiment_config") or {}
                alt = ec.get("alternate") or {}
                self._order = list(alt.get("order") or []) or None
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        return self._order

    def _methods_from_files(self, t):
        """Per-method tallies from the run's trial_*/metadata.json (experiment_config.alternate_method), for runs whose
        tally does not carry them; read again only when 'ran' changes."""
        key = (t.get("run"), t.get("ran"))
        if getattr(self, "_meth_key", None) != key:
            self._meth_key, self._meth = key, None
            d = self._run_dir(t.get("run")) if t.get("run") else None
            if d is not None:
                rows = []
                for f in sorted(d.glob("trial_*/metadata.json")):
                    try:
                        m = json.loads(f.read_text())
                    except (OSError, ValueError):
                        continue
                    r = m.get("results") or {}
                    name = ((m.get("setup") or {}).get("experiment_config") or {}).get("alternate_method")
                    if r and name:
                        dd = r.get("trial_duration_s")
                        rows.append((name, bool(r.get("actual_success_end")), float(dd) if isinstance(dd, (int, float)) else None))
                if rows:
                    out = {}
                    for name in dict.fromkeys(n for n, _, _ in rows):
                        ok = [s_ for n, s_, _ in rows if n == name]
                        ds = [x for n, _, x in rows if n == name and x is not None]
                        k, n_ = sum(ok), len(ok)
                        z = 1.96
                        if n_:
                            p_ = k / n_; dn = 1 + z * z / n_; c_ = (p_ + z * z / (2 * n_)) / dn
                            h_ = z * math.sqrt(p_ * (1 - p_) / n_ + z * z / (4 * n_ * n_)) / dn
                            ci = [c_ - h_, c_ + h_]
                        else:
                            ci = [None, None]
                        out[name] = {"assembled": k, "ran": n_, "rate": (k / n_) if n_ else None, "ci": ci,
                                     "mean_trial_s": (sum(ds) / len(ds)) if ds else None, "last": ["Y" if x else "n" for x in ok[-10:]]}
                    self._meth = out
        return self._meth

    def _current_method(self):
        cur = self.tally.get("current") if self.tally else None
        if cur:
            return cur
        t = self.trial if isinstance(self.trial, dict) else {}
        if t.get("method"):
            return t["method"]
        order = self._alt_order(self.tally.get("run")) if self.tally else None
        if order and isinstance(t.get("idx"), int):
            return order[t["idx"] % len(order)]
        return None

    def _draw_methods(self, imgui):
        methods = self.tally.get("methods") or self._methods_from_files(self.tally)
        if isinstance(methods, dict) and methods:   # alternating CODA / RL run (run_bnc_alternate, 2026-12-13)
            imgui.separator()
            imgui.text("per method (paired offsets):")
            for name, m in methods.items():
                r = m.get("rate")
                lo, hi = m.get("ci", [None, None])
                c = (0.4, 0.87, 0.4, 1.0) if r is not None and r >= 0.8 else (
                    (1.0, 0.73, 0.2, 1.0) if r is not None and r >= 0.5 else (1.0, 0.4, 0.33, 1.0))
                now = "> " if name == self._current_method() else "  "
                txt = (f"{now}{name.upper():5s} {m.get('assembled', 0)} / {m.get('ran', 0)}"
                       + (f"  ({100 * r:.0f}%, CI {100 * lo:.0f}-{100 * hi:.0f}%)" if r is not None and lo is not None else "")
                       + (f"  avg {self.clock(m['mean_trial_s'])}" if m.get("mean_trial_s") else ""))
                imgui.text_colored(imgui.ImVec4(*(c if r is not None else (0.67, 0.67, 0.67, 1.0))), txt)
                imgui.text_colored(imgui.ImVec4(0.67, 0.67, 0.67, 1.0), "        last: " + (" ".join(m.get("last", [])) or "--"))


class Modes:
    """The sim-only mode graph (hook_mode_graph: route modes of the CAD roadmap and their transitions), the hook's TRUE
    mode (its pose in the real eyelet) filled blue and its BELIEVED mode (its pose in the estimated eyelet) ringed
    green; the goal's mode ringed gold."""

    SIZE = (330.0, 300.0)

    def __init__(self):
        try:
            import hook_mode_graph as MG
            self.g = MG.ModeGraph()
        except Exception as e:  # noqa: BLE001 -- the viewer without it
            print(f"[view] mode graph unavailable: {e!r}", flush=True)
            self.g = None
        self.true = self.bel = None
        self.d = (np.nan, np.nan)

    def set(self, h_true, h_bel):
        if self.g is None:
            return
        (self.true, dt), (self.bel, db) = self.g.classify(h_true), self.g.classify(h_bel)
        self.d = (dt, db)

    def draw(self, imgui):
        if self.g is None or self.true is None:
            return
        size = imgui.get_io().display_size
        imgui.set_next_window_pos(imgui.ImVec2(size.x - 12, 150), imgui.Cond_.first_use_ever, imgui.ImVec2(1, 0))
        imgui.begin("Contact modes (sim-only graph)", None, imgui.WindowFlags_.always_auto_resize | imgui.WindowFlags_.no_collapse)
        imgui.text(f"true:     {self.g.name(self.true)}")
        imgui.text_colored(imgui.ImVec4(0.3, 0.85, 0.45, 1.0), f"believed: {self.g.name(self.bel)}")
        o = imgui.get_cursor_screen_pos()
        W, Hh = self.SIZE
        dl = imgui.get_window_draw_list()
        col = lambda r, g, b, a=1.0: imgui.get_color_u32(imgui.ImVec4(r, g, b, a))  # noqa: E731
        to = lambda xy: imgui.ImVec2(o.x + W / 2 + xy[0] * W / 3.8, o.y + Hh * 0.47 - xy[1] * Hh / 3.9)  # noqa: E731
        E = self.g.edges()
        cmax = max(c for _, _, c in E) if E else 1
        for i, j, c in E:
            dl.add_line(to(self.g.pos[i]), to(self.g.pos[j]), col(0.6, 0.6, 0.6),
                        1.0 + 4.0 * float(np.log1p(c) / np.log1p(cmax)))
        for m, xy in enumerate(self.g.pos):
            ctr = to(xy)
            dl.add_circle_filled(ctr, 15.0, col(0.31, 0.5, 0.85) if m == self.true else col(0.18, 0.18, 0.2))
            ring = (col(0.18, 0.66, 0.31), 4.0) if m == self.bel else (
                (col(0.83, 0.63, 0.09), 3.0) if m == self.g.goal_mode else (col(0.7, 0.7, 0.7), 1.0))
            dl.add_circle(ctr, 15.0, ring[0], 0, ring[1])
            label = self.g.short[m]
            dl.add_text(imgui.ImVec2(ctr.x - 3.2 * len(label), ctr.y + 17), col(0.9, 0.9, 0.9), label)
        imgui.dummy(imgui.ImVec2(W, Hh))
        imgui.text_colored(imgui.ImVec4(0.6, 0.6, 0.6, 1.0), "fill blue: true   ring green: believed   ring gold: goal")
        imgui.end()


class ConeModes:
    """The data-driven contact modes the controller's sim modal recovery uses (2026-12-12): constraint cone + HDBSCAN
    (c0-c5; c1-c5 adverse), from the modal bank's labelled poses. Classified as the controller does: the nearest
    labelled pose within label_radius mm-eq (1 deg = 0.52 mm), else 'free'. The hook's TRUE mode (its pose in the real
    eyelet) is filled blue, its BELIEVED mode (pose in the estimated eyelet: what the controller decides on) ringed
    green; adverse modes have a red rim. Below: the controller's last recovery decision (the stream's modal field)."""

    SIZE = (330.0, 190.0)
    LEVER = 30.0 * np.pi / 180.0

    def __init__(self, bank):
        self.ok, self.true = False, None
        try:
            from scipy.spatial import cKDTree
            z = np.load(bank, allow_pickle=True)
            P = np.asarray(z["poses"], float)
            self.labels = z["labels"].astype(str)
            self.adverse = set(z["adverse"].astype(str))
            self.tree = cKDTree(np.c_[P[:, :3], P[:, 3:] * self.LEVER])
            meta = Path(bank).with_name("modes_meta.json")
            self.meta = json.loads(meta.read_text()) if meta.exists() else {}
            self.radius = float(self.meta.get("label_radius_mm_eq", 10.0))
            rows = self.meta.get("contact_rows") or {}
            tot = max(sum(rows.values()), 1)
            self.modes = sorted(m for m in set(self.labels) if m.startswith("contact_"))
            self.share = {m: rows.get(m, 0) / tot for m in self.modes}
            self.ok = True
        except Exception as e:  # noqa: BLE001 -- the viewer without it
            print(f"[view] cone mode panel unavailable ({bank}): {e!r}", flush=True)
        self.true = self.bel = None
        self.d = (np.nan, np.nan)
        self.decision = None

    def classify(self, h6):
        h = np.asarray(h6, float)
        d, i = self.tree.query(np.r_[h[:3], h[3:] * self.LEVER])
        return (str(self.labels[i]) if d < self.radius else "free"), float(d)

    def set(self, h_true, h_bel):
        if not self.ok:
            return
        (self.true, dt), (self.bel, db) = self.classify(h_true), self.classify(h_bel)
        self.d = (dt, db)

    @staticmethod
    def short(m):
        return {"free": "free", "route_2": "wrong-way"}.get(m, m.replace("contact_", ""))

    def describe(self, m):
        if m == "free":
            return "free (no contact mode near)"
        if m == "route_2":
            return "wrong-way route (unreachable)"
        return f"{self.short(m)}  " + ("ADVERSE (blocks the forward move)" if m in self.adverse else "benign")

    def decision_text(self):
        d = self.decision or {}
        line = str(d.get("line") or "")
        if not line:
            return "recovery: -" if d else "recovery: (no decision received yet)"
        age = time.time() - float(d.get("t", time.time()))
        if "forward move clear" in line:
            what = "forward clear -> continue, no backtrack"
        elif "-> disassembly path" in line:
            key = line.split("-> disassembly path", 1)[1].split()[0]
            res = line.rsplit("resumes at", 1)[-1].strip() if "resumes at" in line else "?"
            what = f"blocked -> mode path {key.replace('contact_', '')}, then nominal at {res}"
        elif "no joinable" in line:
            what = "blocked, no joinable path -> " + ("continue forward" if "continue" in line else "backtrack")
        else:
            what = line[12:80]
        return f"recovery ({age:4.0f} s ago): {what}"

    def draw(self, imgui):
        if not self.ok or self.true is None:
            return
        size = imgui.get_io().display_size
        imgui.set_next_window_pos(imgui.ImVec2(size.x - 12, 150), imgui.Cond_.first_use_ever, imgui.ImVec2(1, 0))
        imgui.begin("Contact modes (constraint cone + HDBSCAN)", None,
                    imgui.WindowFlags_.always_auto_resize | imgui.WindowFlags_.no_collapse)
        imgui.text(f"true:     {self.describe(self.true)}   ({self.d[0]:.1f} mm-eq)")
        imgui.text_colored(imgui.ImVec4(0.3, 0.85, 0.45, 1.0),
                           f"believed: {self.describe(self.bel)}   ({self.d[1]:.1f} mm-eq)")
        o = imgui.get_cursor_screen_pos()
        W, Hh = self.SIZE
        dl = imgui.get_window_draw_list()
        col = lambda r, g, b, a=1.0: imgui.get_color_u32(imgui.ImVec4(r, g, b, a))  # noqa: E731
        nodes = self.modes + ["free"]
        n = len(nodes)
        for k, m in enumerate(nodes):
            ctr = imgui.ImVec2(o.x + W * (k + 0.5) / n, o.y + Hh * 0.42)
            r = 9.0 + 16.0 * float(np.sqrt(self.share.get(m, 0.0))) if m != "free" else 11.0
            dl.add_circle_filled(ctr, r, col(0.31, 0.5, 0.85) if m == self.true else col(0.18, 0.18, 0.2))
            dl.add_circle(ctr, r, col(0.85, 0.3, 0.25) if m in self.adverse else col(0.7, 0.7, 0.7), 0,
                          2.0 if m in self.adverse else 1.0)
            if m == self.bel:
                dl.add_circle(ctr, r + 5.0, col(0.18, 0.66, 0.31), 0, 4.0)
            lab = self.short(m)
            dl.add_text(imgui.ImVec2(ctr.x - 3.5 * len(lab), ctr.y + r + 8), col(0.9, 0.9, 0.9), lab)
            if m in self.share:
                pc = f"{100 * self.share[m]:.0f}%"
                dl.add_text(imgui.ImVec2(ctr.x - 3.5 * len(pc), ctr.y + r + 22), col(0.6, 0.6, 0.6), pc)
        imgui.dummy(imgui.ImVec2(W, Hh))
        imgui.text(self.decision_text())
        imgui.text_colored(imgui.ImVec4(0.6, 0.6, 0.6, 1.0),
                           "fill blue: true   ring green: believed   red rim: adverse   size/%: share of contact rows")
        imgui.end()


class ConeGraph:
    """The constraint-cone + HDBSCAN contact modes as a graph (2026-12-12, --mode-panel graph; the clip's default).
    Nodes: free space, the modes (size: share of the sim rows) and the seat; arrows: the mode-to-mode transitions seen in
    the sim sweeps (width: log count). The part's TRUE mode (its pose in the real hole) is filled blue, its BELIEVED mode
    (its pose in the estimated hole) ringed green, the last transitions of the true mode drawn as blue arrows, and the
    seat filled once the true pose is within the success tolerance. Classification: the nearest labelled contact pose
    within --mode-radius mm-eq (1 deg = 0.52 mm; for the clip the position along the rail is ignored, the rail being an
    extrusion), else free. Mode names come from the data (c0..); the short descriptions are for reading only."""

    SIZE = (440.0, 340.0)
    LEV = 0.52
    DESC = {"clip": {"c1": "rail-top push", "c4": "right arm on the rail edge", "c5": "c4, rolled", "c6": "c4, yawed",
                     "c0": "jam, 3 constraints", "c3": "pitched, arm under the lip", "c2": "pitched, arm under the lip"}}
    TOL = {"clip": ((3.0, None, 3.0), 3.0), "hook": ((5.0, 5.0, 10.0), 15.0), "bnc": ((3.0, 3.0, 3.0), 5.0)}   # (x, y, z mm), deg

    def __init__(self, labels_npz, transitions_json, frame_g, radius, part):
        self.ok, self.true, self.bel, self.trail, self.seated = False, None, None, [], False
        self.d = (np.nan, np.nan)
        self.part, self.radius = part, radius
        try:
            from scipy.spatial import cKDTree
            z = np.load(labels_npz)
            P = np.asarray(z["pose"], float)
            lab = np.asarray(z["labels"], int)
            gx, gz, gb = frame_g
            if any(abs(v) > 0 for v in frame_g):  # the rows were logged as T(G) X: X = T(G)^-1 X_g
                RG = Rotation.from_euler("y", gb, degrees=True)
                Rr = Rotation.from_euler("ZYX", P[:, 3:], degrees=True)
                P = np.c_[RG.inv().apply(P[:, :3] - np.array([gx, 0.0, gz])), (RG.inv() * Rr).as_euler("ZYX", degrees=True)]
            keep = lab >= 0
            P, lab = P[keep], lab[keep]
            self.labels = np.array([f"c{k}" for k in lab])
            self.tree = cKDTree(self.feat(P))
            T = json.loads(Path(transitions_json).read_text())
            self.share = {k: float(v) for k, v in (T.get("share_rows") or {}).items()}
            self.edges = [(k.split("->")[0], k.split("->")[1], int(c)) for k, c in (T.get("edges") or {}).items()]
            modes = sorted(set(self.labels), key=lambda m: -self.share.get(m, 0.0))
            zmean = {m: float(P[self.labels == m, 2].mean()) for m in modes}
            self.nodes = ["FREE"] + modes + ["SEAT"]
            self.pos = {"FREE": (0.5, 0.05), "SEAT": (0.5, 0.95)}
            levels = sorted({int(round(zmean[m] / 3.0)) for m in modes}, reverse=True)   # rows by height, 3 mm bins
            for li, lev in enumerate(levels):
                ms = sorted((m for m in modes if int(round(zmean[m] / 3.0)) == lev), key=lambda m: -self.share.get(m, 0.0))
                y = 0.24 + 0.52 * li / max(len(levels) - 1, 1)
                for k, m in enumerate(ms):
                    self.pos[m] = ((k + 0.5) / len(ms), y)
            self.desc = self.DESC.get(part, {})
            self.ok = True
            print(f"[view] mode graph: {len(modes)} modes, {len(self.edges)} transition kinds, {len(P)} labelled poses", flush=True)
        except Exception as e:  # noqa: BLE001 -- the viewer without it
            print(f"[view] mode graph unavailable ({labels_npz}): {e!r}", flush=True)

    def feat(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        cols = [P[:, 0]] + ([] if self.part == "clip" else [P[:, 1]]) + [P[:, 2]] + [P[:, k] * self.LEV for k in (3, 4, 5)]
        return np.stack(cols, 1)

    def classify(self, p_mm, rv_deg):
        abc = Rotation.from_rotvec(rv_deg, degrees=True).as_euler("ZYX", degrees=True)
        d, i = self.tree.query(self.feat(np.r_[p_mm, abc])[0])
        return (str(self.labels[i]) if d < self.radius else "FREE"), float(d), abc

    def set(self, h_true, h_bel):
        if not self.ok:
            return
        self.true, dt, abc = self.classify(h_true[:3], h_true[3:])
        self.bel, db, _ = self.classify(h_bel[:3], h_bel[3:])
        self.d = (dt, db)
        (tx, ty, tz), tr = self.TOL.get(self.part, self.TOL["clip"])
        p = h_true[:3]
        self.seated = (abs(p[0]) <= tx and (ty is None or abs(p[1]) <= ty) and abs(p[2]) <= tz
                       and np.all(np.abs(abc) <= tr))
        cur = "SEAT" if self.seated else self.true
        if not self.trail or self.trail[-1] != cur:
            self.trail = (self.trail + [cur])[-10:]

    def name(self, m):
        if m in (None, "FREE"):
            return "free (no labelled contact pose near)"
        return f"{m}  ({self.desc[m]})" if m in self.desc else m

    def draw(self, imgui):
        if not self.ok or self.true is None:
            return
        size = imgui.get_io().display_size
        imgui.set_next_window_pos(imgui.ImVec2(size.x - 12, 150), imgui.Cond_.first_use_ever, imgui.ImVec2(1, 0))
        imgui.begin("Contact modes: transition graph (constraint cone + HDBSCAN)", None,
                    imgui.WindowFlags_.always_auto_resize | imgui.WindowFlags_.no_collapse)
        imgui.text(f"true:     {'SEATED' if self.seated else self.name(self.true)}   ({self.d[0]:.1f} mm-eq)")
        imgui.text_colored(imgui.ImVec4(0.3, 0.85, 0.45, 1.0), f"believed: {self.name(self.bel)}   ({self.d[1]:.1f} mm-eq)")
        o = imgui.get_cursor_screen_pos()
        W, H = self.SIZE
        dl = imgui.get_window_draw_list()
        col = lambda r, g, b, a=1.0: imgui.get_color_u32(imgui.ImVec4(r, g, b, a))  # noqa: E731
        xy = lambda m: np.array([o.x + 24 + (W - 48) * self.pos[m][0], o.y + 14 + (H - 28) * self.pos[m][1]])  # noqa: E731
        rad = lambda m: 13.0 if m in ("FREE", "SEAT") else 9.0 + 17.0 * float(np.sqrt(self.share.get(m, 0.0)))  # noqa: E731
        V = lambda v: imgui.ImVec2(float(v[0]), float(v[1]))  # noqa: E731
        cmax = max((c for _, _, c in self.edges), default=1)
        recent = set(zip(self.trail[:-1], self.trail[1:]))
        pairs = {(a, b) for a, b, _ in self.edges}
        for a, b, c in self.edges:
            if a not in self.pos or b not in self.pos:
                continue
            p0, p1 = xy(a), xy(b)
            u = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6)
            n = np.array([-u[1], u[0]]) * (3.5 if (b, a) in pairs else 0.0)   # two-way pairs side by side
            q0, q1 = p0 + u * rad(a) + n, p1 - u * (rad(b) + 2.0) + n
            on = (a, b) in recent
            colr = col(0.31, 0.55, 0.95) if on else col(0.62, 0.62, 0.62, 0.75)
            w = (1.0 + 3.5 * float(np.log1p(c) / np.log1p(cmax))) * (1.6 if on else 1.0)
            dl.add_line(V(q0), V(q1), colr, w)
            tip, back = q1, q1 - u * (7.0 + w)
            side = np.array([-u[1], u[0]]) * (3.5 + 0.6 * w)
            dl.add_triangle_filled(V(tip), V(back + side), V(back - side), colr)
        for m in self.nodes:
            ctr, r = xy(m), rad(m)
            filled = (m == "SEAT" and self.seated) or (m == self.true and not self.seated)
            dl.add_circle_filled(V(ctr), r, col(0.31, 0.5, 0.85) if filled else col(0.18, 0.18, 0.2))
            dl.add_circle(V(ctr), r, col(0.83, 0.63, 0.09) if m == "SEAT" else col(0.7, 0.7, 0.7), 0, 3.0 if m == "SEAT" else 1.0)
            if m == self.bel:
                dl.add_circle(V(ctr), r + 5.0, col(0.18, 0.66, 0.31), 0, 3.5)
            lab = m.lower() if m in ("FREE", "SEAT") else m
            dl.add_text(V(ctr + np.array([-3.5 * len(lab), -7.0])), col(0.95, 0.95, 0.95), lab)
            sub = self.desc.get(m, "") + (f"  {100 * self.share[m]:.1f}%" if m in self.share and m != "FREE" else "")
            if sub:
                dl.add_text(V(ctr + np.array([-3.1 * len(sub), r + 3.0])), col(0.65, 0.65, 0.65), sub)
        imgui.dummy(imgui.ImVec2(W, H))
        imgui.text_colored(imgui.ImVec4(0.6, 0.6, 0.6, 1.0),
                           "fill blue: true   ring green: believed   blue arrows: this trial   width: sim transitions")
        imgui.end()


class Panel:
    def __init__(self, title, estimates=None):
        self.title, self.content, self.estimates = title, None, estimates

    def draw(self, imgui):
        if self.content is None:
            return
        state, status, *lines = self.content
        imgui.set_next_window_pos(imgui.ImVec2(330, 12), imgui.Cond_.first_use_ever)
        imgui.begin(self.title, None, imgui.WindowFlags_.always_auto_resize | imgui.WindowFlags_.no_collapse)
        imgui.text_colored(imgui.ImVec4(*STATUS[state]), status)
        for line in lines:
            imgui.text(line)
        if self.estimates is not None:
            _, self.estimates.shown = imgui.checkbox("estimator error", self.estimates.shown)
        imgui.end()


def main():
    chain = L.Chain()
    model = build_model()
    state = model.state()
    labels = [lab.rsplit("/", 1)[-1] for lab in model.body_label]
    link7 = labels.index("link7")
    q_model = model.joint_q.numpy().copy()
    joint_q = wp.array(q_model, dtype=float, device="cpu")
    frames = stream = None
    T_fh = T_true = T_bel = bel_steps = None
    if args.replay:
        rp = Path(args.replay)
        paths = [rp] if rp.suffix == ".npz" else sorted(rp.glob("episode_*.npz"))
        if args.episode is not None:
            paths = [p for p in paths if p.name == f"episode_{args.episode:03d}.npz"]
        if not paths:
            raise SystemExit(f"no episodes in {rp}")
        frames, scenes = timeline(paths, chain)
        times = np.array([f[0] for f in frames])
        print(f"[view] replaying {len(paths)} episode(s) from {rp}: {times[-1]:.0f} s", flush=True)
    else:
        if not (args.flange_to_hook and args.success_flange):
            raise SystemExit("live: give --flange-to-hook and --success-flange (or hardware_v7.sh view)")
        T_fh = kuka(args.flange_to_hook)
        T_true = kuka(args.success_flange) @ T_fh
        stream = Stream(args.bind, args.port)
        print(f"[view] listening on udp://{args.bind}:{args.port}; start a run (--live-view) in any order", flush=True)
    viewer = ViewerGL(width=args.size[0], height=args.size[1], headless=args.headless,
                      enable_cuda_interop=ViewerGL.CudaInterop.NONE)
    viewer.set_model(model)
    tint, parts = Tint(model), Parts()
    aim(viewer, args.eye, args.lookat)
    est_win = Estimates(not args.no_estimator_plot)
    est_replay = replay_estimates(paths[0].parent, scenes) if frames is not None else {}
    panel = Panel({"clip": "Clip cell", "bnc": "BNC cell"}.get(args.part, "Hook cell") + (" (replay)" if args.replay else " (live)"), est_win)
    viewer.register_ui_callback(panel.draw, position="free")
    viewer.register_ui_callback(est_win.draw, position="free")
    viewer.register_ui_callback(Legend(parts).draw, position="free")
    tracker = Tracker(args.results_root)
    viewer.register_ui_callback(tracker.draw, position="free")
    mode_panels = []
    if args.mode_panel in ("cone", "both"):
        cone = ConeModes(args.mode_bank)
        mode_panels.append(cone)
    else:
        cone = None
    if args.mode_panel in ("route", "both"):
        mode_panels.append(Modes())
    if args.mode_panel == "graph":
        mode_panels.append(ConeGraph(args.mode_labels, args.mode_transitions, args.mode_frame_g, args.mode_radius, args.part))
    for mp in mode_panels:
        viewer.register_ui_callback(mp.draw, position="free")
    q = np.deg2rad(SEED_Q_DEG) if frames is None else frames[0][1]
    text, ep_shown, t_start = "", None, time.monotonic()
    wall0, n_frames, busy = t_start, 0, np.zeros(2)  # busy: s in the frame's own work, in drawing
    while viewer.is_running():
        now = time.monotonic()
        n_frames += 1
        if args.duration_s is not None and now - t_start > args.duration_s:
            break
        if frames is not None:
            t = args.start_s + (now - wall0) * args.speed
            if t > times[-1]:
                t = times[-1] if not args.loop else args.start_s
                if args.loop:
                    wall0 = now
            _, q, text, ep, k = frames[max(int(np.searchsorted(times, t, side="right")) - 1, 0)]
            if ep != ep_shown:
                T_fh, T_true, T_bel0, bel_steps = scenes[ep]
                ep_shown = ep
            T_bel = bel_steps[min(k, len(bel_steps) - 1)] if bel_steps is not None and len(bel_steps) else T_bel0
            rows = est_replay.get(ep)
            if rows is not None:  # the estimates taken by the step shown
                est_win.set(f"episode {ep}", rows[rows[:, 10] <= k, :10])
            mode, status = "replay", f"REPLAY  {t:6.1f} / {times[-1]:.1f} s  (x{args.speed:g})"
        else:
            stream.poll()
            msg = stream.latest
            if msg is not None:
                q = np.array(msg["q"])
                text = msg.get("text") or ""
                T_bel = None if msg.get("bel") is None else np.array(msg["bel"]).reshape(4, 4)
            if stream.est is not None:
                est_win.set(stream.est.get("title", ""), stream.est.get("rows", []))
            tracker.tally = stream.tally
            tracker.trial, tracker.clock_off = stream.trial, stream.clock_off
            age = None if stream.t_rx is None else now - stream.t_rx
            if msg is None:
                mode, status = "waiting", f"waiting for a run on udp://{args.bind}:{args.port}"
            elif age < args.stale_s:
                mode, status = "live", f"LIVE  {stream.rate_hz()} Hz from {stream.sender[0]}  ({msg.get('src')})"
            else:
                mode, status = "stale", f"NO DATA for {age:.0f} s: the last pose"
        q_model[:7] = q
        joint_q.assign(q_model)
        newton.eval_fk(model, joint_q, model.joint_qd, state)
        T_flange = tf_np(state.body_q.numpy()[link7]) @ chain.T7f
        H = D.inv_tf(T_true) @ T_flange @ T_fh
        p, r = H[:3, 3] * 1e3, np.degrees(Rotation.from_matrix(H[:3, :3]).as_rotvec())
        B = D.inv_tf(T_true) if T_bel is None else D.inv_tf(T_bel)  # the hook in the estimated eyelet: the policy's view
        pb, rb = (B @ T_flange @ T_fh)[:3, 3] * 1e3, np.degrees(Rotation.from_matrix((B @ T_flange @ T_fh)[:3, :3]).as_rotvec())
        E = B @ T_true  # the estimate's error: the real eyelet in the estimated one
        for mp in mode_panels:
            mp.set(np.r_[p, r], np.r_[pb, rb])
        if cone is not None and stream is not None:
            cone.decision = stream.modal
        if args.part in ("clip", "bnc"):   # the arm's links (the chain's hook model is not this part) and the part's own mesh
            Ts, _ = chain.links(q)
            lows = [(float((chain.p[k] @ Ts[k][2, :3] + Ts[k][2, 3]).min()) * 1e3 - args.table_mm, f"A{k + 1}") for k in range(7)]
            Tc = T_flange @ T_fh
            lows.append((float((parts.peg_v[::25] @ Tc[2, :3] + Tc[2, 3]).min()) * 1e3 - args.table_mm, args.part))
            low, low_part = min(lows)
        else:
            low, low_part = chain.clearance(q, T_fh, args.table_mm)
        pn, hn = {"clip": ("clip", "rail"), "bnc": ("plug", "socket")}.get(args.part, ("hook", "eyelet"))
        panel.content = (mode, status, text[:150],
                         f"{pn} in real {hn}   {p[0]:+6.1f} {p[1]:+6.1f} {p[2]:+6.1f} mm   {r[0]:+6.1f} {r[1]:+6.1f} {r[2]:+6.1f} deg   (blue)",
                         f"{pn} in estimated     {pb[0]:+6.1f} {pb[1]:+6.1f} {pb[2]:+6.1f} mm   {rb[0]:+6.1f} {rb[1]:+6.1f} {rb[2]:+6.1f} deg   (green: the estimate's view)",
                         f"{hn} estimate off   {np.linalg.norm(E[:3, 3]) * 1e3:5.1f} mm  "
                         f"{np.degrees(Rotation.from_matrix(E[:3, :3]).magnitude()):5.1f} deg",
                         f"lowest point          {low_part} {low:5.0f} mm above the table",
                         "A1..A7 deg            " + " ".join(f"{v:+6.1f}" for v in np.degrees(q)))
        tint.show(mode in ("live", "replay"))
        t_draw = time.monotonic()
        viewer.begin_frame(now - t_start)
        viewer.log_state(state)
        parts.draw(viewer, T_flange, T_fh, T_true, T_bel)
        viewer.end_frame()
        busy += (t_draw - now, time.monotonic() - t_draw)
        dt = now + 1.0 / args.fps - time.monotonic()
        if dt > 0:
            time.sleep(dt)
    elapsed = time.monotonic() - t_start
    print(f"[view] {n_frames} frames in {elapsed:.1f} s: {n_frames / elapsed:.1f} fps (cap {args.fps:g}); per frame "
          f"{busy[0] / n_frames * 1e3:.1f} ms state, {busy[1] / n_frames * 1e3:.1f} ms drawing", flush=True)
    if args.screenshot:
        from PIL import Image

        os.makedirs(os.path.dirname(os.path.abspath(args.screenshot)), exist_ok=True)
        Image.fromarray(viewer.get_frame(render_ui=args.screenshot_ui or not args.headless).numpy()).save(args.screenshot)
        print(f"[view] wrote {args.screenshot}", flush=True)
    viewer.close()


if __name__ == "__main__":
    main()

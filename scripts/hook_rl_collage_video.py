#!/usr/bin/env python3
"""A cinematic video of the hook assembly's two ideas, for people interested in robotics and RL: assembly control
learned with RL, and blind, contact-based estimation of the eyelet.

The sections:
1. one rollout of the trained policy, full screen and in slow motion, pulling back into a collage of 64
   simulations (the same 64 random task starts) beside a dashboard;
2. why the task is hard: a gallery of contact modes, then the contact manifold (the contact set's hook positions,
   coloured by mode with hues by the loop side touched) with the policy's path through it;
3. idea 1: the collage rewinds to the untrained policy and replays the milestones of training, each tile green
   when assembled and red when not, with the success curve and the curriculum;
4. idea 2: a +-30 episode on rlest's protocol, the eyelet's SMC posterior collapsing as contacts come, then the
   same policy from the same start with its original belief and with the estimate;
5. a closing card.

The policies run in hook_rl_env, the training model; their poses are replayed in a restyled copy of it (gradient
sky, reflective floor, glossy parts, a ghost eyelet), so rendering never touches the physics. Poses are recorded
per policy step (20 Hz) and interpolated to the video's frames.

    rollouts RUN_DIR --out DIR     every checkpoint, and the untrained policy, on the 64 starts
    estimation --cases N --out DIR the blind-estimation episode (rlest's protocol; SMC through checkpoints)
    manifold --out DIR             the contact set's points, mode colours and the gallery's poses
    render RUN_DIR --out DIR --estimation NPZ --manifold NPZ [--checkpoints 0,50,...] [--final-eval JSON]
"""

import argparse
import functools
import json
import os
import re
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.spatial.transform import Rotation

import hook_rl_env as E
from assembly_trajectory_visual_verification import fit_camera, geom_world_vertices

BULK = Path("/media/rp/Elements1/abhay_ws/contact-sampling/hook_rl")
N_TILES, COLS, SEED = 64, 8, 2026
DT = E.SUBSTEPS * E.TIMESTEP  # 50 ms per policy step
W, H, FPS = 1920, 1080, 30
TILE_W, TILE_H, GAP = 160, 120, 6
GX, GY = 40, (H - (8 * TILE_H + 7 * GAP)) // 2
PX = GX + COLS * TILE_W + (COLS - 1) * GAP + 44  # the dashboard's left edge
PW = W - PX - 40
HERO_SLOT = 3 * COLS + 3
AZ, EL = 55.0, -28.0  # the tiles' camera angles (deg)
BG = (13, 16, 22)
INK, MUTED, FAINT = (236, 239, 244), (148, 158, 175), (62, 70, 84)
GREEN, RED, AMBER, BLUE = (52, 211, 153), (248, 113, 113), (251, 191, 36), (96, 165, 250)
FONTS = Path("/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF")
GLYPHS = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


@functools.lru_cache(maxsize=None)
def font(weight, size):
    return ImageFont.truetype(str(FONTS / f"Roboto-{weight}.ttf"), size) if weight != "glyph" \
        else ImageFont.truetype(GLYPHS, size)


def wrap(dr, text, fnt, width):
    """text broken into lines no wider than width (px) in fnt."""
    lines, cur = [], ""
    for word in text.split():
        t = f"{cur} {word}".strip()
        if dr.textlength(t, font=fnt) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = word
    return lines + [cur]


def ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- rollouts
def checkpoints(run):
    out = {0: None}
    for p in Path(run).glob("model_*.pt"):
        m = re.fullmatch(r"model_(\d+)\.pt", p.name)
        if m:
            out[int(m.group(1))] = p
    return dict(sorted(out.items()))


def rollout(job):
    """One policy on the 64 starts: poses per step (T + 1, 64, 7: mm, quaternion wxyz), the step each episode ended,
    its success and whether it left the bounds. Iteration 0 is an untrained network acting stochastically."""
    import torch
    from eval_hook_rl import load_policy
    from train_hook_rl import ActorCritic
    it, ckpt, kwargs_from, out = job
    torch.set_num_threads(1)
    _, env_kw = load_policy(kwargs_from)
    if ckpt is None:
        torch.manual_seed(0)
        probe = E.HookAssemblyBatch(1, **env_kw)
        ac = ActorCritic(probe.reset().shape[1], 6)
    else:
        ac, _ = load_policy(ckpt)
    env = E.HookAssemblyBatch(N_TILES, seed=SEED, level=E.n_levels(env_kw.get("task", "wide")) - 1, auto_reset=False,
                              **env_kw)
    obs = env.reset()
    pos, quat, *_ = env.poses()
    traj = [np.concatenate([pos, quat], 1)]
    active = np.ones(N_TILES, bool)
    end, success, out_b = np.full(N_TILES, env.max_steps), np.zeros(N_TILES, bool), np.zeros(N_TILES, bool)
    obs_dim = ac.norm.mean.shape[0]
    for k in range(env.max_steps):
        with torch.no_grad():
            o = ac.norm(torch.as_tensor(obs[:, :obs_dim]))
            a = (ac.dist(o).sample() if ckpt is None else ac.mean(o)).numpy()
        a[~active] = 0.0
        obs, _, _, _, info = env.step(a)
        pos, quat, *_ = env.poses()
        p = np.concatenate([pos, quat], 1)
        p[~active] = traj[-1][~active]
        traj.append(p)
        for j, i in enumerate(info.get("index", [])):
            if active[i]:
                active[i], end[i], success[i], out_b[i] = False, k + 1, info["success"][j], info["out"][j]
        if not active.any():
            break
    traj += [traj[-1]] * (env.max_steps + 1 - len(traj))
    np.savez(out / f"it{it:05d}.npz", it=it, traj=np.array(traj), end=end, success=success, out=out_b)
    return it, float(success.mean())


def cmd_rollouts(a):
    import multiprocessing as mp
    out = a.out / "rollouts"
    out.mkdir(parents=True, exist_ok=True)
    ck = checkpoints(a.run)
    first = next(p for p in ck.values() if p is not None)
    jobs = [(it, p, first, out) for it, p in ck.items() if not (out / f"it{it:05d}.npz").exists()]
    with mp.get_context("fork").Pool(a.workers) as pool:
        for it, s in pool.imap_unordered(rollout, jobs):
            print(f"iteration {it:5d}: {s:.3f}", flush=True)


# ---------------------------------------------------------------- blind estimation: the demo episode
EST_POLICY = BULK / "bench_nominal/train_uncertain_T30z_stop/model_last.pt"  # rlest's: trained at +-30
EST_CASES = BULK / "bench_nominal/eval_set_T30z_500.npz"
EST_CHECKS = (10, 20, 40, 80, 160)  # contact samples at which the SMC's posterior is shown (and all of them)
EXPLORE_STEPS, EXPLORE_NOISE = 80, 0.3  # rlest's protocol (rlest/T30z/arm.sh)
SIGMA, BOUND, N_PARTICLES, MAX_SAMPLES = 0.05, 30.0, 4096, 300  # rlest_estimate's SMC


def touches(env):
    """World points (true eyelet frame, mm) where the hook touches anything now."""
    d, m = env.d[0], env.m
    return [d.contact[k].pos * 1e3 for k in range(d.ncon)
            if env.hook_body in (m.geom_bodyid[d.contact[k].geom1], m.geom_bodyid[d.contact[k].geom2])]


def episode(env, ac, obs, steps, noise=0.0, rng=None, declare=True, retrace=None):
    """Policy (or retrace) steps on a 1-episode env: hook poses (mm, wxyz) per step, touch points with their step,
    contact samples recorded so far per step, and the end info (None if it did not end)."""
    import torch
    from eval_hook_rl import retrace_action
    pos, quat, *_ = env.poses()
    traj, pts, nsamp, end = [np.r_[pos[0], quat[0]]], [], [len(env.rec_pose[0])], None
    for k in range(steps):
        if retrace is not None:
            a = np.r_[retrace_action(env, retrace[k])[0], -1.0]
        else:
            with torch.no_grad():
                a = ac.mean(ac.norm(torch.as_tensor(obs[:, :ac.norm.mean.shape[0]])))[0].numpy().astype(np.float64)
            a[:6] += noise * rng.normal(size=6) if noise else 0.0
            if not declare:
                a[6] = -1.0
        obs, _, done, _, info = env.step(a[None])
        pos, quat, *_ = env.poses()
        traj.append(np.r_[pos[0], quat[0]])
        pts += [(k + 1, *p) for p in touches(env)]
        nsamp.append(len(env.rec_pose[0]))
        if done[0]:
            end = {key: v[0] for key, v in info.items() if key not in ("index", "terminal_obs")}
            break
    return obs, np.array(traj), np.array(pts).reshape(-1, 4), np.array(nsamp), end


def cmd_estimation(a):
    """rlest's protocol on chosen ±30 cases, kept whole for the video: explore with action noise, retrace, then
    assemble with one SMC estimate from the contacts (and, as the control, with the belief left as it was). The
    SMC is run through the posteriors after EST_CHECKS samples too (pose_filters.smc_sequence), to show it narrow."""
    import pose_filters as PF
    import rlest_estimate as RE
    import uq_analysis as UQ
    from eval_hook_rl import load_policy
    ac, env_kw = load_policy(EST_POLICY)
    z = np.load(EST_CASES)
    model = RE.model()
    a.out.mkdir(parents=True, exist_ok=True)
    for case in a.cases:
        pos0, quat0, err = z["pos"][case], z["quat"][case], z["err"][case]
        env = E.HookAssemblyBatch(1, seed=case, auto_reset=False, record_every=1, **env_kw)
        obs = env.reset_to(0, pos0, quat0, err)
        rng = np.random.default_rng(case + 99)
        obs, tr_x, pts, ns_x, _ = episode(env, ac, obs, EXPLORE_STEPS, EXPLORE_NOISE, rng, declare=False)
        path = [(p[None, :3], E.quat_to_mat(p[None, 3:])) for p in tr_x]
        _, tr_r, pts_r, ns_r, _ = episode(env, ac, obs, EXPLORE_STEPS, retrace=path[::-1][1:])
        poses, _ = env.recorded(0)
        k = len(poses)
        checks = [c for c in EST_CHECKS if c < k] + [k]

        def thin(n):
            return poses[np.unique(np.linspace(0, n - 1, min(n, MAX_SAMPLES)).astype(int))]

        probs = [PF.Problem(model, thin(c), SIGMA, BOUND) for c in checks]
        outs = PF.smc_sequence(probs, n=N_PARTICLES, seed=case)
        prng = np.random.default_rng(case)
        parts, ests = [], []
        for o in outs:
            x = o["x"].cpu().numpy().astype(np.float64)
            parts.append(x[prng.choice(len(x), 1500, replace=False)])
            ests.append(UQ.max_mass(x[prng.choice(len(x), 2048, replace=False)], RE.TOL)[0])
        est, mass, _ = RE.smc_estimate(probs[-1], case, N_PARTICLES, RE.TOL)  # rlest's estimate, as used
        ests[-1] = est
        rel = UQ.relative_many(np.asarray(ests), np.asarray(err, np.float64))  # the estimates in the true frame
        errs = np.c_[np.linalg.norm(rel[:, :3], axis=1), np.linalg.norm(rel[:, 3:], axis=1)]
        runs = {}
        for name, belief in (("estimate", est), ("belief", None)):
            env2 = E.HookAssemblyBatch(1, seed=case, auto_reset=False, **env_kw)
            obs2 = env2.reset_to(0, pos0, quat0, err)
            if belief is not None:
                p, q = RE.pose_of(belief)
                env2.update_belief(0, np.asarray(p), np.asarray(q))
                obs2 = env2.observe()[0]
            _, tr, _, _, end = episode(env2, ac, obs2, env_kw.get("max_steps", 300) - 2 * EXPLORE_STEPS)
            runs[name] = (tr, bool(end and end["success"]))
        np.savez(a.out / f"estimation_case{case:03d}.npz", case=case, err=err, base_pos=env.base_pos[0],
                 base_rot=env.base_rot[0], explore=tr_x, retrace=tr_r, touches=pts, nsamp=ns_x,
                 touches_retrace=pts_r, nsamp_retrace=ns_r, checks=np.array(checks),
                 particles=np.array(parts), estimates=np.array(ests), errors=errs, p_correct=mass,
                 assemble=runs["estimate"][0], assembled=runs["estimate"][1],
                 control=runs["belief"][0], control_assembled=runs["belief"][1])
        print(f"case {case:3d}: belief off {np.linalg.norm(err[:3]):5.1f} mm {np.linalg.norm(err[3:]):5.1f} deg; "
              f"{k} contact samples; error after " + ", ".join(f"{c}: {e[0]:.1f} mm {e[1]:.1f} deg"
                                                                 for c, e in zip(checks, errs))
              + f"; P {mass:.2f}; assembled with estimate {runs['estimate'][1]}, without {runs['belief'][1]}",
              flush=True)


# ---------------------------------------------------------------- the contact manifold and its modes
CONTACT_SET = Path("/media/rp/Elements1/abhay_ws/contact-sampling/separation_field/warp_run_20261029")
MODE_LABELS = "labels_contact_sided1_lump_coarse_normal_min100_crisp0.8.npy"  # the 85 modes (hook-chosen-mode-set)
MODE_INFO = "strata/sided1_lump_coarse_normal_min100_crisp0.8.json"
GALLERY = [(51, "tip in front", "left half · unthreaded"), (10, "tip pushed right", "right half · unthreaded"),
           (56, "shaft on top", "left half · unthreaded"), (7, "crook on top", "right half · unthreaded"),
           (9, "crook behind", "right half · unthreaded"), (34, "tip underneath", "centre · tip threaded"),
           (14, "crook pushed left", "right half · crook threaded"),
           (39, "crook underneath: seated", "centre · crook threaded · the goal")]
SIDE_HUES = {1: (165, 215), -1: (12, 52), 0: (275, 330)}  # the loop's left half, right half, centre strip


def cmd_manifold(a):
    """The video's view of the contact set: a subsample of its hook positions with their mode, a colour per mode
    (hue by the side of the loop it touches), and each gallery mode's most central pose."""
    import colorsys
    g = np.load(CONTACT_SET / "contact_graph.npz")
    poses = g["poses"]
    lab = np.load(CONTACT_SET / MODE_LABELS)
    info = {m["mode"]: m for m in json.load(open(CONTACT_SET / MODE_INFO))["modes"]}
    rng = np.random.default_rng(0)
    ok = np.flatnonzero(lab >= 0)
    pick = rng.choice(ok, min(a.points, len(ok)), replace=False)
    colours = np.zeros((max(info) + 1, 3))
    for side, (h0, h1) in SIDE_HUES.items():
        ms = sorted(m for m, v in info.items() if v["side"] == side)
        for j, m in enumerate(ms):
            hue = (h0 + (h1 - h0) * j / max(1, len(ms) - 1)) / 360
            colours[m] = colorsys.hsv_to_rgb(hue, 0.72, 1.0 if j % 2 else 0.82)
    gallery = []
    for m, *_ in GALLERY:
        s = np.flatnonzero(lab == m)
        s = s if len(s) <= 2500 else rng.choice(s, 2500, replace=False)
        x = poses[s] * np.r_[1, 1, 1, 0.3, 0.3, 0.3]  # mm, and 0.3 mm per degree
        d = np.linalg.norm(x[:, None] - x[None], axis=2).sum(1)
        gallery.append(poses[s[np.argmin(d)]])
    sides = np.array([info[m]["side"] for m in range(max(info) + 1)])
    np.savez(a.out / "manifold.npz", pts=poses[pick, :3], mode=lab[pick], colours=colours, sides=sides,
             gallery=np.array(gallery), n_total=len(poses), n_modes=len(info))
    print(f"{len(pick):,} of {len(poses):,} contact poses; {len(info)} modes; gallery poses "
          + ", ".join(f"{m}: {np.round(p[:3], 1)}" for (m, *_), p in zip(GALLERY, gallery)))


# ---------------------------------------------------------------- scene
def styled_model(theme="default"):
    """The training model, restyled for the camera (and its offscreen buffer enlarged). theme "3b1b": the
    explainer's (hook_explainer_clips.py): a near-black void with a faint grid floor, Manim's gold, blue and green."""
    m = E.build_rl_model()
    path = "/tmp/hook_rl_collage_model.xml"
    mujoco.mj_saveLastXML(path, m)
    x = open(path).read()
    os.remove(path)
    x = re.sub(r"<visual>.*?</visual>", """<visual>
    <global offwidth="1920" offheight="1440" fovy="40"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.18 0.19 0.22" diffuse="0.32 0.32 0.34" specular="0.08 0.08 0.08"/>
    <map znear="0.002" haze="0.25"/>
    <rgba haze="0.06 0.07 0.10 1"/>
  </visual>""", x, flags=re.S)
    x = x.replace("<asset>", """<asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.11 0.13 0.18" rgb2="0.02 0.025 0.035" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.14 0.155 0.185" rgb2="0.115 0.13 0.155" width="512" height="512" mark="edge" markrgb="0.22 0.25 0.3"/>
    <material name="floor" texture="grid" texrepeat="24 24" reflectance="0.18"/>
    <material name="hookmat" specular="0.8" shininess="0.85" reflectance="0.05"/>
    <material name="eyeletmat" specular="0.6" shininess="0.7"/>""", 1)
    x = re.sub(r'<geom name="floor" size="[^"]*"', '<geom name="floor" material="floor" size="1.2 1.2 0.01"', x)
    x = re.sub(r'<geom name="floor"([^>]*) rgba="[^"]*"', r'<geom name="floor"\1', x)
    x = re.sub(r"<light [^>]*/>", """<light name="key" pos="0.25 -0.35 0.6" dir="-0.38 0.5 -0.78" directional="true" castshadow="true" diffuse="0.75 0.73 0.7" specular="0.3 0.3 0.3"/>
    <light name="fill" pos="-0.4 0.3 0.3" dir="0.6 -0.4 -0.5" directional="true" castshadow="false" diffuse="0.22 0.25 0.32"/>""", x)
    x = x.replace('<geom name="hook" class="visual"', '<geom name="hook" class="visual" material="hookmat"')
    x = x.replace('<geom name="eyelet" class="visual"', '<geom name="eyelet" class="visual" material="eyeletmat"')
    x = x.replace("</worldbody>", """  <body name="ghost" mocap="true" pos="0 0 -5">
      <geom name="ghost" type="mesh" mesh="eyelet" quat="0.707107 0 0 0.707107" contype="0" conaffinity="0" group="0"
            density="0" rgba="0.32 0.88 0.52 0.42"/>
    </body>
  </worldbody>""")
    if theme == "3b1b":
        x = re.sub(r'<texture name="sky"[^>]*/>', '<texture name="sky" type="skybox" builtin="flat" rgb1="0.047 0.051 '
                   '0.063" rgb2="0.047 0.051 0.063" width="64" height="64"/>', x)
        x = re.sub(r'<texture name="grid"[^>]*/>', '<texture name="grid" type="2d" builtin="checker" rgb1="0.047 0.051 '
                   '0.063" rgb2="0.047 0.051 0.063" width="512" height="512" mark="edge" markrgb="0.15 0.16 0.19"/>', x)
        x = x.replace('<material name="floor" texture="grid" texrepeat="24 24" reflectance="0.18"/>',
                      '<material name="floor" texture="grid" texrepeat="30 30" reflectance="0.0"/>')
        x = x.replace('<rgba haze="0.06 0.07 0.10 1"/>', '<rgba haze="0.047 0.051 0.063 1"/>')
        x = x.replace('rgba="0.95 0.55 0.15 1"', 'rgba="0.941 0.675 0.373 1"')  # the hook: Manim's GOLD
        x = x.replace('rgba="0.25 0.45 0.85 1"', 'rgba="0.345 0.769 0.867 1"')  # the eyelet: BLUE
        x = x.replace('rgba="0.32 0.88 0.52 0.42"', 'rgba="0.514 0.757 0.404 0.45"')  # the ghost: GREEN
    return mujoco.MjModel.from_xml_string(x)


class Scene:
    def __init__(self, theme="default"):
        self.m = styled_model(theme)
        self.shadows = theme != "3b1b"  # the explainer's look has none (one map spans the floor: blocky up close)
        self.d = mujoco.MjData(self.m)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[0] = 1  # the visual meshes and the floor; not the collision hulls
        self.renderers = {}
        self.ghost = int(self.m.body("ghost").mocapid[0])
        self.eyelet_geom = self.m.geom("eyelet").id
        self.eyelet_rgba = self.m.geom_rgba[self.eyelet_geom].copy()
        self.hook_geom = self.m.geom("hook").id
        self.hook_rgba = self.m.geom_rgba[self.hook_geom].copy()

    def pose(self, p, ghost=None):
        self.d.qpos[:3], self.d.qpos[3:7] = p[:3] * 1e-3, p[3:] / np.linalg.norm(p[3:])
        if ghost is None:
            self.d.mocap_pos[self.ghost] = (0.0, 0.0, -5.0)  # out of sight
        else:
            self.d.mocap_pos[self.ghost] = ghost[:3] * 1e-3
            self.d.mocap_quat[self.ghost] = ghost[3:] / np.linalg.norm(ghost[3:])
        mujoco.mj_forward(self.m, self.d)

    def render(self, p, cam, w, h, ghost=None, eyelet_alpha=1.0, dots=(), shadows=None, hook_alpha=1.0):
        """The hook at p (mm, wxyz), a translucent ghost eyelet at ghost (mm, wxyz), the eyelet's and the hook's
        opacity, and dots [(points (n, 3) mm, radius mm, rgba, emission)] drawn as spheres."""
        if (w, h) not in self.renderers:
            self.renderers[(w, h)] = mujoco.Renderer(self.m, h, w, max_geom=8000)
        r = self.renderers[(w, h)]
        self.pose(p, ghost)
        self.m.geom_rgba[self.eyelet_geom, 3] = eyelet_alpha
        self.m.geom_rgba[self.hook_geom, 3] = hook_alpha
        r.update_scene(self.d, camera=cam, scene_option=self.opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = self.shadows if shadows is None else shadows  # blocky up close
        scn, eye = r.scene, np.eye(3).ravel()
        for pts, radius, rgba, emission in dots:
            size, col = np.array([radius * 1e-3, 0.0, 0.0]), np.asarray(rgba, np.float32)
            for q in np.asarray(pts, np.float64).reshape(-1, 3):
                if scn.ngeom >= scn.maxgeom:
                    break
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, size, q * 1e-3, eye, col)
                g.emission = emission
                scn.ngeom += 1
        img = r.render()
        self.m.geom_rgba[self.eyelet_geom] = self.eyelet_rgba
        self.m.geom_rgba[self.hook_geom] = self.hook_rgba
        return img

    def contact_camera(self, p, aspect, az=55.0, el=-16.0, reach=0.03):
        """Framed on the loop and the part of the hook within reach (m) of it."""
        self.pose(p)
        hook, eye = geom_world_vertices(self.m, self.d, "hook"), geom_world_vertices(self.m, self.d, "eyelet")
        loop = eye[eye[:, 2] > -0.02]
        near = hook[np.linalg.norm(hook - loop.mean(0), axis=1) < reach]
        return fit_camera(np.vstack([loop, near]), az, el, self.m.vis.global_.fovy, aspect, margin=1.12)

    def tile_camera(self, start):
        """Every tile looks from the same angles, framed on its start, the seated hook and the loop."""
        self.pose(start)
        s = geom_world_vertices(self.m, self.d, "hook")
        self.pose(np.r_[0, 0, 0, 1.0, 0, 0, 0])
        goal, eye = geom_world_vertices(self.m, self.d, "hook"), geom_world_vertices(self.m, self.d, "eyelet")
        loop = eye[eye[:, 2] > -0.04]
        return fit_camera(np.vstack([s, goal, loop]), AZ, EL, self.m.vis.global_.fovy, TILE_W / TILE_H, margin=1.15)


def cam_like(c, **kw):
    out = mujoco.MjvCamera()
    out.type = mujoco.mjtCamera.mjCAMERA_FREE
    out.lookat[:] = kw.get("lookat", c.lookat)
    out.azimuth, out.elevation = kw.get("azimuth", c.azimuth), kw.get("elevation", c.elevation)
    out.distance = kw.get("distance", c.distance)
    return out


def interp(traj, t):
    """The pose (mm, quaternion) at time t (s) along per-step poses (T + 1, 7), normalised lerp between steps."""
    x = np.clip(t / DT, 0, len(traj) - 1)
    k = min(int(x), len(traj) - 2)
    f = x - k
    p0, p1 = traj[k], traj[k + 1]
    q1 = p1[3:] if np.dot(p0[3:], p1[3:]) >= 0 else -p1[3:]
    return np.r_[(1 - f) * p0[:3] + f * p1[:3], (1 - f) * p0[3:] + f * q1]


class Cloud:
    """The contact set as a point cloud through an orbiting pinhole camera, splatted with numpy at twice the size:
    depth-sorted opaque points (the nearest wins), shaded by depth, with a soft glow, then reduced."""

    def __init__(self, md, eyelet_pts):
        self.X = np.vstack([md["pts"], eyelet_pts]).astype(np.float32)
        self.C = np.vstack([md["colours"][md["mode"]],
                            np.tile([0.80, 0.84, 0.92], (len(eyelet_pts), 1))]).astype(np.float32)

    def render(self, az, el, dist, centre, w, h, fovy=30.0, path=None):
        a, e = np.deg2rad(az), np.deg2rad(el)
        fwd = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        eye = np.asarray(centre, np.float64) - fwd * dist

        def proj(X, w, h):
            f = (h / 2) / np.tan(np.deg2rad(fovy) / 2)
            rel = X - eye
            z = rel @ fwd
            zz = np.where(z > 1, z, 1)
            return w / 2 + f * (rel @ right) / zz, h / 2 - f * (rel @ up) / zz, z

        W2, H2 = 2 * w, 2 * h
        u, v, z = proj(self.X, W2, H2)
        ui, vi = u.astype(np.int64), v.astype(np.int64)
        ok = (z > 1) & (ui >= 0) & (ui < W2) & (vi >= 0) & (vi < H2)
        z, idx, col = z[ok], (vi * W2 + ui)[ok], self.C[ok]
        near, far = np.percentile(z, 2), np.percentile(z, 98)
        col = col * (0.5 + 0.5 * np.clip((far - z) / (far - near), 0, 1))[:, None]
        order = np.argsort(-z)  # far first: the nearest point is written last
        bg = np.array(BG, np.float32) / 255
        img = np.tile(bg, (H2 * W2, 1))
        img[idx[order]] = col[order]
        img = img.reshape(H2, W2, 3)
        img += 0.45 * cv2.GaussianBlur(img - bg, (0, 0), 7)
        img = cv2.resize(np.clip(img, 0, 1), (w, h), interpolation=cv2.INTER_AREA)
        img = (255 * img).astype(np.uint8)
        if path is not None and len(path) > 1:
            u, v, _ = proj(path, w, h)
            pts = np.c_[u, v].round().astype(np.int32)
            cv2.polylines(img, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)
            glow = np.zeros_like(img)
            cv2.circle(glow, tuple(int(c) for c in pts[-1]), 10, (255, 255, 255), -1, cv2.LINE_AA)
            img = np.maximum(img, cv2.GaussianBlur(glow, (0, 0), 4))
            cv2.circle(img, tuple(int(c) for c in pts[-1]), 4, (255, 255, 255), -1, cv2.LINE_AA)
        return img


def surface_points(m, d, geom, n, seed=0):
    """n points spread by area over a mesh geom's surface, in the world (mm)."""
    k = m.geom_dataid[geom]
    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(np.float64)
    f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    t = rng.choice(len(f), n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    p = (1 - r1)[:, None] * a[t] + (r1 * (1 - r2))[:, None] * b[t] + (r1 * r2)[:, None] * c[t]
    return (p @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]) * 1e3


# ---------------------------------------------------------------- the video
RLEST_NO_UPDATE, RLEST_SMC = 64.0, 87.8  # closed-loop success at +-30, 500 cases (rlest/T30z/REPORT_TABLES.md)


class Video:
    def __init__(self, run, out_dir, chosen, final_eval=None):
        self.out_dir, self.final_eval = out_dir, final_eval
        rd = out_dir / "rollouts"
        self.roll = {int(p.stem[2:]): dict(np.load(p)) for p in sorted(rd.glob("it*.npz"))}
        self.curve = np.array([(it, r["success"].mean()) for it, r in sorted(self.roll.items())])
        log = [json.loads(l) for l in open(Path(run) / "log.jsonl")]
        self.log = {r["iteration"] + 1: r for r in log}  # the checkpoint after iteration i is model_{i + 1}
        self.log[0] = {"steps": 0, "hours": 0.0, "level": 0}
        self.levels = np.array([(i, r["level"]) for i, r in sorted(self.log.items())])
        self.n_levels = E.n_levels("wide")
        self.last = max(self.roll)
        self.chosen = [c for c in chosen if c in self.roll] or self._choose()
        fin = self.roll[self.last]
        start_d = np.linalg.norm(fin["traj"][0, :, :3], axis=1)
        ok = fin["success"] & (fin["end"] >= 28) & (fin["end"] <= 60)
        hero = int(np.argmax(np.where(ok, start_d, -1)))
        order = [i for i in range(N_TILES) if i != hero]
        order.insert(HERO_SLOT, hero)
        self.order = np.array(order)  # slot -> start index
        self.scene = Scene()
        self.cams = [self.scene.tile_camera(fin["traj"][0, i]) for i in self.order]
        self.cache = {}
        self.hero_done = False
        self.fonts = {k: font(*k) for k in [("Bold", 30), ("Light", 19), ("Medium", 14), ("Bold", 64), ("Regular", 19),
                                             ("Bold", 46), ("Regular", 15), ("Medium", 17), ("Light", 15),
                                             ("Bold", 58), ("Light", 26), ("Bold", 36), ("Light", 22),
                                             ("Regular", 22), ("Medium", 22), ("glyph", 22), ("Regular", 18),
                                             ("Medium", 28), ("Light", 20), ("Medium", 30), ("Bold", 30),
                                             ("Bold", 40)]}
        self.ff, self.prev, self.fade = None, None, None

    def _choose(self):
        """The untrained policy, two early checkpoints, then one at each step up the success curve, then the last."""
        its, s = self.curve[:, 0].astype(int), self.curve[:, 1]
        pick = {0, self.last}
        first = its[np.argmax(s > 0)] if (s > 0).any() else self.last
        pick |= {int(its[np.argmin(np.abs(its - first * f))]) for f in (0.35, 0.7)}
        for thr in (0.02, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95, 1.0):
            hit = np.flatnonzero(s >= thr)
            if len(hit):
                pick.add(int(its[hit[0]]))
        full = its[np.flatnonzero(s >= 1.0)]
        if len(full):
            pick.add(int(its[np.argmin(np.abs(its - (full[0] + self.last) / 2))]))
        return sorted(pick)

    # ---- frames
    def open(self, path):
        self.ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                    "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow",
                                    "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                                   stdin=subprocess.PIPE)
        self.n_frames = 0

    def dissolve(self, n):
        """The next n frames fade in from the last one emitted."""
        if self.prev is not None:
            self.fade = (self.prev.astype(np.float32), n, 0)

    def emit(self, img):
        img = np.ascontiguousarray(np.asarray(img), np.uint8)
        if self.fade is not None:
            src, n, i = self.fade
            a = (i + 1) / (n + 1)
            img = ((1 - a) * src + a * img).astype(np.uint8)
            self.fade = (src, n, i + 1) if i + 1 < n else None
        self.prev = img
        self.ff.stdin.write(img.tobytes())
        self.n_frames += 1
        if self.n_frames % 150 == 0:
            print(f"  {self.n_frames / FPS:5.1f} s of video", flush=True)

    def tile(self, it, slot, t, w=TILE_W, h=TILE_H, back=False):
        """Slot's tile at sim time t of checkpoint it's rollout (rendered at 2x and reduced, cached once frozen)."""
        r = self.roll[it]
        i = self.order[slot]
        t_end = r["end"][i] * DT
        key = (it, slot) if t >= t_end and not back and (w, h) == (TILE_W, TILE_H) else None
        if key is not None and key in self.cache:
            return self.cache[key]
        rw, rh = min(2 * w, 1440), min(2 * h, 1080)
        img = self.scene.render(interp(r["traj"][:, i], min(t, t_end)), self.cams[slot], rw, rh)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        if key is not None:
            self.cache[key] = img
        return img

    def outcome(self, it, slot, t):
        """(colour, strength 0..1) of the slot's outcome mark at time t."""
        r = self.roll[it]
        i = self.order[slot]
        t_end = r["end"][i] * DT
        if slot == HERO_SLOT and self.hero_done:
            return GREEN, 1.0
        if t < t_end:
            return None, 0.0
        return (GREEN if r["success"][i] else RED), float(ease((t - t_end) / 0.25))

    def slot_rect(self, slot):
        row, col = divmod(slot, COLS)
        return GX + col * (TILE_W + GAP), GY + row * (TILE_H + GAP), TILE_W, TILE_H

    def grid(self, it, t, view=None, hero_img=None, back=False, desat=0.0, panel=None):
        """The canvas (tiles + dashboard) seen through view = (x, y, w, h) in canvas pixels (default: all of it)."""
        x0, y0, vw, vh = view or (0, 0, W, H)
        s = W / vw
        img = np.empty((H, W, 3), np.uint8)
        img[:] = BG
        for slot in range(N_TILES):
            cx, cy, tw, th = self.slot_rect(slot)
            sx, sy, sw, sh = (cx - x0) * s, (cy - y0) * s, tw * s, th * s
            if sx >= W or sy >= H or sx + sw <= 0 or sy + sh <= 0:
                continue
            ow, oh = max(2, int(round(sw))), max(2, int(round(sh)))
            if slot == HERO_SLOT and hero_img is not None:
                t_img = cv2.resize(hero_img, (ow, oh), interpolation=cv2.INTER_AREA)
            else:
                t_img = self.tile(it, slot, t, ow, oh, back)
            col, k = self.outcome(it, slot, t) if not back else (None, 0.0)
            t_img = t_img.astype(np.float32)
            if desat:
                g = t_img.mean(2, keepdims=True)
                t_img = (1 - desat) * t_img + desat * (0.55 * g + 0.45 * np.array([60, 80, 120]) * g / 128)
            if col is RED:
                t_img *= 1.0 - 0.45 * k
            if col is not None:
                bw = max(2, int(round(3 * s)))
                c = np.array(col, np.float32)
                t_img[:bw], t_img[-bw:], t_img[:, :bw], t_img[:, -bw:] = (
                    (1 - k) * t_img[:bw] + k * c, (1 - k) * t_img[-bw:] + k * c,
                    (1 - k) * t_img[:, :bw] + k * c, (1 - k) * t_img[:, -bw:] + k * c)
            ix, iy = int(round(sx)), int(round(sy))
            a0, b0 = max(0, -iy), max(0, -ix)
            a1, b1 = min(oh, H - iy), min(ow, W - ix)
            img[iy + a0:iy + a1, ix + b0:ix + b1] = np.clip(t_img[a0:a1, b0:b1], 0, 255).astype(np.uint8)
        frame = Image.fromarray(img)
        if panel is not None:
            ps = panel.resize((max(1, int(PW * s)), max(1, int((H - 2 * GY) * s))), Image.LANCZOS) if s != 1 else panel
            frame.paste(ps, (int(round((PX - x0) * s)), int(round((GY - y0) * s))))
        if view is None or s < 1.5:
            self.marks(frame, it, t, s, x0, y0, back)
        return frame

    def marks(self, frame, it, t, s, x0, y0, back):
        """The tiles' outcome glyphs (a check or a cross in the corner)."""
        if back:
            return
        dr = ImageDraw.Draw(frame)
        for slot in range(N_TILES):
            col, k = self.outcome(it, slot, t)
            if col is None or k < 0.5:
                continue
            cx, cy, tw, th = self.slot_rect(slot)
            x, y = (cx + tw - 22 - x0) * s, (cy + 4 - y0) * s
            dr.ellipse([x, y, x + 18 * s, y + 18 * s], fill=col)
            dr.text((x + 9 * s, y + 9.5 * s), "✓" if col is GREEN else "✕", fill=BG, anchor="mm",
                    font=font("glyph", max(8, int(13 * s))))

    def panel(self, it_shown, it_curve, n_ok, n_done, caption="", sub=""):
        """The dashboard: iteration, experience, live success, the curve with the curriculum, a caption."""
        ph = H - 2 * GY
        p = Image.new("RGB", (PW, ph), BG)
        dr = ImageDraw.Draw(p)
        F = self.fonts
        dr.text((0, 0), "1 · Learning the assembly with RL", fill=INK, font=F[("Bold", 30)])
        dr.text((0, 40), "PPO · trained from scratch in simulation", fill=MUTED, font=F[("Light", 19)])
        y = 96
        it_i = int(round(it_shown))
        rec = self.log.get(it_i) or self.log[min(self.log, key=lambda k: abs(k - it_i))]
        dr.text((0, y), "TRAINING ITERATION", fill=MUTED, font=F[("Medium", 14)])
        dr.text((0, y + 18), f"{it_i:,}", fill=INK, font=F[("Bold", 64)])
        if sub:
            dr.text((0, y + 92), sub, fill=AMBER, font=F[("Regular", 19)])
        y += 132
        steps, hours = rec["steps"], rec["hours"]
        for k, (label, value) in enumerate([("SIMULATED EXPERIENCE", f"{steps / 1e6:.1f} M steps"),
                                            ("ROBOT-TIME EQUIVALENT", f"{steps * DT / 3600:.0f} h"),
                                            ("TRAINING WALL-CLOCK", f"{hours * 60:.1f} min")]):
            yy = y + k * 56
            dr.text((0, yy), label, fill=MUTED, font=F[("Medium", 14)])
            dr.text((0, yy + 18), value, fill=INK, font=F[("Medium", 22)])
        y += 180
        dr.text((0, y), "SUCCESS ON 64 RANDOM STARTS", fill=MUTED, font=F[("Medium", 14)])
        dr.text((0, y + 18), f"{n_ok}", fill=GREEN if n_ok else INK, font=F[("Bold", 46)])
        nw = dr.textlength(f"{n_ok}", font=F[("Bold", 46)])
        dr.text((nw + 8, y + 40), f"/ 64   ({n_done - n_ok} failed)", fill=MUTED, font=F[("Regular", 19)])
        bx, by, bw = 0, y + 80, PW - 10
        dr.rounded_rectangle([bx, by, bx + bw, by + 10], 5, fill=FAINT)
        if n_ok:
            dr.rounded_rectangle([bx, by, bx + max(10, bw * n_ok / 64), by + 10], 5, fill=GREEN)
        if n_done > n_ok:
            x1 = bx + bw * n_ok / 64
            dr.rectangle([x1, by, x1 + bw * (n_done - n_ok) / 64, by + 10], fill=RED)
        y += 112
        self.chart(dr, y, it_curve)
        self.curriculum(dr, y + 320, it_curve)
        if caption:
            dr.text((0, ph - 70), caption, fill=INK, font=F[("Regular", 22)])
        dr.text((0, ph - 26), "PPO · 336 parallel simulations · MuJoCo", fill=MUTED, font=F[("Light", 15)])
        return p

    def chart(self, dr, y, it_curve):
        F = self.fonts
        cx0, cw, ch = 48, PW - 64, 200
        cy0 = y + 26
        dr.text((0, y), "SUCCESS OVER TRAINING · 64 RANDOM STARTS", fill=MUTED, font=F[("Medium", 14)])
        for frac in (0.0, 0.5, 1.0):
            yy = cy0 + ch * (1 - frac)
            dr.line([cx0, yy, cx0 + cw, yy], fill=FAINT, width=1)
            dr.text((cx0 - 6, yy), f"{int(frac * 100)}%", fill=MUTED, font=F[("Light", 15)], anchor="rm")
        last = self.last

        def xm(i):  # a square-root axis: the early iterations, where learning happens, get the room
            return cx0 + cw * np.sqrt(max(0.0, i) / last)

        for xt in (0, 50, 100, 250, 500, 1000):
            if xt <= last:
                dr.text((xm(xt), cy0 + ch + 6), f"{xt}", fill=MUTED, font=F[("Light", 15)], anchor="ma")
        dr.text((cx0 + cw / 2, cy0 + ch + 26), "iteration (square-root scale)", fill=MUTED, font=F[("Light", 15)],
                anchor="ma")
        cv = self.curve[self.curve[:, 0] <= it_curve]
        if len(cv):
            pts = [(xm(i), cy0 + ch * (1 - s)) for i, s in cv]
            if len(pts) > 1:
                dr.line(pts, fill=GREEN, width=3, joint="curve")
            x, yv = pts[-1]
            dr.ellipse([x - 5, yv - 5, x + 5, yv + 5], fill=GREEN)
        xc = xm(min(it_curve, last))
        dr.line([xc, cy0, xc, cy0 + ch], fill=(120, 130, 150), width=1)

    def curriculum(self, dr, y, it_curve):
        """The curriculum: a block per level, filled up to the one training was at; what its starts are."""
        F = self.fonts
        it_i = int(round(it_curve))
        lvl = int((self.log.get(it_i) or self.log[min(self.log, key=lambda k: abs(k - it_i))])["level"])
        top = self.n_levels - 1
        dr.text((0, y), "CURRICULUM · WHERE TRAINING EPISODES START", fill=MUTED, font=F[("Medium", 14)])
        what = ("the full task: any start pose, any orientation" if lvl >= top
                else f"level {lvl}: within {E.LEVEL_D_MM[lvl + 1]:.0f} mm of assembled (distance to go)")
        dr.text((0, y + 20), what, fill=INK, font=F[("Regular", 19)])
        bw, gap = (PW - 10 - (top) * 4) / (top + 1), 4
        for k in range(top + 1):
            x = k * (bw + gap)
            dr.rounded_rectangle([x, y + 52, x + bw, y + 62], 3, fill=AMBER if k <= lvl else FAINT)

    def overlay_text(self, frame, lines, alpha, box=True, center=None, align="center"):
        """Lines [(text, font key, colour)] over the grid (centred, or left-aligned at center's x), with a dark
        backing."""
        if alpha <= 0:
            return frame
        cx, cy = center or (GX + (COLS * TILE_W + (COLS - 1) * GAP) / 2, H / 2)
        layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(layer)
        heights = [self.fonts[f].size * 1.35 for _, f, _ in lines]
        width = max(dr.textlength(t, font=self.fonts[f]) for t, f, _ in lines)
        top = cy - sum(heights) / 2
        if box:
            dr.rounded_rectangle([cx - width / 2 - 36, top - 26, cx + width / 2 + 36, top + sum(heights) + 22], 18,
                                 fill=(8, 10, 14, int(215 * alpha)))
        yy = top
        for (t, f, col), hh in zip(lines, heights):
            dr.text((cx, yy), t, fill=(*col, int(255 * alpha)), font=self.fonts[f],
                    anchor="ma" if align == "center" else "la")
            yy += hh
        return Image.alpha_composite(frame.convert("RGBA"), layer).convert("RGB")

    # ---- sequences
    def run(self, path, est, md):
        self.open(path)
        fin = self.roll[self.last]
        hero_i = self.order[HERO_SLOT]
        t_hero = fin["end"][hero_i] * DT
        tile_cam = self.cams[HERO_SLOT]
        n_ok_fin = int(fin["success"].sum())
        panel_fin = self.panel(self.last, self.last, n_ok_fin, N_TILES, "The trained policy", "")
        self.seq_hero(fin, hero_i, t_hero, tile_cam)
        self.seq_pullback(fin, hero_i, t_hero, tile_cam, panel_fin)
        self.dissolve(14)
        self.seq_gallery(md)
        self.dissolve(14)
        self.seq_manifold(md, fin["traj"][:, hero_i], t_hero)
        self.dissolve(14)
        self.seq_training(fin, panel_fin, n_ok_fin)
        self.dissolve(14)
        self.seq_estimation(est)
        self.dissolve(12)
        self.seq_compare(est)
        self.dissolve(14)
        self.seq_closing()
        self.ff.stdin.close()
        self.ff.wait()
        print(f"wrote {path}: {self.n_frames / FPS:.1f} s, {len(self.chosen)} checkpoints {self.chosen}")

    def seq_hero(self, fin, hero_i, t_hero, tile_cam):
        """Slow motion, the camera settling from a low orbit onto the tile's view; the title."""
        slow, hold = 0.4, 1.2
        n = int(((t_hero + 0.3) / slow + hold) * FPS)
        yy, xx = np.mgrid[0:H, 0:W]
        shade = np.clip((yy - 0.55 * H) / (0.45 * H), 0, 1) * np.clip(1.25 - xx / (0.8 * W), 0, 1)
        for f in range(n):
            tv = f / FPS
            ts = min(tv * slow, t_hero + 0.3)
            u = ease(tv / ((t_hero + 0.3) / slow))
            cam = cam_like(tile_cam, azimuth=tile_cam.azimuth - 55 * (1 - u), elevation=tile_cam.elevation + 12 * (1 - u),
                           distance=tile_cam.distance * (0.55 + 0.45 * u),
                           lookat=(1 - u) * np.array([0.0, 0.0, -0.004]) + u * np.asarray(tile_cam.lookat))
            img = self.scene.render(interp(fin["traj"][:, hero_i], ts), cam, W, H)
            if f < FPS:
                img = (img * ease(f / FPS)).astype(np.uint8)
            a = ease((tv - 0.6) / 0.8) * (1 - ease((tv - 4.6) / 0.8))
            if a > 0:  # a soft shade under the title, lower left, clear of the parts
                img = (img * (1 - 0.55 * a * shade[:, :, None])).astype(np.uint8)
            frame = self.overlay_text(Image.fromarray(img), [
                ("Learning to hook an eyelet", ("Bold", 58), INK),
                ("assembly control learned with RL · the eyelet found by touch", ("Light", 26), MUTED)],
                a, box=False, center=(110, H - 190), align="left")
            if tv > (t_hero + 0.3) / slow - 0.2:
                frame = self.overlay_text(frame, [("Assembled", ("Bold", 36), GREEN)],
                                          ease((tv - (t_hero + 0.3) / slow) / 0.3), center=(W / 2, H - 120))
            self.emit(frame)

    def seq_pullback(self, fin, hero_i, t_hero, tile_cam, panel_fin):
        """Pull back into the collage; the other 63 attempts play as it opens."""
        last_hero = self.scene.render(interp(fin["traj"][:, hero_i], t_hero), tile_cam, 1440, 1080)
        hx, hy, hw, hh = self.slot_rect(HERO_SLOT)
        v0 = (hx + hw / 2 - hh * W / H / 2, hy, hh * W / H, hh)
        dur, after = 3.6, 1.6
        full = Image.fromarray(self.scene.render(interp(fin["traj"][:, hero_i], t_hero), tile_cam, W, H))
        self.hero_done = True
        for f in range(int((dur + after) * FPS)):
            tv = f / FPS
            u = ease(tv / dur) ** 1.6
            z = np.exp((1 - u) * np.log(v0[2] / W))  # zoom on a log scale: steady to the eye
            cx, cy = (1 - u) * (v0[0] + v0[2] / 2) + u * W / 2, (1 - u) * (v0[1] + v0[3] / 2) + u * H / 2
            view = (cx - W * z / 2, cy - H * z / 2, W * z, H * z)
            frame = self.grid(self.last, tv, view, hero_img=last_hero, panel=panel_fin if u > 0.02 else None)
            if tv < 0.4:  # the full-width hero frame dissolves into the tiled one
                frame = Image.blend(full, frame, ease(tv / 0.4))
            self.emit(frame)
        self.hero_done = False

    def seq_gallery(self, md):
        """Eight of the contact modes, each at its most central pose."""
        cols, tw, th, gap = 4, 404, 303, 26
        x0, y0 = (W - (cols * tw + (cols - 1) * gap)) // 2, 214
        tiles = []
        for (m, *_), g in zip(GALLERY, md["gallery"]):
            p = np.r_[g[:3], Rotation.from_rotvec(g[3:], degrees=True).as_quat(scalar_first=True)]
            img = self.scene.render(p, self.scene.contact_camera(p, tw / th), 2 * tw, 2 * th, shadows=False)
            tiles.append(cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32))
        F = self.fonts
        base = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(base)
        dr.text((x0, 58), "Contact-rich and multi-modal", fill=INK, font=F[("Bold", 46)])
        intro = (f"The hook can touch the eyelet in {int(md['n_modes'])} distinct ways: which part touches (tip, crook "
                 "or shaft), against which side of the loop, and whether it is threaded through it. Each is a contact "
                 "mode, with its own constraints on how the hook can move.")
        for k, line in enumerate(wrap(dr, intro, F[("Light", 22)], W - 2 * x0)):
            dr.text((x0, 124 + 31 * k), line, fill=MUTED, font=F[("Light", 22)])
        base = np.asarray(base).astype(np.float32)
        for f in range(int(7.8 * FPS)):
            tv = f / FPS
            img = base.copy()
            shown = []
            for k, t_img in enumerate(tiles):
                a = float(ease((tv - 0.3 - 0.16 * k) / 0.5))
                if a <= 0:
                    continue
                r, c = divmod(k, cols)
                x, y = x0 + c * (tw + gap), y0 + r * (th + 92)
                img[y:y + th, x:x + tw] = a * t_img + (1 - a) * img[y:y + th, x:x + tw]
                shown.append((k, a, x, y))
            frame = Image.fromarray(img.astype(np.uint8))
            dr = ImageDraw.Draw(frame)
            for k, a, x, y in shown:
                m, l1, l2 = GALLERY[k]
                if a < 0.35:
                    continue
                if m == 39:
                    dr.rectangle([x - 3, y - 3, x + tw + 2, y + th + 2], outline=GREEN, width=3)
                dr.text((x, y + th + 10), l1, fill=GREEN if m == 39 else INK, font=F[("Medium", 22)])
                dr.text((x, y + th + 40), l2, fill=MUTED, font=F[("Light", 19)])
            if tv > 3.4:
                af = ease((tv - 3.4) / 0.6)
                dr.text((x0, H - 52), "To assemble, the hook has to pass through a sequence of these modes, ending in "
                                      "the seated one.", fill=tuple(int(af * c + (1 - af) * b) for c, b in zip(INK, BG)),
                        font=F[("Regular", 22)])
            self.emit(frame)

    def seq_manifold(self, md, traj, t_hero):
        """The contact manifold: the contact set's hook positions by mode, orbiting, with the policy's path."""
        self.scene.pose(np.r_[0, 0, 0, 1.0, 0, 0, 0])
        ey = surface_points(self.scene.m, self.scene.d, self.scene.eyelet_geom, 60000)
        cloud = Cloud(md, ey[ey[:, 2] > -32])
        cw = PX - 24
        path = np.array([interp(traj, t)[:3] for t in np.linspace(0, t_hero, 240)])
        panel = self.manifold_panel(md)
        dur = 10.0
        for f in range(int(dur * FPS)):
            tv = f / FPS
            reveal = ease((tv - 2.5) / 5.5)
            n = max(2, int(reveal * len(path)))
            img = cloud.render(20 + 75 * tv / dur, -24 - 6 * np.sin(np.pi * tv / dur), 178.0, (-16.0, 0.0, -4.0), cw, H,
                               path=path[:n] if reveal > 0 else None)
            frame = Image.new("RGB", (W, H), BG)
            frame.paste(Image.fromarray(img), (0, 0))
            frame.paste(panel, (PX, GY))
            self.emit(frame)

    def manifold_panel(self, md):
        import colorsys
        ph = H - 2 * GY
        p = Image.new("RGB", (PW, ph), BG)
        dr = ImageDraw.Draw(p)
        F = self.fonts
        dr.text((0, 0), "The contact manifold", fill=INK, font=F[("Bold", 36)])
        y = 70
        paras = [("Every pose in which the hook touches the eyelet without penetrating it: a 5-D surface in the 6-D "
                  "space of hook poses, made of pieces, one per contact mode.", INK),
                 (f"Shown: {md['n_total'] / 1e6:.2f} M contact poses sampled with an exact CAD contact model on the "
                  "GPU, drawn at the hook's position and coloured by mode, in hues by the side of the loop touched:",
                  MUTED)]
        for text, col in paras:
            for line in wrap(dr, text, F[("Regular", 19)], PW - 6):
                dr.text((0, y), line, fill=col, font=F[("Regular", 19)])
                y += 27
            y += 16
        for side, label in ((1, "the loop's left half"), (-1, "its right half"), (0, "the centre strip")):
            h0, h1 = SIDE_HUES[side]
            for j in range(6):
                rgb = colorsys.hsv_to_rgb((h0 + (h1 - h0) * j / 5) / 360, 0.72, 1.0)
                dr.rectangle([j * 14, y + 4, j * 14 + 11, y + 15], fill=tuple(int(255 * c) for c in rgb))
            dr.text((96, y), label, fill=INK, font=F[("Regular", 19)])
            y += 30
        y += 18
        for line in wrap(dr, "White: the trained policy's path. It reaches the manifold, then slides over it into the seated mode.",
                         F[("Regular", 19)], PW - 6):
            dr.text((0, y), line, fill=INK, font=F[("Regular", 19)])
            y += 27
        return p

    def seq_training(self, fin, panel_fin, n_ok_fin):
        """Back to the collage, rewound to iteration 0, then the milestones of training."""
        t_fin = fin["end"].max() * DT + 1.0  # every outcome mark fully in
        for f in range(int(1.7 * FPS)):
            frame = self.grid(self.last, t_fin, panel=panel_fin)
            a = ease(f / 10) * (1 - ease((f - 1.3 * FPS) / 8))
            self.emit(self.overlay_text(frame, [("1 · How did the policy learn this?", ("Bold", 46), INK)], a))
        rew = 1.5
        for f in range(int(rew * FPS)):
            u = ease(f / (rew * FPS))
            it_s = self.last * (1 - u)
            p = self.panel(it_s, it_s, int(round(n_ok_fin * (1 - u))), int(round(N_TILES * (1 - u))), "", "")
            frame = self.grid(self.last, t_fin * (1 - u), back=True, desat=0.8 * np.sin(np.pi * min(1, 1.2 * u)), panel=p)
            self.emit(self.overlay_text(frame, [("◀◀  rewinding to iteration 0", ("glyph", 22), INK)], 1.0))
        captions = self.captions()
        speed, prev, last_frame = 3.0, 0, None
        for c in self.chosen:
            r = self.roll[c]
            t_max = min(r["end"].max() * DT, E.MAX_EPISODE_STEPS * DT)
            for f in range(int((t_max / speed + 0.9) * FPS)):
                tv = f / FPS
                ts = tv * speed
                it_s = prev + (c - prev) * ease(tv / 0.4)
                ends = r["end"] * DT
                n_done = int((ends <= ts).sum())
                n_ok = int(((ends <= ts) & r["success"]).sum())
                p = self.panel(it_s, it_s, n_ok, n_done, captions.get(c, ""), "untrained · random actions" if c == 0 else "")
                frame = self.grid(c, ts, panel=p)
                if last_frame is not None and f < 6:  # a short dissolve from the last checkpoint's outcome
                    frame = Image.blend(last_frame, frame, (f + 1) / 7)
                self.emit(frame)
            prev, last_frame = c, frame
        for _ in range(int(0.6 * FPS)):
            self.emit(last_frame)

    def est_frames(self, z):
        """The estimation episode in the world (the true eyelet's frame): hypotheses' loop centres, ghosts, errors."""
        R_wr, p_wr = Rotation.from_matrix(z["base_rot"]), z["base_pos"]

        def world(g):  # eyelet poses in the robot's frame (mm, rotation vector deg) -> the world (mm, wxyz)
            g = np.atleast_2d(g)
            R = R_wr * Rotation.from_rotvec(g[:, 3:], degrees=True)
            return np.c_[R_wr.apply(g[:, :3]) + p_wr, R.as_quat(scalar_first=True)]

        self.scene.pose(np.r_[0, 0, 0, 1.0, 0, 0, 0])
        eye_v = geom_world_vertices(self.scene.m, self.scene.d, "eyelet") * 1e3
        c_e = eye_v[eye_v[:, 2] > -15].mean(0)  # the loop's centre

        def dots(g):
            wg = world(g)
            return wg[:, :3] + Rotation.from_quat(wg[:, 3:], scalar_first=True).apply(c_e)

        prior = np.random.default_rng(1).uniform(-BOUND, BOUND, (len(z["particles"][0]), 6))
        out = dict(world=world, eye_v=eye_v,
                   sets=[dots(prior)] + [dots(x) for x in z["particles"]],
                   ghosts=[world(np.zeros(6))[0]] + [world(e)[0] for e in z["estimates"]],
                   errs=[(np.linalg.norm(z["err"][:3]), np.linalg.norm(z["err"][3:]))] + [tuple(e) for e in z["errors"]],
                   checks=[0] + [int(c) for c in z["checks"]],
                   traj=np.vstack([z["explore"], z["retrace"][1:]]),
                   ns=np.r_[z["nsamp"], z["nsamp_retrace"][1:]].astype(float))
        tr = z["touches_retrace"].copy()
        tr[:, 0] += EXPLORE_STEPS
        out["touch"] = np.vstack([z["touches"], tr])
        return out

    def seq_estimation(self, z):
        """Idea 2: the eyelet found by touch. The robot explores, its belief's particles collapse as contacts come."""
        sc, e = self.scene, self.est_frames(z)
        vw = PX - 24
        traj, ns, sets, ghosts, errs, checks, touch = (e[k] for k in ("traj", "ns", "sets", "ghosts", "errs", "checks",
                                                                     "touch"))
        cam0 = fit_camera(np.vstack([sets[0], traj[:, :3], e["eye_v"]]) * 1e-3, 50, -24, sc.m.vis.global_.fovy, vw / H,
                          margin=1.04)
        cam1 = sc.contact_camera(z["assemble"][-1], vw / H, az=50, el=-20, reach=0.045)

        def frame(step, s0, s1, k, alpha_eye, cam, n_shown, stage):
            d = (1 - k) * sets[s0] + k * sets[s1]
            g0, g1 = ghosts[s0], ghosts[s1]
            q1 = g1[3:] if np.dot(g0[3:], g1[3:]) >= 0 else -g1[3:]
            ghost = np.r_[(1 - k) * g0[:3] + k * g1[:3], (1 - k) * g0[3:] + k * q1]
            tp = touch[touch[:, 0] <= step][:, 1:]
            img = sc.render(interp(traj, step * DT), cam, vw, H, ghost=ghost, eyelet_alpha=alpha_eye,
                            dots=[(d, 0.45, (0.35, 0.95, 0.55, 0.85), 0.55), (tp, 1.0, (1.0, 0.32, 0.28, 1.0), 0.7)],
                            shadows=False)
            fr = Image.new("RGB", (W, H), BG)
            fr.paste(Image.fromarray(img), (0, 0))
            fr.paste(self.est_panel(n_shown, errs[stage], stage, checks, errs), (PX, GY))
            return fr

        # the setting
        still = frame(0, 0, 0, 0.0, 0.35, cam0, 0, 0)
        e0 = errs[0]
        for f in range(int(3.4 * FPS)):
            a = ease(f / 10)
            self.emit(self.overlay_text(still, [
                ("2 · Finding the eyelet by touch", ("Bold", 46), INK),
                (f"The robot's belief of the eyelet (green ghost) is {e0[0]:.0f} mm and {e0[1]:.0f}° off.",
                 ("Regular", 22), INK),
                ("It cannot see the real eyelet (blue): it has to feel for it.", ("Regular", 22), INK)],
                a, center=(vw / 2, H - 150)))
        # probing: exploration with noise, then retracing; the posterior after 10, 20, 40, ... samples
        speed, pause = 1.6, 0.8  # the motion holds at each checkpoint while its posterior settles in
        n_steps = len(traj) - 1
        stage, t_change, s_from, step, tv = 0, -1.0, 0, 0.0, 0.0
        while step < n_steps or tv - t_change < pause:
            n_now = float(np.interp(step, np.arange(len(ns)), ns))
            holding = t_change >= 0 and tv - t_change < pause
            if not holding and stage + 1 < len(checks) and checks[stage + 1] <= n_now + 1e-6:
                s_from, stage, t_change, holding = stage, stage + 1, tv, True
            k = float(ease((tv - t_change) / 0.5)) if t_change >= 0 else 1.0
            self.emit(frame(step, s_from, stage, k, 0.35, cam0, checks[stage] if holding else n_now, stage))
            tv += 1 / FPS
            if not holding:
                step = min(step + speed / FPS / DT, n_steps)
        # the estimate: the camera closes in, the real eyelet appears under the ghost
        last = len(sets) - 1
        el = errs[last]
        for f in range(int(3.0 * FPS)):
            tv = f / FPS
            u = float(ease(tv / 2.0))
            cam = cam_like(cam0, lookat=(1 - u) * np.asarray(cam0.lookat) + u * np.asarray(cam1.lookat),
                           distance=(1 - u) * cam0.distance + u * cam1.distance,
                           azimuth=(1 - u) * cam0.azimuth + u * cam1.azimuth,
                           elevation=(1 - u) * cam0.elevation + u * cam1.elevation)
            fr = frame(n_steps, last, last, 1.0, 0.35 + 0.65 * float(ease(tv / 1.2)), cam, ns[-1], last)
            self.emit(self.overlay_text(fr, [(f"Estimate: {el[0]:.1f} mm and {el[1]:.1f}° from the true pose",
                                              ("Bold", 30), GREEN),
                                             (f"from {checks[-1]} contact samples, {n_steps * DT:.0f} s of probing",
                                              ("Regular", 22), INK)],
                                         ease((tv - 0.8) / 0.5), center=(vw / 2, H - 120)))

    def est_panel(self, n_now, err, stage, checks, errs):
        ph = H - 2 * GY
        p = Image.new("RGB", (PW, ph), BG)
        dr = ImageDraw.Draw(p)
        F = self.fonts
        dr.text((0, 0), "2 · Finding the eyelet by touch", fill=INK, font=F[("Bold", 30)])
        dr.text((0, 40), "blind: no camera, only the robot's own pose and contact", fill=MUTED, font=F[("Light", 19)])
        y = 96
        dr.text((0, y), "CONTACT SAMPLES SO FAR", fill=MUTED, font=F[("Medium", 14)])
        dr.text((0, y + 18), f"{int(n_now)}", fill=INK, font=F[("Bold", 64)])
        y += 118
        dr.text((0, y), "ESTIMATE ERROR · POSITION · ROTATION", fill=MUTED, font=F[("Medium", 14)])
        dr.text((0, y + 18), f"{err[0]:.1f} mm", fill=BLUE, font=F[("Bold", 40)])
        dr.text((210, y + 18), f"{err[1]:.1f}°", fill=AMBER, font=F[("Bold", 40)])
        y += 92
        cx0, cw, ch = 48, PW - 64, 190
        cy0 = y + 26
        dr.text((0, y), "ERROR AS CONTACTS ACCUMULATE", fill=MUTED, font=F[("Medium", 14)])
        for v in (0, 25, 50):
            yy = cy0 + ch * (1 - v / 50)
            dr.line([cx0, yy, cx0 + cw, yy], fill=FAINT, width=1)
            dr.text((cx0 - 6, yy), f"{v}", fill=MUTED, font=F[("Light", 15)], anchor="rm")

        def xm(n):
            return cx0 + cw * np.log(n / 6) / np.log(600 / 6)

        for xt in (10, 30, 100, 300):
            dr.text((xm(xt), cy0 + ch + 6), f"{xt}", fill=MUTED, font=F[("Light", 15)], anchor="ma")
        dr.text((cx0 + cw / 2, cy0 + ch + 26), "contact samples (log scale)", fill=MUTED, font=F[("Light", 15)], anchor="ma")
        for j, col in ((0, BLUE), (1, AMBER)):
            pts = [(xm(checks[i]), cy0 + ch * (1 - min(errs[i][j], 50) / 50)) for i in range(1, stage + 1)]
            if len(pts) > 1:
                dr.line(pts, fill=col, width=3)
            for x, yv in pts:
                dr.ellipse([x - 4, yv - 4, x + 4, yv + 4], fill=col)
        for x, col, label in ((cx0, BLUE, "position (mm)"), (cx0 + 150, AMBER, "rotation (deg)")):
            dr.rectangle([x, cy0 + ch + 54, x + 10, cy0 + ch + 64], fill=col)
            dr.text((x + 16, cy0 + ch + 50), label, fill=MUTED, font=F[("Light", 15)])
        y = cy0 + ch + 92
        for text in ("Each contact is a constraint: the eyelet must sit exactly where the hook just touched it.",
                     "A particle filter (sequential Monte Carlo) keeps 4,096 guesses of the eyelet's pose (green dots) "
                     "and scores each against every contact with the exact CAD contact model, on the GPU.",
                     "Guesses that contradict a contact die out, so the cloud collapses onto the true pose."):
            for i, line in enumerate(wrap(dr, text, F[("Regular", 18)], PW - 22)):
                if i == 0:
                    dr.ellipse([0, y + 8, 7, y + 15], fill=MUTED)
                dr.text((16, y), line, fill=INK, font=F[("Regular", 18)])
                y += 25
            y += 12
        dr.text((0, ph - 26), "protocol: explore, estimate once, retrace, assemble", fill=MUTED, font=F[("Light", 15)])
        return p

    def seq_compare(self, z):
        """The same policy from the same start, with the belief it had and with the estimate."""
        sc, e = self.scene, self.est_frames(z)
        tw, th, gap = 880, 660, 40
        xl, y0 = (W - 2 * tw - gap) // 2, 250
        cam = sc.tile_camera(z["control"][0])
        g_bel, g_est = e["ghosts"][0], e["ghosts"][-1]
        e0, el = e["errs"][0], e["errs"][-1]
        runs = [(z["control"], g_bel, "With the belief it had", f"off by {e0[0]:.0f} mm and {e0[1]:.0f}°",
                 bool(z["control_assembled"])),
                (z["assemble"], g_est, "With the estimate", f"off by {el[0]:.1f} mm and {el[1]:.1f}°",
                 bool(z["assembled"]))]
        speed = 2.0
        t_end = [(len(tr) - 1) * DT for tr, *_ in runs]
        F = self.fonts
        for f in range(int((max(t_end) / speed + 1.4) * FPS)):
            ts = f / FPS * speed
            fr = Image.new("RGB", (W, H), BG)
            dr = ImageDraw.Draw(fr)
            dr.text((W / 2, 52), "Same policy, same start, two beliefs", fill=INK, font=F[("Bold", 46)], anchor="ma")
            dr.text((W / 2, 116), "the RL policy acts on where it believes the eyelet is (green ghost)", fill=MUTED,
                    font=F[("Light", 22)], anchor="ma")
            for j, ((tr, ghost, title, sub, ok), te) in enumerate(zip(runs, t_end)):
                x = xl + j * (tw + gap)
                img = sc.render(interp(tr, min(ts, te)), cam, tw, th, ghost=ghost, shadows=False)
                fr.paste(Image.fromarray(img), (x, y0))
                dr.text((x, y0 - 64), title, fill=INK, font=F[("Medium", 28)])
                dr.text((x, y0 - 30), sub, fill=MUTED, font=F[("Light", 20)])
                if ts >= te:
                    col = GREEN if ok else RED
                    k = float(ease((ts - te) / speed / 0.3))
                    dr.rectangle([x - 3, y0 - 3, x + tw + 2, y0 + th + 2], outline=col, width=max(1, int(4 * k)))
                    if k > 0.5:
                        dr.text((x + tw / 2, y0 + th + 18), "Assembled" if ok else "Fails: never seats",
                                fill=col, font=F[("Bold", 36)], anchor="ma")
            self.emit(fr)

    def seq_closing(self):
        """Both ideas, on a darkened still of what came before."""
        bg = Image.fromarray(self.prev).filter(ImageFilter.GaussianBlur(14))
        bg = Image.blend(Image.new("RGB", (W, H), BG), bg, 0.22)
        rec = self.log[self.last]
        mins = rec["hours"] * 60
        ev = json.load(open(self.final_eval)) if self.final_eval else None
        n_ok, n_ev = (round(ev["success"] * ev["episodes"]), ev["episodes"]) if ev else (None, None)
        lines = [("Two ideas, one assembly", ("Bold", 58), INK),
                 ("", ("Light", 22), INK),
                 ("1 · Assembly control learned with reinforcement learning", ("Medium", 30), INK),
                 (f"from random actions to {n_ok:,} / {n_ev:,} random starts in {mins:.0f} minutes of training"
                  if ev else f"from random actions to success in {mins:.0f} minutes of training", ("Light", 22), MUTED),
                 ("", ("Light", 22), INK),
                 ("2 · Blind, contact-based estimation of the eyelet", ("Medium", 30), INK),
                 (f"at ±30 mm / ±30°, one SMC estimate from touch lifts closed-loop success "
                  f"from {RLEST_NO_UPDATE:.0f}% to {RLEST_SMC:.0f}% (500 cases)", ("Light", 22), MUTED),
                 ("", ("Light", 22), INK),
                 ("PPO · curriculum learning · sequential Monte Carlo · exact CAD contact model on the GPU · MuJoCo",
                  ("Light", 20), MUTED)]
        for f in range(int(6.5 * FPS)):
            a = ease(f / 14)
            fr = self.overlay_text(bg, lines, a, box=False, center=(W / 2, H / 2))
            fade = 1 - ease((f - 5.5 * FPS) / FPS)
            self.emit((np.asarray(fr) * fade).astype(np.uint8))

    def captions(self):
        """A line per shown checkpoint: what is happening at that stage of training."""
        out, said = {}, set()

        def once(key, text):
            said.add(key)
            return text

        for c in self.chosen:
            r = self.roll[c]
            s, n = r["success"].mean(), int(r["success"].sum())
            lvl = self.log.get(c, {}).get("level", 0)
            if c == 0:
                out[c] = "The untrained network explores at random"
            elif s == 0:
                out[c] = (once("zero", "Training episodes start near the goal (level 0)") if "zero" not in said
                          else "Every random start still fails")
            elif "first" not in said:
                out[c] = once("first", "The first assembly from a random start")
            elif s < 0.5:
                out[c] = "A few random starts solved"
            elif "half" not in said:
                out[c] = once("half", "Over half of the random starts solved")
            elif lvl > 0 and "level" not in said:
                out[c] = once("level", "The curriculum moves training starts further out")
            elif c == self.last and s < 1.0:
                out[c] = (f"{64 - n} hard starts still time out" if 64 - n > 1
                          else "Final policy: one hard start still times out")
            elif s < 1.0:
                out[c] = "Most random starts solved"
            elif "all" not in said:
                out[c] = once("all", "Every random start solved")
            else:
                out[c] = "Training continues: faster, steadier motions"
        return out


def cmd_render(a):
    chosen = [int(v) for v in a.checkpoints.split(",")] if a.checkpoints else []
    v = Video(a.run, a.out, chosen, a.final_eval)
    print("checkpoints shown:", v.chosen, "hero start", v.order[HERO_SLOT])
    v.run(a.out / a.name, dict(np.load(a.estimation)), dict(np.load(a.manifold)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rollouts")
    r.add_argument("run", type=Path)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--workers", type=int, default=16)
    es = sub.add_parser("estimation", help="the blind-estimation demo episode(s)")
    es.add_argument("--cases", type=int, nargs="+", required=True, help="eval_set_T30z_500 case indices")
    es.add_argument("--out", type=Path, required=True)
    mf = sub.add_parser("manifold", help="the contact set's points, mode colours and gallery poses for the video")
    mf.add_argument("--out", type=Path, required=True)
    mf.add_argument("--points", type=int, default=350000)
    v = sub.add_parser("render")
    v.add_argument("run", type=Path)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--checkpoints", help="iterations to show, comma-separated (default: chosen along the curve)")
    v.add_argument("--name", default="hook_rl_training.mp4")
    v.add_argument("--final-eval", type=Path, help="eval_hook_rl summary.json of the last checkpoint, for the closing card")
    v.add_argument("--estimation", type=Path, required=True, help="an estimation_caseNNN.npz (`estimation`)")
    v.add_argument("--manifold", type=Path, required=True, help="manifold.npz (`manifold`)")
    a = p.parse_args()
    {"rollouts": cmd_rollouts, "render": cmd_render, "estimation": cmd_estimation, "manifold": cmd_manifold}[a.cmd](a)


if __name__ == "__main__":
    main()

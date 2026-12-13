#!/usr/bin/env python3
"""Closed-loop eyelet estimation in the KUKA hook cell: the robot (kuka_hook_campaign --estimator smc) and the Newton cell
(kuka_hook_newton run --estimator smc) run rlest_run.py's protocol, the best estimator + controller of the sim study
(bench_nominal/rlest/REPORT.md, +-30, 500 trials: 87.8% assembled against 64.0% without an update and 94.6% for the
oracle; ungated, as a P >= 0.9 gate cost 4.4 points; prims+p refinement added nothing), through kuka_hook_deploy's
loop, with the estimate iterated until the trial ends (the study's "next": re-estimation during assembly):

  1. explore    up to --explore-steps of the policy under exploration noise (Exploring), never declaring; the table
                limit, guards and ModelMatch as in any episode. --explore-mode action: rlest's noise on each action
                (--explore-noise x N(0, 1), normalised, then clipped). --explore-mode trajectory: sunrise-wrapper's
                hook exploration (complex_assembly_motion estimate_and_execute_ideal_trajectory, hook_v6.yaml): a
                smooth random offset of the hook from the policy's own path (SD --explore-traj-std, 3/15/6 mm and
                3/3/3 deg, z only downward), fading to zero by --explore-traj-decay of the reference path and with
                the steps spent; the policy sees the hook without the offset, so it never fights it. With
                --est-explore it re-estimates every --est-every steps as it goes (sunrise-wrapper estimates after
                each chunk), so the belief it explores in improves. It ends when the policy would declare (its done
                head > 0), a guard trips, or the hook strays --explore-leash-mm from the reference path (2026-11-04,
                the robot at +-15 mm in y with a y sweep: 4 / 4 trials wandered up to 178 mm above the eyelet into
                A7 / wrist flips). A declaration then either ends the exploration (--explore-declare retrace: the
                sim study's 80 steps without declaring pushed a seated hook into A2 in 3 / 3 Newton cases) or the
                trial (end: the policy has declared completion, in a belief the estimates have been correcting;
                only once an estimate has been taken, else it ends the exploration: on the robot at +-15 mm in y
                two trials declared on the starting belief, 26 mm off). An estimate on its prior box's edge is never
                taken: the contacts fit no pose inside it (that run's contacts were 99% free space: 22 mm from the
                eyelet, the force reading 5.6 N there under trajectory noise; 2.6 N in the +-5 run)
                --explore-mode reference replaces this phase with OPEN-LOOP OBSERVATION COLLECTION, no policy
                (observe): sunrise-wrapper's hook exploration, the reference path executed in noisy chunks in the
                latest estimate (the policy collected too few useful contacts for good estimates, user 2026-11-04).
                It ends early once the estimate has settled (--obs-stop-*: Estimates.settled)
  2. estimate   an SMC estimate of the eyelet in the belief frame from the exploration's contact samples (the 10 ms
                samples of each chunk's last --est-rest-s, the arm settled, whose hook-frame force is >= --est-contact-n;
                at most --est-max-samples, evenly thinned):
                rlest_estimate's smc (exact CAD objective on contact_gpu, tempered SMC, uniform prior +-bound per axis
                about the belief, residual SD --est-sigma; the tolerance-mass estimate and its P(correct) at 5 mm /
                5 deg), with the FREE SPACE samples as well (below), the prior box centred --est-center off the
                belief. It replaces the belief when P >= --est-gate; with too few contacts the belief stays. On the
                y15 robot run (2026-11-04, 217 estimates) P(correct) told the wrong ones apart: the good (< 4 mm)
                median 1.00, 10th pct 0.95; the wrong-side y ~ -3 mm ones of 3 trials 0.50-0.82 (a gate of 0.9 keeps
                > 90% of the good and would have stopped one trial's 8-estimate flip and another's final switch to
                10.7 mm off), against the sim study's finding above: the robot stages set --est-gate 0.9
  3. retrace    back along the explored path to the start, to the flange poses measured at the explore steps' starts
                (the hook moves about its origin, as an action does), skipping those a straight move passes within
                --retrace-tol (simplify_path; one chunk per step took ~50 s, 35-40% of a y15 trial, and gathers
                nothing); no joint-margin guard (the poses were all reached, and a guard may be what ended the
                exploration), the wrench guard kept
  4. assemble   the policy from there with the (new) belief, RE-ESTIMATING: every --est-every steps a finished
                estimate is taken and the next started once --est-new-contacts more contact samples have come in; they
                run in the background, the arm moving meanwhile (the one before the retrace is waited for). Each
                estimate is made afresh from every contact
                of the trial so far (explore, retrace, assemble) with the first prior (+-bound about the starting
                belief: batch SMC, no compounding) and replaces the belief from the next step on, with no retrace
  The trial ends only when the policy declares (then the pull test) or its budget, --max-steps for ALL the phases,
  runs out, or its time limit (--trial-s, wall clock, all the phases), or on a guard or fault.

The SMC needs torch and CUDA, which the robot's env (hook_fri) and Newton's (newton_hook) lack: Estimator starts this
file's `serve` in mujoco_env and asks it for each estimate over a pipe (JSON lines). The robot holds still meanwhile
(~5-10 s on the GPU). The FRI driver has no real-time priority, and CPU load on this PC coincides with its session
drops (2026-11-04 07:24: this server's first torch.compile), so the server runs at nice 19 on two threads and
compiles everything in its warm-up, before the campaign connects.

CONTACT LABELS are the gap from the sim study, whose MuJoCo bench recorded the hook's true contact force (exact
labels). Here a contact is read from the wrench, which also moves without contact: against the CAD separation at the
calibrated seat (2026-11-04; 80 robot episodes, 40 Newton), a sample at >= 3 N anywhere in a chunk is free (> 3 mm
from the eyelet) 29% of the time on the robot (the joint-torque estimate's load-model and motion errors; 4.5 N median
in free space) and 26% in Newton (its spring reads the tracking lag while moving). Settled samples (a chunk's last
0.1 s) at >= 3 N in Newton and >= 6 N on the robot are free 4% of the time and keep 73% / 53% of the touching ones.
The Student-t likelihood (--est-robust) bounds what the rest can do.

FREE SPACE: the contacts say where the eyelet is; every sample under --est-free-n (1.5 N), moving or settled, says
where it is not: no eyelet pose may put the hook more than --est-free-margin inside it there (add_free: a one-sided
Gaussian residual per sample, scale --est-free-sigma, after the contacts'). Replayed on all 217 estimates of the y15
robot run (replay; 2026-11-05) with the box, centre, gate and stop below: margin 3 mm, scale 0.5 mm, <= 800 samples
ended 12 / 14 trials within 3 mm (the run 11, without free space 11), median 1.8 mm; one trial fixed (10.7 -> 1.5),
one held at the prior rather than a wrong estimate (21.2 -> 15.0), none worse than 1 mm; one (unmodelled contacts:
below) still wrong, 16 mm. A 1 mm margin vetoed the truth too (the calibration's ~1 mm): a wrong mode then read P >=
0.95 and would have stopped the observation 18 mm off; under the contacts' Student-t it was outvoted. The cost: an
estimate takes ~5 s (median; 0.9 s without), so fewer of them. On the y15 robot run (2026-11-04) the ~800-2000 such samples of a trial put
the hook inside the eyelet at the true pose 0-7 times in 13 / 14 trials (46 in one), so they agree with the CAD model.
Two trials there never found the eyelet: 83% and 40% of their contact labels were > 3 mm from it at the truth (the
hook 22-25 mm beside the eyelet, the belief's 15 mm and the 15 mm y noise added: unmodelled structure, or readings
just over 6 N), and the contact-only likelihood peaked at y -12 / -1 mm (truth +15 / -15); vetoing the y where the
free samples would sit inside the eyelet moved the peaks to +11 / -15, and ruled out the y ~ -3 mm wrong modes of two
more (300+ samples inside). The prior box was also too tight in x: the accepted estimates sat at x ~ -1.0 mm (12 / 14
trials; a calibration bias), and -x was the edge most hit; the robot stages centre the box there (--est-center -1 0 0)
and widen x and z to +-4.

TRANSLATION ONLY by default (--est-axes xyz: the rotation stays the belief's). On 20 recorded robot episodes at +-5
(offline, these labels, the policy's own contacts, prior +-5; 2026-11-04) the 6-DoF SMC improved translation in 80%
(median 5.05 -> 2.26 mm) but not rotation (4.96 -> 5.69 deg), within 5 mm / 5 deg 35% (the prior 20%); translation
only: 1.88 mm, rotation the prior's, within 50%. Contacts barely constrain rotation (as at +-20 / +-30 before). Its
P(correct) then covers the translation only (mean 0.97): no use as a gate. The sim study agrees on where the value
is: its SMC misses are all rotations (~20 deg, mostly rx) and a wrong estimate still helps there because it fixes
translation; at +-30 that trade pays, at +-5 a 20 deg miss is far worse than the prior. --est-axes 6dof is the
study's estimator exactly.

Steps are numbered through the phases (explore 0.., retrace, then assemble) in the log, the records and the episode
file, which also carries each step's phase and belief (bel_T): kuka_hook_newton_view.py replays the estimates as they
happened (the estimated eyelet moves when the belief does). The trial's record has each estimate (est_list: step,
contacts, P, error against the true eyelet) and the final belief's error (est_err_*) beside the prior's. The live
plot of the estimates (draw_plot, drawn by the server after each one) goes to --est-live-plot, by default one file for
every run (hook_rl/deploy/live_estimate.png: keep it open, e.g. eog), and each trial's to RUN/estimates/.

    offline (mujoco_env): the SMC on recorded episodes (robot or Newton runs: any episode_NNN.npz with chunks), scored
        against their true eyelet: what it makes of real contacts at a given sigma / contact threshold
        /home/rp/miniconda3/envs/mujoco_env/bin/python scripts/kuka_hook_smc.py offline RUN_DIR [...] --sigma 0.5
"""

import argparse
import json
import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import kuka_hook_deploy as D

SCRIPTS = Path(__file__).resolve().parent
MUJOCO_PY = "/home/rp/miniconda3/envs/mujoco_env/bin/python"  # torch + CUDA (the SMC's contact_gpu)
TOL = (5.0, 5.0)  # mm, deg: P(correct)'s tolerance (rlest_estimate.TOL)
PHASES = ("explore", "retrace", "assemble")
LIVE_PLOT = D.BULK / "live_estimate.png"  # every run's estimates plot as it is drawn: one file to keep open
_MG = None  # hook_mode_graph.ModeGraph, loaded in the server on first use
LAST_PLOT = None  # the last draw_plot payload sent (kuka_hook_campaign redraws it when its tally changes)


def tally_path(latest):
    """The campaign's success tally (kuka_hook_campaign writes it after every trial) beside the live plot."""
    return Path(latest).with_name("live_tally.json")


def tally_text(t):
    """Lines of the success tracker from a tally dict (kuka_hook_campaign.tally)."""
    lo, hi = t.get("ci", [None, None])
    rate = f"{100 * t['rate']:.0f}%" if t.get("rate") is not None else "--"
    ci = f", 95% CI {100 * lo:.0f}-{100 * hi:.0f}%" if lo is not None and t.get("ran") else ""
    lines = [f"{t.get('run', '')}", f"assembled {t.get('assembled', 0)} / {t.get('ran', 0)}  ({rate}{ci})",
             f"trials {t.get('trials', 0)}; paused {t.get('paused', 0)}; skipped {t.get('skipped', 0)}"]
    if t.get("mean_trial_s") is not None:  # only tallies that carry it (the paper pipeline's, 2026-12-12)
        ok = t.get("mean_success_s")
        lines.append(f"avg time per trial {_mmss(t['mean_trial_s'])}"
                     + (f"  (assembled {_mmss(ok)})" if ok is not None else ""))
    return lines + ["last: " + (" ".join(t.get("last", [])) or "--")]


def _mmss(s):
    """Seconds as '95 s' below 2 min, else '4 min 05 s'."""
    s = int(round(float(s)))
    return f"{s} s" if s < 120 else f"{s // 60} min {s % 60:02d} s"
FREE_SEND = 2000  # free-space samples sent with an estimate at most (the server keeps those near the eyelet)
HOOK_REACH_MM = 80.0  # the hook's centreline from its origin, at most: how far a turn of the eyelet moves a point


class Exploring:
    """The policy under exploration noise. It never declares; its wish to (the done head > 0) is passed on unchanged,
    which ends the exploration (run_episode: "declared done"). The noise (cfg.explore_mode; module docstring):
      action      cfg.explore_noise x N(0, 1) on each normalised motion action (rlest_run's)
      trajectory  sunrise-wrapper's (complex_assembly_motion _apply_smooth_exploration_noise): a smooth random OFFSET
                  of the hook from the path the policy takes, in bel's axes (x, y, z mm; a rotation vector, deg, about
                  the hook's origin: an action's frame), N(0, cfg.traj_std) at a fresh anchor every cfg.traj_anchor
                  steps, linear between, at most cfg.traj_max_step mm / deg of change per step, z only downward, scaled by max(0, 1 - progress / cfg.traj_decay) (progress:
                  the nearest point of the policy's reference path, 1 mm per deg) times max(0, 1 - step / (cfg.
                  traj_time_zero x budget)). The policy is shown the hook with the offset taken off (as sunrise-
                  wrapper's executor restarts each chunk from the reference, it never fights the noise); each step
                  moves by its action plus the offset's change, and max_delta grows to hold it
    cfg.leash mm: a pose the policy is shown farther than this from its reference path ends the exploration as a
    wish to declare would (self.leashed: how far)."""

    def __init__(self, pol, rng, cfg, budget):
        self.pol, self.rng, self.cfg, self.budget = pol, rng, cfg, budget
        self.k, self.n, self.md, self.leashed, self.progress = 0, np.zeros(6), pol.max_delta, None, 0.0
        self.a0, self.a1 = np.zeros(6), np.zeros(6)  # the anchors either side of the step
        self.ref_p, self.ref_R = pol.ref_pos_mm, Rotation.from_quat(pol.ref_quat, scalar_first=True)

    @property
    def max_delta(self):  # run_episode reads it after act(), for that step's chunk, the table limit and the log
        return self.md

    def features(self, T_bel_hook, w_hook, prev):
        T = T_bel_hook
        if self.cfg.explore_mode == "trajectory":  # the hook where the policy's own path has it
            T = D.make_tf(Rotation.from_rotvec(np.deg2rad(self.n[3:])).as_matrix().T @ T[:3, :3], T[:3, 3] - self.n[:3] * 1e-3)
        p = T[:3, 3] * 1e3
        dp = np.linalg.norm(self.ref_p - p, axis=1)
        dr = np.degrees((self.ref_R.inv() * Rotation.from_matrix(T[:3, :3])).magnitude())
        self.progress = float(np.argmin(dp ** 2 + dr ** 2)) / (len(self.ref_p) - 1)
        if self.cfg.leash is not None and dp.min() > self.cfg.leash:
            self.leashed = float(dp.min())
        return self.pol.features(T, w_hook, prev)

    def act(self, x):
        a = np.array(self.pol.act(x), dtype=float)
        k, c = self.k, self.cfg
        self.k += 1
        self.md = self.pol.max_delta
        if self.leashed is not None:
            a[6] = 1.0
            return a
        if a[6] > 0:
            return a
        a[6] = -1.0
        if c.explore_mode == "action":
            a[:6] += c.explore_noise * self.rng.normal(size=6)
            return a
        if k % c.traj_anchor == 0:
            scale = max(0.0, 1.0 - self.progress / c.traj_decay) * max(0.0, 1.0 - k / (c.traj_time_zero * self.budget))
            self.a0, self.a1 = self.a1, self.rng.normal(size=6) * c.traj_std * scale
            self.a1[2] = -abs(self.a1[2])
        n = self.a0 + (self.a1 - self.a0) * ((k % c.traj_anchor) + 1) / c.traj_anchor
        n = self.n + np.clip(n - self.n, -c.traj_max_step, c.traj_max_step)  # it lags an anchor too far for one step
        d = np.clip(a[:6], -1, 1) * self.pol.max_delta + (n - self.n)
        self.n = n
        self.md = np.maximum(self.pol.max_delta, np.abs(d))
        a[:6] = d / self.md
        return a

    def __getattr__(self, name):
        return getattr(self.pol, name)


def contact_poses(chunks, T_base_bel, T_fh, contact_n, rest_s=None):
    """The hook's poses (k, 7: mm, quaternion wxyz) in the belief frame at the chunk samples whose hook-frame force
    is at least contact_n, of each chunk's last rest_s (None: all): the SMC's samples (rlest_run record's inputs:
    robot-frame poses at contact)."""
    if not chunks:
        return np.zeros((0, 7))
    T = np.concatenate([c["T"] for c in chunks])
    w = np.concatenate([c["w_hook"] for c in chunks])
    keep = np.linalg.norm(w[:, :3], axis=1) >= contact_n
    if rest_s is not None:
        keep &= np.concatenate([c["t"] >= c["t"][-1] - rest_s - 1e-9 if len(c["t"]) else np.zeros(0, bool)
                                for c in chunks])
    if not keep.any():  # (newer scipy refuses an empty rotation stack)
        return np.zeros((0, 7))
    return bel_poses(T[keep], T_base_bel, T_fh)


def bel_poses(T, T_base_bel, T_fh):
    """Flange poses T (n, 4, 4, robot base) as hook poses (n, 7: mm, quaternion wxyz) in the belief frame."""
    H = np.einsum("ij,njk,kl->nil", D.inv_tf(T_base_bel), T, T_fh)
    return np.c_[H[:, :3, 3] * 1e3, Rotation.from_matrix(H[:, :3, :3]).as_quat(scalar_first=True)]


def free_poses(chunks, T_base_bel, T_fh, free_n, n_max=FREE_SEND):
    """The hook's poses (k, 7) in the belief frame at every chunk sample whose hook-frame force is under free_n, moving
    or settled: the hook touching nothing there, so no eyelet pose may put the hook inside it (FREE SPACE in the module
    docstring). At most n_max, evenly thinned in time; none when free_n is 0 / None."""
    if not chunks or not free_n:
        return np.zeros((0, 7))
    T = np.concatenate([c["T"] for c in chunks])
    w = np.concatenate([c["w_hook"] for c in chunks])
    idx = np.flatnonzero(np.linalg.norm(w[:, :3], axis=1) < free_n)
    if not len(idx):
        return np.zeros((0, 7))
    idx = idx[np.unique(np.linspace(0, len(idx) - 1, min(len(idx), n_max)).astype(int))]
    return bel_poses(T[idx], T_base_bel, T_fh)


def thin(poses, n):
    """At most n of the samples, evenly spaced in time (rlest_estimate.thin)."""
    if len(poses) <= n:
        return poses
    return poses[np.unique(np.linspace(0, len(poses) - 1, n).astype(int))]


def add_free(prob, free, bound, axes, margin, sigma_f, n_max, gaussian=True):
    """Free-space evidence on prob (FREE SPACE in the module docstring): one more residual per free-space sample,
    relu(-separation - margin) / sigma_f (zero unless the eyelet pose puts the hook more than margin mm inside it),
    after the contacts'; gaussian: these residuals Gaussian (a constraint: the Student-t the contacts use lets a
    trial's unmodelled contacts outvote it, 2026-11-05 replay), else under the contacts' Student-t. Only the samples some pose in the
    prior box could reach are kept (separation is 1-Lipschitz in the eyelet's translation: a sample farther than the
    box's half-diagonal from the eyelet at the box's centre can never penetrate), at most n_max, evenly in time.
    Returns how many were kept."""
    import torch
    M = prob.model
    pts = M.hook_points(np.asarray(free, dtype=np.float64))
    reach = float(np.linalg.norm(bound[:3])) + 5.0  # 5 mm: fast_separations may read a little high
    if axes == "6dof":
        reach += HOOK_REACH_MM * np.deg2rad(float(np.linalg.norm(bound[3:])))
    with torch.no_grad():
        s0 = M.fast_separations(torch.zeros(1, 6, device=prob.dev), pts)[0]
    idx = torch.nonzero(s0 < reach).flatten()
    if len(idx) > n_max:
        idx = idx[torch.unique(torch.linspace(0, len(idx) - 1, n_max, device=idx.device).round().long())]
    if not len(idx):
        return 0
    pts = pts[idx]
    contact = prob.residuals

    def residuals(g):
        return torch.cat([contact(g), torch.relu(-M.fast_separations(g, pts) - margin) / sigma_f], -1)

    prob.residuals = residuals
    if gaussian:
        k = prob.k

        def loglik(g):  # prob.residuals looked up at the call: estimate_local's xyz wrapper goes around this one
            r = prob.residuals(g)
            return prob.loglik_of(r[:, :k]) - 0.5 * (r[:, k:].double() ** 2).sum(-1)

        prob.loglik = loglik
    return int(len(idx))


def estimate_local(poses, bound, seed, sigma, robust=None, particles=4096, axes="6dof", free=None, free_margin=1.0,
                   free_sigma=None, free_max=400, stats=None, free_gaussian=True):
    """rlest_estimate's smc on poses (k, 7, belief frame): (g = x, y, z mm, rotation vector deg of the eyelet in the
    belief frame, P(correct)). axes "xyz": translation only, the rotation held at the belief's (the likelihood sees
    every particle unrotated; the draws' rotations are then zeroed). free (k', 7): free-space samples (add_free;
    free_sigma None: sigma); stats (a dict) gets how many were used. Needs torch (mujoco_env)."""
    import pose_filters as PF
    import rlest_estimate as R
    bound = np.broadcast_to(np.asarray(bound, dtype=np.float64), (6,)).copy()
    prob = PF.Problem(R.model(), np.asarray(poses, dtype=np.float64), sigma, bound, robust=robust)
    n_free = 0
    if free is not None and len(free):
        n_free = add_free(prob, free, bound, axes, float(free_margin), float(sigma if free_sigma is None else free_sigma),
                          int(free_max), bool(free_gaussian))
    if stats is not None:
        stats["free"] = n_free
    if axes == "6dof":
        est, mass, _ = R.smc_estimate(prob, int(seed), particles, TOL)
        fit_stats(prob, est, sigma, stats)
        try:  # diagnostics only: a failure here never costs the estimate
            rival_stats(prob, est, bound, axes, stats)
        except Exception as e:  # noqa: BLE001
            if stats is not None:
                stats["rival_error"] = repr(e)
        return np.asarray(est, dtype=float), float(mass)
    import torch
    import uq_analysis as UQ
    full = prob.residuals
    prob.residuals = lambda g: full(torch.cat([g[:, :3], torch.zeros_like(g[:, 3:])], 1))
    out = PF.smc(prob, n=particles, seed=int(seed))
    _, _, modes, _ = PF.polish(prob, out)
    w = PF.normalise(out["logw"]).cpu().numpy()
    x = out["x"].cpu().numpy().astype(np.float64)
    draw = x[np.random.default_rng(int(seed)).choice(len(x), 2048, p=w / w.sum())]
    extra = modes.cpu().numpy().astype(np.float64)
    draw[:, 3:], extra[:, 3:] = 0.0, 0.0
    est, mass = UQ.max_mass(draw, TOL, extra=extra)
    fit_stats(prob, est, sigma, stats)
    try:  # diagnostics only: a failure here never costs the estimate
        rival_stats(prob, est, bound, axes, stats, extra)
    except Exception as e:  # noqa: BLE001
        if stats is not None:
            stats["rival_error"] = repr(e)
    return np.asarray(est, dtype=float), float(mass)


FIT_MM = 3.0  # fit_stats: a contact sample within this of the eyelet CAD at the estimate is explained by it


def fit_stats(prob, g, sigma, stats):
    """How well the estimate g explains the data (stats["fit"], stats["free_pen"]; nothing when stats is None): the
    fraction of contact samples within FIT_MM of the CAD at g, and the free-space penalty there (0.5 sum of the
    free-space residuals squared: the hook put inside the eyelet where it touched nothing). 2026-12-09 robot runs:
    the trials whose contacts were with geometry outside the CAD (the hook 13-37 mm beside the eyelet) had wrong
    estimates at fit 0.57-0.74 and free_pen 11-254; every right one fit >= 0.90 with free_pen 0."""
    if stats is None:
        return
    import torch
    with torch.no_grad():
        x = torch.as_tensor(np.asarray(g, dtype=np.float64)[None], device=prob.dev, dtype=torch.float32)
        r = prob.residuals(x)[0].double()
    k = prob.k
    rc, rf = r[:k] * float(sigma), r[k:]
    stats["fit"] = float((rc.abs() < FIT_MM).double().mean()) if k else 1.0
    stats["free_pen"] = float(0.5 * (rf ** 2).sum()) if len(rf) else 0.0


RIVAL_MM = 5.0  # rival_stats: a local optimum this far (position) from the estimate is a rival explanation


def rival_stats(prob, est, bound, axes, stats, modes=None):
    """AMBIGUITY of the estimate (stats["rival_dll"], ["rival_g"], ["best_dll"]; nothing when stats is None): Gauss-
    Newton from a grid over the prior box (3 x, 9 y, the box's centre z) plus the SMC's polished modes, and the
    robust log likelihood (prob.loglik: the contacts' Student-t, free space included) of every local optimum. rival_dll
    = loglik(estimate) - the best loglik of an optimum more than RIVAL_MM from it (small or negative: another lane of
    the eyelet explains the contacts as well; inf: none found); best_dll = the best optimum's loglik - the estimate's.
    2026-12-09 robot runs: the misses were confident (P 1.00) estimates 15-26 mm off, the hook's contacts explained by
    the neighbouring lane; P measures the particles' spread, which collapses onto one lane."""
    if stats is None:
        return
    import torch
    import pose_filters as PF
    b = np.broadcast_to(np.asarray(bound, dtype=np.float64), (6,))
    seeds = np.array([[x, y, 0.0, 0.0, 0.0, 0.0] for x in np.linspace(-0.8, 0.8, 3) * b[0]
                      for y in np.linspace(-0.9, 0.9, 9) * b[1]])
    est = np.asarray(est, dtype=np.float64)
    if modes is not None and len(modes):
        seeds = np.vstack([seeds, np.asarray(modes, dtype=np.float64)])
    seeds = np.vstack([seeds, est[None]])
    if axes == "xyz":
        seeds[:, 3:] = 0.0
    x = torch.as_tensor(seeds, dtype=torch.float32, device=prob.dev)
    xg, _, _ = PF.gauss_newton(prob, x, iters=30, held=(3, 4, 5) if axes == "xyz" else ())
    with torch.no_grad():
        ll = prob.loglik(xg).cpu().numpy().astype(np.float64)
        ll_est = float(prob.loglik(torch.as_tensor(est[None], dtype=torch.float32, device=prob.dev))[0])
    xg = xg.cpu().numpy().astype(np.float64)
    far = np.linalg.norm(xg[:, :3] - est[:3], axis=1) > RIVAL_MM
    stats["best_dll"] = float(max(ll.max(), ll_est) - ll_est)
    if far.any():
        j = int(np.argmax(np.where(far, ll, -np.inf)))
        stats["rival_dll"], stats["rival_g"] = float(ll_est - ll[j]), xg[j].round(3).tolist()
    else:
        stats["rival_dll"], stats["rival_g"] = float("inf"), None


class Estimator:
    """`serve` in mujoco_env behind a pipe (JSON lines; the server answers every request in order). Estimates run in
    the background (submit, then take what has come: the arm keeps moving meanwhile); estimate() waits for one, as
    estimate_local returns it. Answers are read from the raw pipe and split here: a line already in Python's buffer
    would be invisible to select."""

    def __init__(self, sigma, robust=None, particles=4096, axes="6dof", log=print, python=MUJOCO_PY, timeout_s=300.0,
                 free_margin=1.0, free_sigma=None, free_max=400, free_gaussian=True, method="smc"):
        self.cfg = {"sigma": float(sigma), "robust": robust, "particles": int(particles), "axes": axes,
                    "free_margin": float(free_margin), "free_sigma": free_sigma, "free_max": int(free_max),
                    "free_gaussian": bool(free_gaussian), "method": method}
        self.method = method
        self.log, self.timeout_s = log, timeout_s
        env = {**os.environ, "PYTHONPATH": str(SCRIPTS) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "TORCHINDUCTOR_COMPILE_THREADS": "1",
               "HOOK_EST_METHOD": method, "HOOK_EST_PARTICLES": str(int(particles))}
        if env.get("CUDA_VISIBLE_DEVICES") == "":  # a caller that hid the GPU from itself
            del env["CUDA_VISIBLE_DEVICES"]
        self.proc = subprocess.Popen([python, "-u", str(SCRIPTS / "kuka_hook_smc.py"), "serve"], cwd=SCRIPTS, env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self._buf, self.pending, self.results = b"", [], []  # pending: the kinds asked and not answered, in order
        t0 = time.time()
        ready = self._line(self.timeout_s)
        if ready is None:
            raise RuntimeError(f"the SMC estimator did not start in {self.timeout_s:.0f} s")
        if method == "ens":
            log(f"ENSEMBLE estimator ready ({ready.get('device')}; members {ready.get('ens')}; x, y only: rotation "
                f"the belief's, z the fixture's; warm-up {time.time() - t0:.0f} s)")
        else:
            log(f"SMC estimator ready ({ready.get('device')}; {axes}, sigma {sigma} mm, robust {robust}, {particles} "
                f"particles; warm-up {time.time() - t0:.0f} s)")

    def _line(self, timeout):
        """The next answer, waiting up to timeout s; None if none has come."""
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buf:
            r, _, _ = select.select([self.proc.stdout], [], [], max(0.0, deadline - time.monotonic()))
            if not r:
                return None
            data = os.read(self.proc.stdout.fileno(), 1 << 16)
            if not data:
                raise RuntimeError(f"the SMC estimator exited (code {self.proc.poll()})")
            self._buf += data
        line, self._buf = self._buf.split(b"\n", 1)
        msg = json.loads(line)
        if not msg.get("ok", False):
            raise RuntimeError(f"the SMC estimator failed: {msg.get('error')}")
        return msg

    def _send(self, req, kind):
        self.proc.stdin.write((json.dumps(req) + "\n").encode())
        self.proc.stdin.flush()
        self.pending.append(kind)

    def _collect(self, wait):
        """Read the answers that have come; wait: until no estimate is outstanding."""
        while self.pending:
            outstanding = "est" in self.pending
            msg = self._line(self.timeout_s if wait and outstanding else 0.0)
            if msg is None:
                if wait and outstanding:
                    raise RuntimeError(f"the SMC estimator gave no answer in {self.timeout_s:.0f} s")
                return
            if self.pending.pop(0) == "est":
                self.results.append(msg)

    def submit(self, poses, bound, seed, free=None):
        """Start an estimate (estimate_local's arguments; free: free-space samples); take() hands it over when done."""
        self._send({"poses": np.asarray(poses, float).round(4).tolist(), "bound": np.broadcast_to(bound, 6).tolist(),
                    "seed": int(seed), "free": None if free is None else np.asarray(free, float).round(4).tolist(),
                    **self.cfg}, "est")

    def busy(self):
        return "est" in self.pending

    def take(self, wait=False):
        """The oldest finished estimate, (g, P, s, free-space samples used), or None; wait: for the outstanding one."""
        self._collect(wait)
        if not self.results:
            return None
        m = self.results.pop(0)
        self.last = {"fit": m.get("fit"), "free_pen": m.get("free_pen"),  # fit_stats and rival_stats of the estimate
                     "rival_dll": m.get("rival_dll"), "rival_g": m.get("rival_g"), "best_dll": m.get("best_dll")}
        return np.array(m["g"], dtype=float), float(m["p"]), float(m["time_s"]), int(m.get("free", 0))

    def estimate(self, poses, bound, seed, free=None):
        self.drain()
        self.submit(poses, bound, seed, free)
        return self.take(wait=True)

    def plot(self, payload):
        """Have the server draw an estimates plot (draw_plot), in the queue after any estimate asked before."""
        self._send({"plot": payload}, "plot")

    def drain(self):
        """Wait for every answer outstanding and drop the estimates among them (a trial that ended first)."""
        while self.pending:
            if self._line(self.timeout_s) is None:
                raise RuntimeError(f"the SMC estimator gave no answer in {self.timeout_s:.0f} s")
            self.pending.pop(0)
        self.results.clear()

    def close(self):
        if self.proc.poll() is None:
            try:
                self.drain()
            except RuntimeError:
                pass
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()


ENS_CODE = Path(os.environ.get("HOOK_ENS_CODE", "/home/rp/abhay_ws/sim_local/hook_ens/code"))
ENS_MODELS = Path(os.environ.get("HOOK_ENS_MODELS", "/home/rp/abhay_ws/sim_local/hook_ens/neural_fix/models"))
ENS_NAME = os.environ.get("HOOK_ENS_NAME", "hook_v7_sim2k_c3_d__aset_tf_p")
_ENS = None


def ens_load(models=ENS_MODELS, name=ENS_NAME):
    """The sim-trained set-transformer ensemble (hook_ens: pose-only members, trained on the sim map shifted by the
    label-free sim-to-real offset align_hook.json): [(model, checkpoint)]."""
    global _ENS
    if _ENS is None:
        import torch
        if str(ENS_CODE) not in sys.path:
            sys.path.insert(0, str(ENS_CODE))
        from experiments.estimator_bench.neural import nn as NN
        files = sorted(Path(models).glob(f"{name}_s*.pt"))
        if not files:
            raise RuntimeError(f"no ensemble members {name}_s*.pt in {models}")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _ENS = (NN, [NN.load(str(f), dev) for f in files], dev, [f.name for f in files])
    return _ENS


def estimate_ens(poses, bound, K=128, free_dims=(0, 1), tol_mm=TOL[0]):
    """The ensemble's estimate from contact poses (k, 7: mm, quaternion wxyz, in the frame the estimate is about):
    (g: the eyelet in that frame, x y z mm, rotation vector deg -- only free_dims moved, the rest 0: rotation stays the
    belief's, z set by the fixture, as the SMC's --est-axes xyz; P: the Gaussian mass of the ensemble's spread within
    tol_mm on each free axis, the gate's P(correct)). Up to K poses, spread evenly."""
    import torch
    NN, nets, dev, _ = ens_load()
    P = np.asarray(poses, float)
    sel = np.unique(np.linspace(0, len(P) - 1, min(K, len(P))).round().astype(int))
    Q = np.tile(np.eye(4), (len(sel), 1, 1))
    Q[:, :3, :3] = Rotation.from_quat(P[sel, 3:7], scalar_first=True).as_matrix()
    Q[:, :3, 3] = P[sel, :3]
    f = NN.lie(torch.tensor(Q, dtype=torch.float32, device=dev))
    mus, sig = [], []
    with torch.no_grad():
        for m, _ck in nets:
            out = m(((f - m.in_mean) / m.in_std)[None], torch.ones(1, len(sel), dtype=torch.bool, device=dev))[0]
            mus.append((out[:6] * m.out_std).cpu().numpy())
            sig.append((torch.exp(0.5 * out[6:].clamp(-10, 6)) * m.out_std).cpu().numpy())
    mus, sig = np.array(mus), np.array(sig)
    g = np.zeros(6)
    fd = list(free_dims)
    g[fd] = mus.mean(0)[fd]
    g[fd] = np.clip(g[fd], -np.broadcast_to(bound, 6)[fd], np.broadcast_to(bound, 6)[fd])
    spread = np.sqrt(mus.var(0) + (sig ** 2).mean(0))
    from math import erf, sqrt
    p = float(np.prod([erf(tol_mm / (sqrt(2.0) * max(spread[d], 1e-6))) for d in fd]))
    return g, p


def serve():
    """Requests on stdin, one JSON line each; answers on stdout, one each. Anything else printed goes to stderr."""
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    os.nice(19)
    try:
        import torch
        torch.set_num_threads(2)
        import rlest_estimate as R
        R.model()
        rng = np.random.default_rng(0)
        n_part = sorted({4096, int(os.environ.get("HOOK_EST_PARTICLES", 4096))})  # the run's particle count too
        for k in (3, 57, 300):  # warm-up: every shape the compiled kernels specialise on, before the robot needs it
            poses = np.c_[rng.normal(0, 3, (k, 3)) + [-20.0, 0.0, 0.0], np.tile([1.0, 0.0, 0.0, 0.0], (k, 1))]
            free = np.c_[rng.normal(0, 8, (4 * k, 3)) + [-20.0, 0.0, 0.0], np.tile([1.0, 0.0, 0.0, 0.0], (4 * k, 1))]
            for axes in ("6dof", "xyz"):
                for n_p in n_part:
                    estimate_local(poses, 5.0, k, 0.5, 4.0, n_p, axes)
                    estimate_local(poses, 5.0, k, 0.5, 4.0, n_p, axes, free=free)
        if os.environ.get("HOOK_EST_METHOD") == "ens":  # load the members now, not at the first estimate
            _, nets, _, names = ens_load()
            estimate_ens(np.c_[np.zeros((8, 3)), np.tile([1.0, 0, 0, 0], (8, 1))], np.full(6, 10.0))
        out.write(json.dumps({"ok": True, "device": torch.cuda.get_device_name(0),
                              "ens": _ENS[3] if _ENS is not None else None}) + "\n")
    except Exception as e:  # noqa: BLE001 -- reported to the client, which stops
        out.write(json.dumps({"ok": False, "error": repr(e)}) + "\n")
        return
    for line in sys.stdin:
        try:
            r = json.loads(line)
            if "plot" in r:
                try:  # a plot never costs the trial (2026-12-10: two runs replacing one live png raced)
                    draw_plot(r["plot"])
                except Exception as e:  # noqa: BLE001
                    print(f"estimate plot failed: {e!r}", file=sys.stderr, flush=True)
                out.write(json.dumps({"ok": True}) + "\n")
                continue
            t0, st = time.perf_counter(), {}
            if r.get("method") == "ens":
                g, p = estimate_ens(np.array(r["poses"]), np.array(r["bound"]))
                out.write(json.dumps({"ok": True, "g": np.asarray(g).tolist(), "p": p, "time_s": time.perf_counter() - t0,
                                      "free": 0}) + "\n")
                continue
            g, p = estimate_local(np.array(r["poses"]), np.array(r["bound"]), r["seed"], r["sigma"], r.get("robust"),
                                  r.get("particles", 4096), r.get("axes", "6dof"),
                                  None if r.get("free") is None else np.array(r["free"]).reshape(-1, 7),
                                  r.get("free_margin", 1.0), r.get("free_sigma"), r.get("free_max", 400), st,
                                  r.get("free_gaussian", True))
            out.write(json.dumps({"ok": True, "g": g.tolist(), "p": p, "time_s": time.perf_counter() - t0,
                                  "free": st.get("free", 0), "fit": st.get("fit"), "free_pen": st.get("free_pen"),
                                  "rival_dll": (None if st.get("rival_dll") is None or not np.isfinite(st["rival_dll"])
                                                else st["rival_dll"]), "rival_g": st.get("rival_g"),
                                  "best_dll": st.get("best_dll")})
                      + "\n")
        except Exception as e:  # noqa: BLE001
            out.write(json.dumps({"ok": False, "error": repr(e)}) + "\n")


def draw_plot(q):
    """The trial's estimates against the call (call 0 = the prior; sunrise-wrapper's pose_est_error_vs_call.png): the
    estimate's error per axis (the estimate in the true eyelet's frame: x, y, z mm, rotation vector deg), P(correct)
    and the error's size, written to q["path"] and q["latest"] (each replaced whole: a viewer reloads cleanly)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    E, P, acc, steps = np.array(q["err"]), q["p"], q["accepted"], q["steps"]
    x, bound = np.arange(len(E)), np.broadcast_to(q["bound"], 6)
    show_modes = q.get("hook_true") is not None
    if show_modes:
        fig = plt.figure(figsize=(23, 7))
        gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.15])
        ax = np.empty((2, 4), dtype=object)
        for r_ in range(2):
            for c_ in range(4):
                ax[r_, c_] = fig.add_subplot(gs[r_, c_], sharex=ax[0, 0] if (r_ or c_) else None)
        try:
            import hook_mode_graph as MGm
            global _MG
            if _MG is None:
                _MG = MGm.ModeGraph()
            mt, dt_ = _MG.classify(q["hook_true"])
            mb, db_ = _MG.classify(q["hook_bel"])
            _MG.draw(fig.add_subplot(gs[:, 4]), mt, mb, title="contact modes (sim-only mode graph)")
        except Exception as e:  # noqa: BLE001 -- the plot without it
            print(f"mode graph unavailable: {e!r}", file=sys.stderr)
    else:
        fig, ax = plt.subplots(2, 4, figsize=(18, 7), sharex=True)
    for i, name in enumerate(("x", "y", "z", "rx", "ry", "rz")):
        a = ax[i // 3, i % 3]
        a.plot(x, E[:, i], "-", color=f"C{i}", lw=1)
        a.scatter(x[1:], E[1:, i], s=28, color=[f"C{i}" if ok else "white" for ok in acc], edgecolors=f"C{i}", zorder=4)
        a.scatter([0], [E[0, i]], marker="*", s=140, color=f"C{i}", zorder=5)
        a.axhline(0, color="k", lw=0.5, ls=":")
        a.axvline(0.5, color="k", lw=0.6, ls=":", alpha=0.5)
        lim = max(bound[i] + 1.0, float(np.abs(E[:, i]).max()) * 1.15 + 0.5)
        a.set_ylim(-lim, lim)
        a.set_title(f"{name} error ({'mm' if i < 3 else 'deg'})")
        a.grid(True, alpha=0.4)
    a = ax[0, 3]
    a.plot(x[1:], P, "o-", color="C3")
    a.set_ylim(0, 1.05)
    a.set_title("P(correct), 5 mm / 5 deg")
    a.grid(True, alpha=0.4)
    a = ax[1, 3]
    a.plot(x, np.linalg.norm(E[:, :3], axis=1), "o-", color="k", label="|position| mm")
    a.plot(x, np.linalg.norm(E[:, 3:], axis=1), "s--", color="0.5", label="|rotation| deg")
    a.axvline(0.5, color="k", lw=0.6, ls=":", alpha=0.5)
    a.set_title("error size")
    a.legend(fontsize=8)
    a.grid(True, alpha=0.4)
    for a in ax[1]:
        a.set_xticks(x)
        a.set_xticklabels(["prior"] + [f"{c}\nstep {s}" for c, s in zip(x[1:], steps)], fontsize=7)
        a.set_xlabel("estimate (call 0 = the prior; hollow = not used: gate)")
    fig.suptitle(q["title"], fontsize=11, x=0.02, ha="left")
    t = None
    if q.get("latest"):
        try:
            t = json.loads(tally_path(q["latest"]).read_text())
        except (OSError, ValueError):
            t = None
    if t:  # the campaign's success tracker, top right
        rate = t.get("rate")
        fc = "#e8f5e9" if rate is not None and rate >= 0.8 else ("#fff8e1" if rate is not None and rate >= 0.5 else "#ffebee")
        fig.text(0.995, 0.995, "SUCCESS TRACKER\n" + "\n".join(tally_text(t)), ha="right", va="top", fontsize=10,
                 family="DejaVu Sans Mono", bbox=dict(boxstyle="round", fc=fc if rate is not None else "#f5f5f5", ec="0.4"))
        fig.tight_layout(rect=(0, 0, 1, 0.88))
    else:
        fig.tight_layout()
    for path in (q["path"], q.get("latest")):
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            tmp = f"{path}.tmp.png"
            fig.savefig(tmp, dpi=80)
            os.replace(tmp, path)
    plt.close(fig)


def renumber(log, offset, tag):
    """The log with run_episode's step numbers moved on by offset and the phase named."""
    if log is None:
        return None
    return lambda msg: log(re.sub(r"^step\s+(\d+)", lambda m: f"step {int(m.group(1)) + offset:3d} [{tag}]", msg))


def retrace(io, T_fh, targets, guard, wm, match=None, log=None, first=0, deadline=None, clock=time.time):
    """One chunk to each flange pose of targets in turn, the hook turning about its origin (action_path's motion):
    (end, records, chunks); end None when all ran."""
    recs, chunks = [], []
    T_hf = D.inv_tf(T_fh)
    for j, T_goal in enumerate(targets):
        if deadline is not None and clock() >= deadline:
            return "timeout", recs, chunks
        k = first + j
        T_bf, q = io.flange(), io.joints()
        rec = {"step": k, "T_bf": T_bf, "q": q, "w_hook": np.zeros(6), "wall": time.time()}
        recs.append(rec)
        H0, H1 = T_bf @ T_fh, T_goal @ T_fh
        path = np.array([D.interp_tf(H0, H1, u) @ T_hf for u in np.arange(1, D.N_WAYPOINTS + 1) / D.N_WAYPOINTS])
        try:
            smp = io.move_path(path if match is None else match.apply(path))
        except D.TableCollision as e:
            return f"skipped: {e}", recs, chunks
        except D.RobotFault as e:
            return f"robot fault: {e}", recs, chunks
        wh = D.hook_wrenches(smp, wm, T_fh)
        chunks.append({**smp, "w_hook": wh, "step": np.full(len(smp["t"]), k)})
        rec.update(n_samples=len(wh), chunk_s=float(np.ptp(smp["t"])) if len(wh) else 0.0)
        rec["peak_force"], rec["peak_torque"] = D.filtered_peaks(wh)
        w = D.tail_median(smp, wh)
        if w is not None:
            rec["w_hook"] = w
        if log:
            d = D.twist(io.flange() @ T_fh, H1)
            log(f"step {k:3d}  retrace {len(targets) - j - 1:3d} to go: off by {np.linalg.norm(d[:3]) * 1e3:.1f} mm, "
                f"{np.degrees(np.linalg.norm(d[3:])):.1f} deg  |F| {np.linalg.norm(rec['w_hook'][:3]):.2f} N")
        reason = guard.wrench(wh)
        if reason:
            return reason, recs, chunks
    return None, recs, chunks


def pose_err(T_est, T_true):
    """(mm, deg) between two eyelet poses."""
    e = D.inv_tf(T_est) @ T_true
    return float(np.linalg.norm(e[:3, 3]) * 1e3), float(np.degrees(Rotation.from_matrix(e[:3, :3]).magnitude()))


class Estimates:
    """The trial's estimates, all in the starting belief's frame from every contact so far. The SMC's prior box is
    centred cfg.center mm off the belief (its own frame T_c: the belief moved by it), its estimates g' there; each is
    recorded as g = g' + center in the belief's frame."""

    def __init__(self, est, cfg, T_bel0, T_fh, seed, log=None, live=None, T_true=None, plot=None):
        self.est, self.cfg, self.T_bel0, self.T_fh, self.seed = est, cfg, T_bel0, T_fh, int(seed)
        center = np.asarray(getattr(cfg, "center", np.zeros(3)), dtype=float)
        self.T_c, self.c6 = T_bel0 @ D.make_tf(np.eye(3), center * 1e-3), np.r_[center, 0.0, 0.0, 0.0]
        self.log, self.live, self.T_true = log, live, T_true
        self.done, self.last_k, self.T_bel, self.inflight, self.n_sub = [], -1, T_bel0, None, 0
        self.chunks = []  # every chunk of the phases before the running one
        self.plot = plot if T_true is not None else None  # (png path, latest png path, title): draw_plot after each
        self.errs = [self.err6(T_bel0)] if T_true is not None else []
        self.title = plot[2] if plot is not None else "trial"
        self.send_live()  # the viewer's estimator plot starts over with the prior

    def send_live(self):
        """The estimates so far to the live viewer (kuka_hook_live est rows), when there is a truth to plot against."""
        if self.live is None or not self.errs or not hasattr(self.live, "estimates"):
            return
        rows = [[0, 0, *self.errs[0], float("nan"), 1]] + [
            [i + 1, r["step"], *e, r["p"], float(r["used_as_belief"])] for i, (r, e) in enumerate(zip(self.done, self.errs[1:]))]
        self.live.estimates(self.title, rows)

    def err6(self, T_est):
        """The estimate in the true eyelet's frame: x, y, z mm, rotation vector deg (sunrise-wrapper's inv(T_true) T_est)."""
        e = D.inv_tf(self.T_true) @ T_est
        return np.r_[e[:3, 3] * 1e3, np.degrees(Rotation.from_matrix(e[:3, :3]).as_rotvec())]

    def now(self, step, chunks=(), block=False):
        """Called at a step: take a finished estimate (it becomes the belief unless refused), and start the next one
        from self.chunks + chunks if none is running and enough new contacts have come; block: wait for both.
        Returns the new belief, or None."""
        T_new = None
        if self.inflight is not None:
            got = self.est.take(wait=block)
            if got is not None:
                T_new = self._apply(got, step)
        if self.inflight is None:
            every = self.chunks + list(chunks)
            poses = contact_poses(every, self.T_c, self.T_fh, self.cfg.contact_n, self.cfg.rest_s)
            first = self.last_k < 0
            if len(poses) >= max(3, self.cfg.min_contacts) and (first or len(poses) - self.last_k >= self.cfg.new_contacts):
                used = thin(poses, self.cfg.max_samples)
                free = free_poses(every, self.T_c, self.T_fh, getattr(self.cfg, "free_n", 0.0))
                self.est.submit(used, self.cfg.bound, self.seed * 1000 + self.n_sub, free if len(free) else None)
                self.inflight, self.last_k, self.n_sub = (step, len(poses), len(used)), len(poses), self.n_sub + 1
                if block:
                    T_done = self._apply(self.est.take(wait=True), step)
                    T_new = T_new if T_done is None else T_done
            elif block and first and self.log:
                self.log(f"estimate: {len(poses)} contact samples (>= {self.cfg.contact_n:g} N): too few, the belief stays")
        return T_new

    def _apply(self, got, step):
        """A finished estimate (the one in flight, asked at its step): logged and plotted; the belief unless on the
        prior box's edge or under the gate. Returns the new belief or None."""
        (g, p, dt, n_free), (asked, k, used) = got, self.inflight
        self.inflight = None
        T_est = self.T_c @ D.pose_tf(g[:3], g[3:])
        axes = slice(0, 3) if self.cfg.axes == "xyz" else slice(0, 6)
        edge = bool(np.any(np.abs(g[axes]) >= 0.95 * np.broadcast_to(self.cfg.bound, 6)[axes]))
        ok = p >= self.cfg.gate and not edge  # on the prior box's edge: no pose inside the prior explains the contacts
        # FIT CHECK (--est-fit-min, --est-free-pen-max): the estimate must explain the contacts and the free space;
        # contacts with geometry outside the CAD (2026-12-09: the fixture beside the eyelet) give a confident wrong one
        ex = getattr(self.est, "last", None) or {}
        fit, fpen = ex.get("fit"), ex.get("free_pen")
        misfit = ((fit is not None and fit < getattr(self.cfg, "fit_min", 0.0))
                  or (fpen is not None and fpen > getattr(self.cfg, "free_pen_max", float("inf"))))
        ok = ok and not misfit
        # AMBIGUITY (--est-rival-min): another lane of the eyelet, a local optimum > RIVAL_MM away, explains the
        # contacts nearly as well (rival_stats; the 2026-12-09 misses: P 1.00 estimates 15-26 mm off)
        rival, rmin = ex.get("rival_dll"), getattr(self.cfg, "rival_min", None)
        ambiguous = bool(rmin is not None and rival is not None and rival < rmin)
        ok = ok and not ambiguous
        g = g + self.c6  # in the belief's frame (T_c is the belief moved by the box's centre)
        r = {"step": int(asked), "applied": int(step), "k": k, "used": used, "free": n_free, "g": np.round(g, 3).tolist(),
             "p": round(p, 3), "s": round(dt, 2), "used_as_belief": bool(ok), "on_edge": edge,
             "fit": None if fit is None else round(fit, 3), "free_pen": None if fpen is None else round(fpen, 2),
             "misfit": bool(misfit), "rival_dll": None if rival is None else round(float(rival), 2),
             "rival_g": ex.get("rival_g"), "ambiguous": ambiguous}
        if self.T_true is not None:
            r["err_mm"], r["err_deg"] = pose_err(T_est, self.T_true)
        self.done.append(r)
        if self.T_true is not None:
            self.errs.append(self.err6(T_est))
            self.send_live()
        if self.plot is not None:
            global LAST_PLOT
            modes = {}
            try:  # the hook now, in the true and in the (new) believed eyelet frame: the mode graph's true / believed
                T_h = self.io.flange() @ self.T_fh
                for key, Te in (("hook_true", self.T_true), ("hook_bel", T_est if ok else self.T_bel)):
                    H = D.inv_tf(Te) @ T_h
                    modes[key] = np.r_[H[:3, 3] * 1e3, Rotation.from_matrix(H[:3, :3]).as_rotvec(degrees=True)].tolist()
            except Exception:  # noqa: BLE001 -- no io (offline): no mode graph
                modes = {}
            LAST_PLOT = {**modes, "path": str(self.plot[0]), "latest": str(self.plot[1]), "title": self.plot[2],
                         "err": np.array(self.errs).tolist(), "p": [x["p"] for x in self.done],
                         "accepted": [x["used_as_belief"] for x in self.done], "steps": [x["step"] for x in self.done],
                         "bound": np.broadcast_to(self.cfg.bound, 6).tolist()}
            self.est.plot(LAST_PLOT)
        if self.log:
            self.log(f"estimate {len(self.done)} (contacts to step {asked}, taken at {step}): {k} contact samples, {used} "
                     f"used, {n_free} free-space; eyelet in bel {np.round(g[:3], 1)} mm {np.round(g[3:], 1)} deg, P(correct) {p:.2f} in {dt:.1f} s"
                     + ("" if fit is None else f", fit {fit:.2f}, free-space penalty {fpen:.1f}")
                     + ("" if rival is None else f", rival {rival:+.1f} (at y {(ex.get('rival_g') or [0, 0])[1]:+.1f})")
                     + " -> " + ("the new belief" if ok else "kept the belief (" + (f"AMBIGUOUS: another lane explains the "
                                                                                f"contacts within {rmin:g} log-lik"
                                                                                if ambiguous and not edge and not misfit else
                                                                                "on the prior box's edge: the contacts fit"
                                                                                " no pose inside it" if edge else
                                                                                "MISFIT: the contacts are not explained "
                                                                                "by the eyelet there (fit < "
                                                                                f"{getattr(self.cfg, 'fit_min', 0):g} or "
                                                                                "free-space penalty > "
                                                                                f"{getattr(self.cfg, 'free_pen_max', 0):g})"
                                                                                if misfit else
                                                                                f"gate {self.cfg.gate:g}") + ")")
                     + (f"; error {r['err_mm']:.1f} mm, {r['err_deg']:.1f} deg (the prior's %.1f mm, %.1f deg)"
                        % pose_err(self.T_bel0, self.T_true) if self.T_true is not None else ""))
        if not ok:
            return None
        self.T_bel = T_est
        if self.live is not None:
            self.live.belief(T_est)
        return T_est

    def settled(self):
        """The observation may stop (cfg.stop_n; 0: never): the last stop_n estimates off the box's edge all have
        P(correct) >= stop_p and agree within stop_mm on every position axis (the y15 robot run's estimates, replayed:
        9 / 14 trials stopped, all within 2.9 mm, a median 18 steps early; with 2 the wrong-side +18 mm of case 7
        would have stopped one)."""
        n = getattr(self.cfg, "stop_n", 0)
        if not n:
            return False
        L = [r for r in self.done if not r["on_edge"]][-n:]
        if (len(L) < n or any(r["p"] < self.cfg.stop_p for r in L) or not L[-1]["used_as_belief"]
                or L[-1]["k"] < self.cfg.stop_k):
            return False
        sr = getattr(self.cfg, "stop_rival", None)
        if sr is not None and L[-1].get("rival_dll") is not None and L[-1]["rival_dll"] < sr:
            return False  # another lane still explains the contacts nearly as well
        return bool(np.ptp(np.array([r["g"][:3] for r in L]), axis=0).max() <= self.cfg.stop_mm)

    def every(self, k0):
        """run_episode's update: re-estimate every cfg.every steps of the running phase (its steps numbered from k0)."""
        return lambda k, chunks: self.now(k0 + k, chunks) if k % self.cfg.every == 0 else None


def plot_paths(out_dir, name, title, cfg):
    """explore_episode's plot argument: the trial's record out_dir/estimates/NAME.png, and the live plot every run
    writes, cfg.live_plot (one file to keep open across experiments), titled with the run's folder."""
    return (Path(out_dir) / "estimates" / f"{name}.png", cfg.live_plot, f"{Path(out_dir).name}: {title}")


def reference_poses(pol):
    """The policy's reference assembly path: the hook's poses in the eyelet frame (T, 4, 4), metres."""
    R = Rotation.from_quat(pol.ref_quat, scalar_first=True).as_matrix()
    H = np.tile(np.eye(4), (len(R), 1, 1))
    H[:, :3, :3], H[:, :3, 3] = R, np.asarray(pol.ref_pos_mm) * 1e-3
    return H


def nearest_index(H_ref, H):
    """The reference waypoint nearest hook pose H (both in the eyelet frame): mm + deg (sunrise-wrapper's
    char_length_mm_per_deg 1)."""
    dp = np.linalg.norm(H_ref[:, :3, 3] - H[:3, 3], axis=1) * 1e3
    dr = np.degrees(Rotation.from_matrix(np.einsum("nji,jk->nik", H_ref[:, :3, :3], H[:3, :3])).magnitude())
    return int(np.argmin(dp ** 2 + dr ** 2))


def offset_pose(H, n):
    """Hook pose H moved by offset n (x, y, z mm along the eyelet's axes; rotation vector deg about the hook's origin,
    eyelet axes), as an action moves it."""
    return D.make_tf(Rotation.from_rotvec(np.deg2rad(n[3:])).as_matrix() @ H[:3, :3], H[:3, 3] + np.asarray(n[:3]) * 1e-3)


def observe(pol, io, T_fh, E, cfg, rng, guard, wm, match=None, log=None, budget=300, deadline=None, clock=time.time,
            k0=0):
    """The open-loop observation collection (module docstring, explore mode reference): sunrise-wrapper's hook
    exploration (complex_assembly_motion estimate_and_execute_ideal_trajectory, hook_v6.yaml; for the hook its
    partial-insertion spiral is skipped, the run starting along the path). Chunk after chunk: from the reference
    waypoint nearest the hook (in the latest estimate, E.T_bel) the next cfg.obs_chunk of the path, plus smooth noise
    (_apply_smooth_exploration_noise: N(0, cfg.traj_std) anchors every cfg.obs_anchor_wp waypoints, linear between,
    z only downward, scaled by max(0, 1 - progress / cfg.traj_decay) at the chunk's start and by the steps spent),
    run open loop: a move to every cfg.obs_sub_wp-th waypoint (split so no move exceeds cfg.obs_max_move mm / deg),
    each a quasi-static chunk; the estimates run in the background between moves and the rest of the chunk follows
    the newest. It ends at the path's end, after cfg.obs_chunks chunks, or on a guard, a refused path or a fault.
    (end, records, chunks), the records numbered from 0."""
    H_ref = reference_poses(pol)
    T, T_hf = len(H_ref), D.inv_tf(T_fh)
    i_thr = thread_index(pol, H_ref) if getattr(cfg, "mode_stop", False) else None
    step_wp = max(1, int(round(cfg.obs_chunk * T)))
    recs, chunks = [], []
    for c in range(cfg.obs_chunks):
        H_now = D.inv_tf(E.T_bel) @ io.flange() @ T_fh
        i0 = nearest_index(H_ref, H_now)
        if i0 >= T - 1:
            return "path end", recs, chunks
        i1 = min(i0 + step_wp, T - 1)
        wps = np.arange(i0, i1 + 1)
        hold = getattr(cfg, "obs_noise_hold", None)
        prog_scale = 1.0 if hold is not None else max(0.0, 1.0 - (i0 / (T - 1)) / cfg.traj_decay)
        if getattr(cfg, "traj_time_s", None) and getattr(cfg, "trial_t0", None) is not None:
            # sunrise-wrapper's noise_time_decay_zero_at_fraction: wall clock from the trial's start, zero at
            # traj_time_s (hook_v6: 2.0 x the 150 s trial limit = 300 s), across every observation pass
            tscale = max(0.0, 1.0 - (clock() - cfg.trial_t0) / cfg.traj_time_s)
        else:
            tscale = max(0.0, 1.0 - len(recs) / max(cfg.traj_time_zero * budget, 1e-9))
        scale = prog_scale * tscale
        n_anchors = max(2, int(len(wps) / cfg.obs_anchor_wp))
        A = rng.normal(size=(n_anchors, 6)) * cfg.traj_std * scale
        sweep = getattr(cfg, "obs_sweep_y", 0.0)
        if sweep and c == 0:  # a deterministic sweep across the prior's y range in place of y noise: the lanes alternate
            sgn = getattr(cfg, "sweep_sign", 1.0)  # +-sweep (the phase flips on a re-observation), so every pass
            A[:, 1] = sgn * sweep * scale * np.where(np.arange(n_anchors) % 2 == 0, 1.0, -1.0)  # crosses the true y
        t, ta = np.linspace(0.0, 1.0, len(wps)), np.linspace(0.0, 1.0, n_anchors)
        noise = np.stack([np.interp(t, ta, A[:, d]) for d in range(6)], axis=1)
        noise[:, 2] = -np.abs(noise[:, 2])
        if hold is not None:
            # --obs-noise-hold P: full noise up to path progress P, then a linear fade per waypoint to zero at the
            # path's end (the seat), in place of --explore-traj-decay's zero from progress 0.6 held per chunk, which
            # left the second chunk, by the eyelet where the contacts are, noiseless (2026-12-09)
            prog = wps / (T - 1)
            noise *= np.clip((1.0 - prog) / max(1.0 - hold, 1e-9), 0.0, 1.0)[:, None]
        if log:
            log(f"observe: chunk {c}, reference waypoints {i0}-{i1} of {T - 1} (progress {i0 / (T - 1):.2f}), noise x{scale:.2f}"
                + (f", streamed at {cfg.obs_speed:g} mm/s" if getattr(cfg, "obs_speed", None) else ""))
        if getattr(cfg, "obs_speed", None):  # CONTINUOUS: segments of the noisy path, each one streamed move
            Hn = [offset_pose(H_ref[w_], noise[j_]) for j_, w_ in enumerate(wps)]
            ends = path_moves(np.array([h6_of(H) for H in Hn]), cfg.obs_seg)
            j0 = 0
            for j1 in ends:
                k = k0 + len(recs)
                if len(recs) >= budget:
                    return "max steps", recs, chunks
                if deadline is not None and clock() >= deadline:
                    return "timeout", recs, chunks
                T_bf, q = io.flange(), io.joints()
                rec = {"step": k, "T_bf": T_bf, "q": q, "w_hook": np.zeros(6), "wall": time.time(), "T_base_bel": E.T_bel}
                recs.append(rec)
                reason = guard.joints(q)
                if reason:
                    return reason, recs, chunks
                quiet = getattr(cfg, "quiet_accepted", False) and accepted(E)  # no noise once a belief is accepted
                goals = [E.T_bel @ (H_ref[wps[i]] if quiet else Hn[i]) @ T_hf for i in range(j0 + 1, j1 + 1)]
                j0 = j1
                try:
                    smp = stream_segment(io, goals, cfg.obs_speed, cfg.obs_speed_deg, match, "observe")
                except D.TableCollision as e:
                    return f"refused: {e}", recs, chunks
                except D.RobotFault as e:
                    return f"robot fault: {e}", recs, chunks
                wh = record_samples(io, smp, wm, T_fh, k, rec, chunks)
                if log:
                    p, r_ = D.pose_mm_deg(D.inv_tf(E.T_bel) @ io.flange() @ T_fh)
                    log(f"step {k:3d} [observe] hook in bel {np.round(p, 1)} mm {np.round(r_, 1)} deg  |F| max "
                        f"{rec['peak_force']:.2f} N  waypoints to {wps[j1]} ({len(goals)} poses, {rec['chunk_s']:.2f} s)")
                reason = guard.wrench(wh)
                if reason:
                    return reason, recs, chunks
                E.now(k, chunks)
                mode = mode_check(pol, io, T_fh, E, cfg, H_ref, i_thr, rec["w_hook"]) if i_thr is not None else None
                if mode:
                    if log:
                        log(f"observe: on the accepted belief the hook has {mode}: the observation ends")
                    return mode, recs, chunks
                if E.settled():
                    if log:
                        log("observe: the estimate has settled: the observation ends")
                    return "settled", recs, chunks
            if i1 >= T - 1:
                return "path end", recs, chunks
            continue
        for j in list(range(cfg.obs_sub_wp - 1, len(wps), cfg.obs_sub_wp)) + ([len(wps) - 1] if (len(wps) - 1) % cfg.obs_sub_wp != cfg.obs_sub_wp - 1 else []):
            quiet = getattr(cfg, "quiet_accepted", False) and accepted(E)  # no noise once a belief is accepted
            H_goal = H_ref[wps[j]] if quiet else offset_pose(H_ref[wps[j]], noise[j])
            T_goal = E.T_bel @ H_goal @ T_hf
            H0 = io.flange() @ T_fh
            d = D.twist(H0, T_goal @ T_fh)
            parts = max(1, int(np.ceil(max(np.linalg.norm(d[:3]) * 1e3, np.degrees(np.linalg.norm(d[3:]))) / cfg.obs_max_move)))
            for m in range(1, parts + 1):
                k = k0 + len(recs)  # step numbers go on from k0 (a re-observation)
                if len(recs) >= budget:
                    return "max steps", recs, chunks
                if deadline is not None and clock() >= deadline:
                    return "timeout", recs, chunks
                T_bf, q = io.flange(), io.joints()
                rec = {"step": k, "T_bf": T_bf, "q": q, "w_hook": np.zeros(6), "wall": time.time(), "T_base_bel": E.T_bel}
                recs.append(rec)
                reason = guard.joints(q)
                if reason:
                    return reason, recs, chunks
                H1 = D.interp_tf(H0, T_goal @ T_fh, m / parts)
                Hs = T_bf @ T_fh
                path = np.array([D.interp_tf(Hs, H1, u) @ T_hf for u in np.arange(1, D.N_WAYPOINTS + 1) / D.N_WAYPOINTS])
                try:
                    smp = io.move_path(path if match is None else match.apply(path))
                except D.TableCollision as e:
                    return f"refused: {e}", recs, chunks
                except D.RobotFault as e:
                    return f"robot fault: {e}", recs, chunks
                wh = D.hook_wrenches(smp, wm, T_fh)
                chunks.append({**smp, "w_hook": wh, "step": np.full(len(smp["t"]), k)})
                rec.update(n_samples=len(wh), chunk_s=float(np.ptp(smp["t"])) if len(wh) else 0.0)
                rec["peak_force"], rec["peak_torque"] = D.filtered_peaks(wh)
                w = D.tail_median(smp, wh)
                if w is not None:
                    rec["w_hook"] = w
                if log:
                    p, r = D.pose_mm_deg(D.inv_tf(E.T_bel) @ io.flange() @ T_fh)
                    log(f"step {k:3d} [observe] hook in bel {np.round(p, 1)} mm {np.round(r, 1)} deg  |F| "
                        f"{np.linalg.norm(rec['w_hook'][:3]):.2f} N  waypoint {wps[j]} offset {np.round(noise[j], 1)}")
                reason = guard.wrench(wh)
                if reason:
                    return reason, recs, chunks
                E.now(k, chunks)  # take a finished estimate, start the next: the rest follows the newest belief
                mode = mode_check(pol, io, T_fh, E, cfg, H_ref, i_thr, rec["w_hook"]) if i_thr is not None else None
                if mode:
                    if log:
                        log(f"observe: on the accepted belief the hook has {mode}: the observation ends")
                    return mode, recs, chunks
                if E.settled():
                    if log:
                        log(f"observe: the estimate has settled (the last {cfg.stop_n} agree within {cfg.stop_mm:g} mm, "
                            f"P >= {cfg.stop_p:g}): the observation ends")
                    return "settled", recs, chunks
        if i1 >= T - 1:
            return "path end", recs, chunks
    return "max chunks", recs, chunks


def apply_timing(io, cfg):
    """--chunk-s / --settle-s on the IO (FriIO: chunk_s, settle_s; NewtonIO / SimIO: their tick counts)."""
    for key in ("chunk_s", "settle_s"):
        v = getattr(cfg, key, None)
        if v is None:
            continue
        if hasattr(io, key):
            setattr(io, key, float(v))
        ticks = key.replace("_s", "_ticks")
        if hasattr(io, ticks):
            setattr(io, ticks, max(0, round(float(v) / D.SAMPLE_DT)))


def h6_of(H):
    """A hook pose as (x, y, z mm, rotation vector deg)."""
    return np.r_[H[:3, 3] * 1e3, np.degrees(Rotation.from_matrix(H[:3, :3]).as_rotvec())]


def stream_segment(io, goals, mm_s, deg_s, match=None, label="segment"):
    """Flange poses streamed in one continuous, guarded move (io.follow_poses) at mm_s / deg_s; the samples."""
    goals = np.array(goals)
    return io.follow_poses(list(goals if match is None else match.apply(goals)), mm_s, deg_s, label)


def record_samples(io, smp, wm, T_fh, k, rec, chunks):
    """The step's samples as a chunk (hook wrenches) and its record's wrench fields."""
    wh = D.hook_wrenches(smp, wm, T_fh)
    chunks.append({**smp, "w_hook": wh, "step": np.full(len(smp["t"]), k)})
    rec.update(n_samples=len(wh), chunk_s=float(np.ptp(smp["t"])) if len(wh) else 0.0)
    rec["peak_force"], rec["peak_torque"] = D.filtered_peaks(wh)
    w = D.tail_median(smp, wh)
    if w is not None:
        rec["w_hook"] = w
    return wh


def thread_index(pol, H_ref):
    """The first reference waypoint at which the hook is threaded (linking > 0.5 in the eyelet frame)."""
    links = np.array([pol.judge(H)[3] for H in H_ref])
    idx = np.flatnonzero(links > 0.5)
    return int(idx[0]) if len(idx) else len(H_ref) - 1


def mode_check(pol, io, T_fh, E, cfg, H_ref, i_thr, w_hook):
    """--obs-mode-stop: "threaded" or "missed threading" on an accepted belief (None otherwise): the hook's linking
    number in the belief, its nearest reference waypoint, and contact (|F| >= the contact threshold)."""
    if not getattr(cfg, "mode_stop", False) or not any(e["used_as_belief"] for e in E.done):
        return None
    H = D.inv_tf(E.T_bel) @ io.flange() @ T_fh
    link = pol.judge(H)[3]
    if link > 0.5:
        return "threaded"
    if nearest_index(H_ref, H) > i_thr + 10 and np.linalg.norm(np.asarray(w_hook)[:3]) >= cfg.contact_n:
        return "missed threading"
    return None


def accepted(E):
    return any(e["used_as_belief"] for e in E.done)


def recover(io, T_fh, E, cfg, guard, wm, match=None, log=None, k0=0):
    """Out of a missed mode: the goal-field disassembly plan from the hook's pose in the belief (the CAD's
    maximum-clearance route out to the exit pose, escaping the contact first), streamed at cfg.recover_speed; one
    step. (end or None, records, chunks)."""
    planner = field_planner(cfg, log)
    T_hf = D.inv_tf(T_fh)
    H = D.inv_tf(E.T_bel) @ io.flange() @ T_fh
    r = planner.plan(h6_of(H))
    if not r.get("ok") or "dense" not in r:
        return f"recover: no plan ({r.get('why')})", [], []
    dense = np.asarray(r["dense"], dtype=float)
    goals = [E.T_bel @ D.pose_tf(p[:3], p[3:]) @ T_hf for p in dense[1::2]]
    goals.append(E.T_bel @ D.pose_tf(dense[-1, :3], dense[-1, 3:]) @ T_hf)
    if log:
        log(f"recover: retracting out of the missed mode along the goal-field plan ({r.get('how', 'field')}, "
            f">= {r.get('min_mm', float('nan')):.2f} mm clear, {len(dense)} poses) at {cfg.recover_speed:g} mm/s")
    T_bf, q = io.flange(), io.joints()
    rec = {"step": k0, "T_bf": T_bf, "q": q, "w_hook": np.zeros(6), "wall": time.time(), "T_base_bel": E.T_bel}
    chunks = []
    try:
        smp = stream_segment(io, goals, cfg.recover_speed, 2.0 * cfg.recover_speed, match, "recover")
    except D.TableCollision as e:
        return f"refused: {e}", [rec], chunks
    except D.RobotFault as e:
        return f"robot fault: {e}", [rec], chunks
    wh = record_samples(io, smp, wm, T_fh, k0, rec, chunks)
    return guard.wrench(wh) or None, [rec], chunks


_FIELD_PLANNER = None


def field_planner(cfg, log=None):
    """The goal-field planner client (hook_disassembly_planner.Client, a mujoco_env subprocess): the campaign's
    reset planner when it has one (cfg.planner), else one started here once."""
    global _FIELD_PLANNER
    if getattr(cfg, "planner", None) is not None:
        return cfg.planner
    if _FIELD_PLANNER is None:
        import hook_disassembly_planner as HP
        _FIELD_PLANNER = HP.Client(log or print)
    return _FIELD_PLANNER


def path_moves(dense, step):
    """Indices into a dense pose path (n x 6: mm, deg) about `step` mm + deg of arc apart, the last always kept."""
    d = np.diff(dense, axis=0)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(d[:, :3], axis=1) + np.linalg.norm(d[:, 3:], axis=1))]
    idx = sorted(set(np.searchsorted(s, np.arange(step, s[-1], step)).tolist()) | {len(dense) - 1})
    return [i for i in idx if i > 0]


def assemble_field(io, T_fh, E, cfg, guard, wm, match=None, log=None, budget=300, deadline=None, clock=time.time,
                   k0=0):
    """--assembler field: the MODEL-BASED assembly in place of the policy. The goal-field planner
    (hook_disassembly_planner.plan_assemble: the CAD's maximum-clearance route, 1.84 mm at the gate, then the 3 mm lift
    into the crook) plans from the hook's pose in the latest belief (E.T_bel) to the seat; the plan is run in that
    belief, a move every cfg.field_move mm + deg along it (each a quasi-static chunk, split as the observation's moves
    are), the wrench guard after each, the estimates going on in the background (E.now). It REPLANS from where the hook
    is when the belief has moved by cfg.field_replan (mm, deg) since the plan, or the hook has stalled (its pose more
    than cfg.field_stall_mm from the move's target: contact the belief did not predict), after waiting for the
    estimate with that contact. At the plan's end the trial declares done (the pull test judges). (end, records,
    chunks), the records numbered from k0."""
    planner = field_planner(cfg, log)
    T_hf = D.inv_tf(T_fh)
    recs, chunks, plans = [], [], 0
    while True:
        T_bel = E.T_bel
        H = D.inv_tf(T_bel) @ io.flange() @ T_fh
        h6 = np.r_[H[:3, 3] * 1e3, np.degrees(Rotation.from_matrix(H[:3, :3]).as_rotvec())]
        if plans >= cfg.field_max_plans:
            return f"field: {plans} plans without reaching the seat", recs, chunks
        r = planner.plan_assemble(h6)
        plans += 1
        if not r.get("ok") or "dense" not in r:
            return f"field: no assembly plan ({r.get('why')})", recs, chunks
        dense = np.asarray(r["dense"], dtype=float)
        if log:
            log(f"field: plan {plans} from {np.round(h6, 1)} (mm, deg; belief): {r.get('how')}, {r.get('segments')} "
                f"segment(s), >= {r.get('min_mm', float('nan')):.2f} mm clear of the CAD, {len(dense)} poses "
                f"({r.get('ms', 0):.0f} ms)")
        replan = None
        cont = getattr(cfg, "field_speed", None)
        jprev = 0
        for j in path_moves(dense, cfg.field_seg if cont else cfg.field_move):
            H_goal = D.pose_tf(dense[j, :3], dense[j, 3:])
            T_goal = T_bel @ H_goal @ T_hf
            if cont:  # one streamed move through the plan's poses to j
                k = k0 + len(recs)
                if len(recs) >= budget:
                    return "max steps", recs, chunks
                if deadline is not None and clock() >= deadline:
                    return "timeout", recs, chunks
                T_bf, q = io.flange(), io.joints()
                rec = {"step": k, "T_bf": T_bf, "q": q, "w_hook": np.zeros(6), "wall": time.time(), "T_base_bel": E.T_bel}
                recs.append(rec)
                reason = guard.joints(q)
                if reason:
                    return reason, recs, chunks
                goals = [T_bel @ D.pose_tf(dense[i, :3], dense[i, 3:]) @ T_hf for i in range(jprev + 1, j + 1, 2)]
                if not len(goals) or not np.allclose(goals[-1], T_goal):
                    goals.append(T_goal)
                jprev = j
                try:
                    smp = stream_segment(io, goals, cont, 2.0 * cont, match, "field")
                except D.TableCollision as e:
                    return f"refused: {e}", recs, chunks
                except D.RobotFault as e:
                    return f"robot fault: {e}", recs, chunks
                wh = record_samples(io, smp, wm, T_fh, k, rec, chunks)
                reason = guard.wrench(wh)
                if reason:
                    return reason, recs, chunks
                E.now(k, chunks)
                parts = 0
            else:
                parts = None
            H0 = io.flange() @ T_fh
            d = D.twist(H0, T_goal @ T_fh)
            if parts is None:
                parts = max(1, int(np.ceil(max(np.linalg.norm(d[:3]) * 1e3, np.degrees(np.linalg.norm(d[3:]))) / cfg.obs_max_move)))
            for m in range(1, parts + 1):
                k = k0 + len(recs)
                if len(recs) >= budget:
                    return "max steps", recs, chunks
                if deadline is not None and clock() >= deadline:
                    return "timeout", recs, chunks
                T_bf, q = io.flange(), io.joints()
                rec = {"step": k, "T_bf": T_bf, "q": q, "w_hook": np.zeros(6), "wall": time.time(), "T_base_bel": E.T_bel}
                recs.append(rec)
                reason = guard.joints(q)
                if reason:
                    return reason, recs, chunks
                H1 = D.interp_tf(H0, T_goal @ T_fh, m / parts)
                Hs = T_bf @ T_fh
                path = np.array([D.interp_tf(Hs, H1, u) @ T_hf for u in np.arange(1, D.N_WAYPOINTS + 1) / D.N_WAYPOINTS])
                try:
                    smp = io.move_path(path if match is None else match.apply(path))
                except D.TableCollision as e:
                    return f"refused: {e}", recs, chunks
                except D.RobotFault as e:
                    return f"robot fault: {e}", recs, chunks
                wh = D.hook_wrenches(smp, wm, T_fh)
                chunks.append({**smp, "w_hook": wh, "step": np.full(len(smp["t"]), k)})
                rec.update(n_samples=len(wh), chunk_s=float(np.ptp(smp["t"])) if len(wh) else 0.0)
                rec["peak_force"], rec["peak_torque"] = D.filtered_peaks(wh)
                w = D.tail_median(smp, wh)
                if w is not None:
                    rec["w_hook"] = w
                reason = guard.wrench(wh)
                if reason:
                    return reason, recs, chunks
                E.now(k, chunks)
            # after the move: stalled (contact the belief did not predict) or the belief moved -> replan
            gap = np.linalg.norm((io.flange() @ T_fh)[:3, 3] - (T_goal @ T_fh)[:3, 3]) * 1e3
            if log:
                p, rv = D.pose_mm_deg(D.inv_tf(E.T_bel) @ io.flange() @ T_fh)
                log(f"step {k0 + len(recs) - 1:3d} [field] pose {j}/{len(dense) - 1}: hook in bel {np.round(p, 1)} mm "
                    f"{np.round(rv, 1)} deg, {gap:.1f} mm from the target, |F| {np.linalg.norm(recs[-1]['w_hook'][:3]):.2f} N")
            if gap > cfg.field_stall_mm and j < len(dense) - 1:
                E.now(k0 + len(recs), chunks, block=True)  # the estimate with this contact before replanning
                replan = f"stalled {gap:.1f} mm short of the plan"
                break
            moved = D.inv_tf(T_bel) @ E.T_bel
            dm, dg = np.linalg.norm(moved[:3, 3]) * 1e3, np.degrees(Rotation.from_matrix(moved[:3, :3]).magnitude())
            if (dm > cfg.field_replan[0] or dg > cfg.field_replan[1]) and j < len(dense) - 1:
                replan = f"the belief moved {dm:.1f} mm, {dg:.1f} deg"
                break
        if replan is None:
            if log:
                log(f"field: the plan's end (the seat in the belief) reached after {plans} plan(s): declared done")
            return "declared done", recs, chunks
        if log:
            log(f"field: replanning ({replan})")


def simplify_path(Ts, T_fh, tol=(2.0, 3.0), most=(15.0, 12.0)):
    """Indices of flange poses Ts (a path, in order) to keep, the first and last always: from each kept pose the
    farthest later one whose straight move (retrace's: the hook's origin on a line, its rotation slerped) passes every
    pose skipped within tol (mm, deg) and is at most `most` (mm, deg) long. The retrace replays the observed path, which
    the hook has been along, one chunk per kept pose (2026-11-04 y15 run: 38-61 chunks, ~50 s a trial; 2 mm / 15 mm:
    13-29)."""
    H = np.array([T @ T_fh for T in Ts])
    p, R = H[:, :3, 3] * 1e3, Rotation.from_matrix(H[:, :3, :3])
    keep, i, n = [0], 0, len(H)
    while i < n - 1:
        best = i + 1
        for j in range(i + 2, n):
            rv = (R[j] * R[i].inv()).as_rotvec()
            if np.linalg.norm(p[j] - p[i]) > most[0] or np.degrees(np.linalg.norm(rv)) > most[1]:
                break
            d = p[j] - p[i]
            m = np.arange(i + 1, j)
            u = np.clip((p[m] - p[i]) @ d / max(float(d @ d), 1e-9), 0.0, 1.0)
            off = np.linalg.norm(p[m] - (p[i] + u[:, None] * d), axis=1)
            turn = np.degrees((Rotation.from_rotvec(u[:, None] * rv) * R[i] * R[m].inv()).magnitude())
            if off.max() > tol[0] or turn.max() > tol[1]:
                break
            best = j
        keep.append(best)
        i = best
    return keep


def explore_episode(pol, io, T_fh, T_base_bel, wm, guard, max_steps, first_samples, est, cfg, seed, log=None,
                    table=None, match=None, live=None, T_true=None, plot=None, clock=time.time):
    """The protocol (module docstring) in place of run_episode, max_steps for all its phases: (end, steps, chunks,
    info). steps and chunks are numbered through the phases and each step carries its "phase" and belief
    ("T_base_bel"); info has the estimates (in the starting belief's frame, with their errors when T_true is given)
    and where each phase began."""
    rng = np.random.default_rng([int(seed), 99])
    deadline = None if cfg.trial_s is None else clock() + cfg.trial_s  # every phase stops at the trial's time limit
    cfg.trial_t0 = clock()  # the exploration noise's wall-clock decay (--explore-traj-time-s) counts from here
    info = {"explore_steps": cfg.explore_steps, "explore_mode": cfg.explore_mode}
    E = Estimates(est, cfg, T_base_bel, T_fh, seed, log, live, T_true, plot)
    E.io = io  # the hook's current pose for the plot's mode graph

    def stamp(recs, phase, T_bel):
        for r in recs:
            r["phase"] = phase
            r.setdefault("T_base_bel", T_bel)
            r.setdefault("x", np.full(len(pol.mean), np.nan))
            r.setdefault("action", np.zeros(7))
        return recs

    def finish(end, steps, chunks):
        est.drain()  # an estimate still running belongs to no step now
        info["est_list"] = E.done
        if T_true is not None:
            info["prior_err_mm"], info["prior_err_deg"] = pose_err(T_base_bel, T_true)
            info["est_err_mm"], info["est_err_deg"] = pose_err(steps[-1]["T_base_bel"] if steps else T_base_bel, T_true)
        return end, steps, chunks, info

    pass0 = 0  # where the last observation pass began: the retraces replay only that pass (2026-12-09: replaying every
    # step, the earlier passes' retraces included, sent the hook back out along the old passes, 202 chunks for 259 steps)
    if cfg.explore_mode == "reference":  # open loop along the reference path, no policy
        end, steps, chunks = observe(pol, io, T_fh, E, cfg, rng, guard, wm, match, log, min(cfg.explore_steps, max_steps),
                                     deadline, clock)
        ex = None
        retries = 0
        # RE-OBSERVE (--obs-retries): an observation that ends without an accepted estimate leaves the policy to
        # assemble in the prior, a sure miss at a 15 mm offset; instead go back to the start and observe again, the
        # y sweep in the other phase, while steps and time remain
        while (retries < getattr(cfg, "obs_retries", 0) and end in ("path end", "max steps", "max chunks")
               and len(steps) < max_steps - 20):
            E.chunks = list(chunks)
            E.now(len(steps), block=True)
            if any(e["used_as_belief"] for e in E.done):
                break
            retries += 1
            if log:
                log(f"observe: no accepted estimate after {len(steps)} steps: back to the start and observing again, "
                    f"the y sweep in the other phase (re-observation {retries} / {cfg.obs_retries})")
            back = [r["T_bf"] for r in steps[pass0:][::-1] if "n_samples" in r]
            if back and getattr(cfg, "retrace_tol", None) is not None:
                seq = [io.flange()] + back
                back = [seq[i] for i in simplify_path(seq, T_fh, cfg.retrace_tol, cfg.retrace_most)[1:]]
            rend, rrecs, rch = retrace(io, T_fh, back, guard, wm, match, log, len(steps), deadline, clock)
            steps += stamp(rrecs, 1, E.T_bel)
            chunks += rch
            if rend is not None:
                end = rend
                break
            cfg.sweep_sign = -getattr(cfg, "sweep_sign", 1.0)
            n0 = pass0 = len(steps)
            E.chunks = list(chunks)  # the estimates keep every contact so far (explore, retrace) plus the new ones
            budget = min(cfg.explore_steps, max_steps - n0 - 10)  # each pass its own exploration budget
            if budget < 5:
                break
            oend, orecs, och = observe(pol, io, T_fh, E, cfg, rng, guard, wm, match, log, budget, deadline, clock,
                                       k0=n0)
            steps += stamp(orecs, 0, E.T_bel)
            chunks += och
            end = oend
        cfg.sweep_sign = 1.0
        info["reobserved"] = retries
    else:
        ex = Exploring(pol, rng, cfg, max_steps)
        end, steps, chunks = D.run_episode(ex, io, T_fh, T_base_bel, wm, guard, min(cfg.explore_steps, max_steps),
                                           first_samples, None, renumber(log, 0, "explore"), table, match,
                                           E.every(0) if cfg.est_explore else None, deadline, clock)
    steps = stamp(steps, 0, T_base_bel)
    n_ex = sum("n_samples" in s for s in steps)
    leashed = ex is not None and ex.leashed is not None
    info["explore_end"] = end if not leashed else f"leash: {ex.leashed:.0f} mm off the reference path"
    if end.startswith("robot fault") or end in ("operator abort", "timeout"):  # nothing more to do
        return finish(end, steps, chunks)
    if end == "declared done" and not leashed and cfg.declare_ends:
        if any(e["used_as_belief"] for e in E.done):
            if log:
                log(f"the policy declared after {n_ex} exploring steps: the trial ends there")
            return finish(end, steps, chunks)
        if log:  # a declaration in the belief it started with ends nothing but the exploration
            log(f"the policy declared after {n_ex} exploring steps with no estimate taken yet: the exploration ends")
    if log and end != "max steps":
        log(f"exploration ended after {n_ex} steps: {info['explore_end']}")
    E.chunks = list(chunks)
    E.now(len(steps), block=True)  # the one before the retrace waits: the assembly starts in its belief
    fb = getattr(cfg, "fallback_p", None)
    if fb is not None and not any(e["used_as_belief"] for e in E.done):
        cand = [e for e in E.done if not e["on_edge"] and not e.get("misfit") and not e.get("ambiguous")
                and e["p"] >= fb]
        if cand:
            e = cand[-1]
            E.T_bel = E.T_bel0 @ D.pose_tf(np.asarray(e["g"][:3]), np.asarray(e["g"][3:]))
            e["used_as_belief"], e["fallback"] = True, True
            info["fallback_estimate"] = int(E.done.index(e)) + 1
            if E.live is not None:
                E.live.belief(E.T_bel)
            if log:
                log(f"FALLBACK: no estimate passed the gate; assembling in estimate {info['fallback_estimate']} "
                    f"(P {e['p']:.2f} >= {fb:g}, not ambiguous)" + (f"; its error {e['err_mm']:.1f} mm" if "err_mm" in e else ""))
    T_bel = E.T_bel  # the last estimate taken (the starting belief while there is none)
    info["retrace_from"] = len(steps)
    targets = [s["T_bf"] for s in steps[pass0:][::-1] if "n_samples" in s]  # the last pass's steps' starts, last first
    mode_end = end in ("threaded", "missed threading")  # --obs-mode-stop: no retrace (threaded: assemble from here;
    if mode_end:                                          # missed: the planned retract below)
        targets = []
        if log:
            log(f"retrace skipped: the observation ended {end}")
    if getattr(cfg, "no_retrace", False):  # --no-retrace: the policy assembles from where the exploration left the hook
        targets = []
        if log:
            log("retrace skipped (--no-retrace): the policy assembles from here, in the new belief")
    if targets and getattr(cfg, "retrace_tol", None) is not None:
        seq = [io.flange()] + targets
        targets = [seq[i] for i in simplify_path(seq, T_fh, cfg.retrace_tol, cfg.retrace_most)[1:]]
        if log:
            log(f"retrace: {len(targets)} chunks for the {len(seq) - 1} steps (within {cfg.retrace_tol[0]:g} mm / "
                f"{cfg.retrace_tol[1]:g} deg of the path, <= {cfg.retrace_most[0]:g} mm / {cfg.retrace_most[1]:g} deg each)")
    info["retrace_chunks"] = len(targets)
    end, recs, rchunks = retrace(io, T_fh, targets, guard, wm, match, log, len(steps), deadline, clock)
    steps += stamp(recs, 1, T_bel)
    chunks += rchunks
    E.chunks += rchunks
    if end is not None:
        return finish(end, steps, chunks)
    if end == "missed threading" and getattr(cfg, "assembler", "policy") == "policy":  # retract out of the mode
        rend, rrecs, rch = recover(io, T_fh, E, cfg, guard, wm, match, log, len(steps))
        steps += stamp(rrecs, 1, E.T_bel)
        chunks += rch
        E.chunks += rch
        info["recovered"] = True
        if rend is not None:
            return finish(rend, steps, chunks)
    if (getattr(cfg, "reapproach", False) and not getattr(cfg, "no_retrace", False) and not mode_end and steps
            and not np.allclose(T_bel, T_base_bel)):  # without the retrace a straight move back could cross the eyelet
        # RE-APPROACH: the retrace ends at the trial's start pose in the STARTING belief; in the estimated belief that
        # pose is off by the correction (15 mm in y at the paper's bound), a start the policy never saw (2026-12-09:
        # y 20 mm, the policy flailed out of its training states). Move to the same start pose in the new belief first.
        H0 = D.inv_tf(T_base_bel) @ steps[0]["T_bf"] @ T_fh  # the hook's start pose in the starting belief
        T_new = T_bel @ H0 @ D.inv_tf(T_fh)
        d = D.twist(io.flange() @ T_fh, T_new @ T_fh)
        if log:
            log(f"re-approach: the start pose in the new belief, {np.linalg.norm(d[:3]) * 1e3:.1f} mm, "
                f"{np.degrees(np.linalg.norm(d[3:])):.1f} deg away")
        try:
            io.move_to(T_new)
        except D.RobotFault as e:
            return finish(f"robot fault: re-approach: {e}", steps, chunks)
        info["reapproach_mm"] = float(np.linalg.norm(d[:3]) * 1e3)
    info["assemble_from"] = n0 = len(steps)
    if n0 >= max_steps:
        return finish("max steps", steps, chunks)
    last = rchunks[-1] if rchunks else (chunks[-1] if chunks else None)  # the latest samples: the policy's first obs
    first = {k: v for k, v in last.items() if k in ("t", "T", "raw")} if last is not None else first_samples
    if getattr(cfg, "assembler", "policy") == "field":  # the model-based assembly (assemble_field), numbered from n0
        E.chunks = list(chunks)
        end, recs, achunks = assemble_field(io, T_fh, E, cfg, guard, wm, match, log, max_steps - n0, deadline, clock,
                                            k0=n0)
        info["field"] = True
        return finish(end, steps + stamp(recs, 2, T_bel), chunks + achunks)
    end, recs, achunks = D.run_episode(pol, io, T_fh, T_bel, wm, guard, max_steps - n0, first, None,
                                       renumber(log, n0, "assemble"), table, match, E.every(n0), deadline, clock)
    for r in recs:
        r["step"] += n0
    for c in achunks:
        c["step"] = c["step"] + n0
    return finish(end, steps + stamp(recs, 2, T_bel), chunks + achunks)


def add_args(p, contact_n, sigma, robust, axes="6dof"):
    """The protocol's options, shared by kuka_hook_campaign and kuka_hook_newton run, with each one's contact
    threshold (N), residual SD (mm) and Student-t degrees of freedom (None: Gaussian) as defaults."""
    g = p.add_argument_group("closed-loop estimation (kuka_hook_smc)")
    g.add_argument("--estimator", choices=["none", "smc", "ens"], default="none",
                   help="smc: explore, SMC estimate, retrace, assemble re-estimating (kuka_hook_smc); none: the policy "
                   "alone")
    g.add_argument("--explore-steps", type=int, default=80)
    g.add_argument("--explore-mode", choices=["action", "trajectory", "reference"], default="action",
                   help="action: rlest's noise on each action; trajectory: sunrise-wrapper's smooth offset of the "
                   "policy's path; reference: sunrise-wrapper's open-loop collection, no policy (observe)")
    g.add_argument("--obs-chunk", type=float, default=0.6, help="reference: the fraction of the path per chunk "
                   "(hook_v6's assembly_trajectory_step)")
    g.add_argument("--obs-anchor-wp", type=int, default=10, help="reference: waypoints per noise anchor "
                   "(noise_waypoints_per_anchor)")
    g.add_argument("--obs-sub-wp", type=int, default=10, help="reference: a move to every this-many-th waypoint")
    g.add_argument("--obs-max-move", type=float, default=8.0, help="reference: moves split to at most this, mm / deg")
    g.add_argument("--obs-chunks", type=int, default=3, help="reference: at most this many chunks")
    g.add_argument("--obs-noise-hold", type=float, metavar="P", help="reference: full noise up to path progress P, "
                   "then fading linearly per waypoint to zero at the path's end, in place of --explore-traj-decay "
                   "(2026-12-09: decay 0.6, held per chunk, left the second chunk by the eyelet noiseless)")
    g.add_argument("--obs-sweep-y", type=float, default=0.0, metavar="MM", help="reference: in the first chunk, sweep "
                   "the hook's y offset deterministically between +-MM (scaled as the noise) in place of y noise, so "
                   "the pass crosses the eyelet's true y anywhere in the prior (0: random y noise as before)")
    g.add_argument("--obs-retries", type=int, default=0, help="reference: an observation without an accepted estimate "
                   "is retraced to the start and repeated (the y sweep in the other phase) up to this many times")
    g.add_argument("--obs-stop-n", type=int, default=3, help="reference: the observation ends once the last this-many "
                   "estimates off the prior box's edge have P(correct) >= --obs-stop-p and agree within --obs-stop-mm "
                   "(0: it runs to the path's end)")
    g.add_argument("--obs-stop-p", type=float, default=0.95)
    g.add_argument("--obs-stop-mm", type=float, default=2.0)
    g.add_argument("--obs-stop-k", type=int, default=60, help="... and the last had at least this many contact samples "
                   "(the y15 run's case 7: three at +18 mm, P 1.0, from 13-28 samples of unmodelled contact; truth -15)")
    g.add_argument("--retrace-tol", type=float, nargs=2, default=[2.0, 3.0], metavar=("MM", "DEG"), help="the retrace "
                   "skips the observed poses it passes within this of (simplify_path; 0 0: one chunk per step)")
    g.add_argument("--chunk-s", type=float, default=None, help="every chunk's motion time, s (default: the IO's 0.6)")
    g.add_argument("--settle-s", type=float, default=None, help="the hold after every chunk and move, s (default: the IO's "
                   "0.4; no sample is recorded in it, so the contact labels do not depend on it)")
    g.add_argument("--obs-speed", type=float, default=None, metavar="MM_S", help="reference: CONTINUOUS observation: "
                   "each chunk's noisy path streamed at this speed in segments of --obs-seg (mm + deg; the belief "
                   "renewed between them) instead of a quasi-static chunk per waypoint; pair with --est-rest-s -1 "
                   "(contacts from every sample, not only a chunk's settled tail)")
    g.add_argument("--obs-speed-deg", type=float, default=30.0, help="continuous observation: the rotation speed, deg/s")
    g.add_argument("--obs-seg", type=float, default=15.0, help="continuous observation: segment length, mm + deg")
    g.add_argument("--obs-stop-rival", type=float, default=None, help="the early stop also needs the last estimate's "
                   "rival margin (rival_stats) >= this; with it, --obs-stop-n 2 is safe against a wrong lane")
    g.add_argument("--obs-fallback-p", type=float, default=None, help="when the re-observations are spent with no "
                   "accepted estimate, assemble in the latest estimate off the box's edge, fitting, not ambiguous and "
                   "with P >= this, instead of the prior (2026-12-09 23:17 trial 11: a 0.7 mm estimate at P 0.83 "
                   "refused, the policy then assembled 15 mm off)")
    g.add_argument("--obs-quiet-accepted", action=argparse.BooleanOptionalAction, default=False, help="reference (OFF by default: 2026-12-10 Newton, with the POLICY it seated 2/6 -- the policy declares at once from a threaded or path-end pose; with --assembler field 6/6): once an estimate is accepted, the rest "
                   "of the observation follows the reference path without noise (the noise made good estimates miss)")
    g.add_argument("--obs-mode-stop", action=argparse.BooleanOptionalAction, default=False, help="reference (OFF by default: 2026-12-10 Newton, with the POLICY it seated 2/6 -- the policy declares at once from a threaded or path-end pose; with --assembler field 6/6): on an accepted belief, end the observation "
                   "when the hook is THREADED (the assembler goes on from there, no retrace) or has MISSED (past the "
                   "reference path's threading waypoint + 10, unthreaded, in contact): then retract (--recover-speed) "
                   "and assemble (2026-12-09: 111 of 189 observation steps after a good estimate were in the wrong mode)")
    g.add_argument("--recover-speed", type=float, default=30.0, help="the retract out of a missed mode: the goal-field "
                   "disassembly plan (max clearance, out to the exit pose), streamed at this mm/s")
    g.add_argument("--field-speed", type=float, default=None, metavar="MM_S", help="field: run the plan streamed at "
                   "this speed in segments of --field-seg instead of a quasi-static chunk per move")
    g.add_argument("--field-seg", type=float, default=10.0, help="field, continuous: segment length, mm + deg")
    g.add_argument("--assembler", choices=["policy", "field"], default="policy", help="after the estimate (and the "
                   "retrace): policy (the RL policy assembles) or field (assemble_field: the goal-field planner's CAD "
                   "route to the seat, run in the latest belief and replanned as it moves; no learned part)")
    g.add_argument("--field-move", type=float, default=5.0, help="field: a move every this many mm + deg along the plan")
    g.add_argument("--field-replan", type=float, nargs=2, default=[1.0, 1.0], metavar=("MM", "DEG"),
                   help="field: replan when the belief has moved this much since the plan")
    g.add_argument("--field-stall-mm", type=float, default=3.0, help="field: replan (after the estimate with the new "
                   "contact) when the hook ends a move this far from its target")
    g.add_argument("--field-max-plans", type=int, default=12, help="field: the trial ends after this many plans")
    g.add_argument("--reapproach", action="store_true", help="after the retrace, move to the start pose in the estimated "
                   "belief before the policy (the retrace ends at it in the starting belief)")
    g.add_argument("--no-retrace", action="store_true", help="after the exploration, assemble from where the hook is "
                   "(in the new belief) instead of retracing the explored path to the start (saves ~30 s a trial)")
    g.add_argument("--retrace-most", type=float, nargs=2, default=[15.0, 12.0], metavar=("MM", "DEG"),
                   help="a retrace chunk moves at most this")
    g.add_argument("--explore-noise", type=float, default=0.3, help="action: SD of the noise on each normalised action")
    g.add_argument("--explore-traj-std", type=float, nargs=6, default=[3.0, 15.0, 6.0, 3.0, 3.0, 3.0],
                   metavar=("X", "Y", "Z", "RX", "RY", "RZ"), help="trajectory: the offset's SD per axis, mm / deg "
                   "(hook_v6's noise_std_per_dim; z only downward)")
    g.add_argument("--explore-traj-decay", type=float, default=0.6, help="trajectory: zero from this reference-path "
                   "progress (hook_v6's noise_linear_decay_rate)")
    g.add_argument("--explore-traj-time-zero", type=float, default=2.0, help="trajectory: zero at this fraction of "
                   "--max-steps (hook_v6's noise_time_decay_zero_at_fraction)")
    g.add_argument("--explore-traj-time-s", type=float, default=None, help="reference: scale the exploration noise by "
                   "max(0, 1 - t / S), t the wall-clock s since the trial's start, over every observation pass "
                   "(sunrise-wrapper hook_v6: noise_time_decay_zero_at_fraction 2.0 x trial_time_limit 150 s = 300); "
                   "default: --explore-traj-time-zero's step count per pass")
    g.add_argument("--explore-traj-anchor", type=int, default=3, help="trajectory: steps per random anchor (hook_v6's "
                   "10 reference waypoints are ~1 step, but a fresh 15 mm-SD anchor every 0.6 s chunk commands up to "
                   "~40 mm in one chunk: sunrise-wrapper spreads it along a long spline)")
    g.add_argument("--explore-traj-max-step", type=float, default=8.0, help="trajectory: the offset changes by at most "
                   "this per step and axis, mm / deg")
    g.add_argument("--explore-leash-mm", type=float, help="end the exploration when the hook (as the policy is shown "
                   "it) is farther than this from the reference path (default: no leash)")
    g.add_argument("--explore-declare", choices=["retrace", "end"], default="retrace", help="a declaration while "
                   "exploring: retrace (it ends the exploration: estimate, retrace, assemble) or end (it ends the trial)")
    g.add_argument("--est-explore", action="store_true", help="re-estimate while exploring too (every --est-every steps)")
    g.add_argument("--est-contact-n", type=float, default=contact_n, help="a settled sample with at least this hook "
                   "force is a contact (module docstring: CONTACT LABELS)")
    g.add_argument("--est-rest-s", type=float, default=0.1, help="only each chunk's last this many s (< 0: all samples)")
    g.add_argument("--est-max-samples", type=int, default=300)
    g.add_argument("--est-sigma", type=float, default=sigma, help="the SMC's residual SD, mm (0.05 in the sim study)")
    g.add_argument("--est-robust", type=float, default=robust,
                   help="Student-t residuals with this many degrees of freedom (0: Gaussian)")
    g.add_argument("--est-particles", type=int, default=4096)
    g.add_argument("--est-axes", choices=["6dof", "xyz"], default=axes, help="xyz: estimate the translation only, the "
                   "rotation kept at the belief's")
    g.add_argument("--est-bound", type=float, nargs="+", help="uniform prior half-width, mm / deg: one for every axis or "
                   "six (default per axis: the eval set's largest belief error on it times --error-scale, at least 2)")
    g.add_argument("--est-center", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"),
                   help="the prior box's centre, mm off the belief in its axes (a known calibration bias)")
    g.add_argument("--est-free-n", type=float, default=1.5, help="every sample under this hook force is free space: "
                   "no eyelet pose may put the hook inside the eyelet there (module docstring: FREE SPACE; 0: off)")
    g.add_argument("--est-free-margin", type=float, default=3.0, help="free space: penetration up to this (mm) is "
                   "free (1 mm let the calibration's error veto the truth: 2026-11-05 replay)")
    g.add_argument("--est-free-sigma", type=float, default=0.5, help="free space: the residual's scale, mm")
    g.add_argument("--est-free-max", type=int, default=800, help="free space: at most this many samples (those near "
                   "the eyelet)")
    g.add_argument("--est-free-robust", action="store_true", help="free space under the contacts' Student-t (default: "
                   "Gaussian, a constraint the unmodelled contacts cannot outvote)")
    g.add_argument("--est-fit-min", type=float, default=0.0, help="the estimate replaces the belief only if at least "
                   "this fraction of the contact samples lie within 3 mm of the eyelet CAD there (fit_stats; 0: off)")
    g.add_argument("--est-free-pen-max", type=float, default=float("inf"), help="... and its free-space penalty "
                   "(0.5 sum of squared free-space residuals, fit_stats) is at most this")
    g.add_argument("--est-rival-min", type=float, default=None, help="refuse an estimate as AMBIGUOUS when a local "
                   "optimum more than RIVAL_MM (5 mm) from it explains the contacts within this much robust log "
                   "likelihood (rival_stats; default: off)")
    g.add_argument("--est-gate", type=float, default=0.0, help="the estimate replaces the belief only if P(correct) >= this")
    g.add_argument("--est-every", type=int, default=10, help="check every this many steps: take a finished estimate (it "
                   "runs in the background while the arm moves) and start the next ...")
    g.add_argument("--est-new-contacts", type=int, default=20, help="... once this many more contact samples came in")
    g.add_argument("--est-min-contacts", type=int, default=3, help="no estimate from fewer contact samples")
    g.add_argument("--est-live-plot", default=str(LIVE_PLOT), help="the estimates plot redrawn after every estimate, the "
                   "same file for every run (off: none); each trial's is also kept in the run's estimates/")


class Config:
    def __init__(self, args, eval_set):
        self.explore_steps, self.explore_mode, self.explore_noise = args.explore_steps, args.explore_mode, args.explore_noise
        self.traj_std, self.traj_decay = np.asarray(args.explore_traj_std, dtype=float), args.explore_traj_decay
        self.traj_time_zero, self.traj_anchor = args.explore_traj_time_zero, max(1, args.explore_traj_anchor)
        self.traj_time_s, self.trial_t0 = getattr(args, "explore_traj_time_s", None), None
        self.traj_max_step = args.explore_traj_max_step
        self.leash, self.declare_ends, self.est_explore = args.explore_leash_mm, args.explore_declare == "end", args.est_explore
        self.min_contacts, self.axes = args.est_min_contacts, args.est_axes
        self.obs_chunk, self.obs_anchor_wp, self.obs_sub_wp = args.obs_chunk, max(1, args.obs_anchor_wp), max(1, args.obs_sub_wp)
        self.obs_max_move, self.obs_chunks = args.obs_max_move, args.obs_chunks
        self.stop_n, self.stop_p, self.stop_mm = max(0, args.obs_stop_n), args.obs_stop_p, args.obs_stop_mm
        self.stop_k = args.obs_stop_k
        self.retrace_tol = tuple(args.retrace_tol) if min(args.retrace_tol) > 0 else None
        self.retrace_most = tuple(args.retrace_most)
        self.obs_sweep_y, self.obs_retries, self.sweep_sign = float(args.obs_sweep_y), int(args.obs_retries), 1.0
        self.no_retrace = bool(getattr(args, "no_retrace", False))
        self.reapproach = bool(getattr(args, "reapproach", False))
        self.assembler = getattr(args, "assembler", "policy")
        self.chunk_s, self.settle_s = getattr(args, "chunk_s", None), getattr(args, "settle_s", None)
        self.obs_speed, self.obs_speed_deg = getattr(args, "obs_speed", None), getattr(args, "obs_speed_deg", 30.0)
        self.obs_seg, self.stop_rival = getattr(args, "obs_seg", 15.0), getattr(args, "obs_stop_rival", None)
        self.fallback_p = getattr(args, "obs_fallback_p", None)
        self.field_speed, self.field_seg = getattr(args, "field_speed", None), getattr(args, "field_seg", 10.0)
        self.quiet_accepted, self.mode_stop = getattr(args, "obs_quiet_accepted", False), getattr(args, "obs_mode_stop", False)
        self.recover_speed = getattr(args, "recover_speed", 30.0)
        self.field_move, self.field_replan = getattr(args, "field_move", 5.0), tuple(getattr(args, "field_replan", (1.0, 1.0)))
        self.field_stall_mm, self.field_max_plans = getattr(args, "field_stall_mm", 3.0), getattr(args, "field_max_plans", 12)
        self.planner = None  # the campaign's goal-field planner client, when it has one (field_planner)
        self.obs_noise_hold = getattr(args, "obs_noise_hold", None)
        self.fit_min = float(getattr(args, "est_fit_min", 0.0))
        self.free_pen_max = float(getattr(args, "est_free_pen_max", float("inf")))
        self.rival_min = getattr(args, "est_rival_min", None)
        self.center = np.asarray(args.est_center, dtype=float)
        self.free_n, self.free_margin, self.free_sigma = args.est_free_n, args.est_free_margin, args.est_free_sigma
        self.free_max, self.free_gaussian = args.est_free_max, not args.est_free_robust
        self.trial_s = getattr(args, "trial_s", None)
        self.live_plot = None if str(args.est_live_plot).lower() in ("off", "none", "") else Path(args.est_live_plot)
        self.contact_n, self.max_samples, self.gate = args.est_contact_n, args.est_max_samples, args.est_gate
        self.rest_s = args.est_rest_s if args.est_rest_s >= 0 else None
        self.every, self.new_contacts = max(1, args.est_every), args.est_new_contacts
        if args.est_bound is not None:
            self.bound = np.broadcast_to(np.asarray(args.est_bound, dtype=float), 6).copy()
        else:  # each axis's own range: a set with errors in one axis only gets a box that is long in that axis only
            self.bound = np.maximum(2.0, np.ceil(np.abs(np.load(eval_set)["err"]).max(axis=0) * args.error_scale))

    def describe_estimates(self):
        return (f">= {self.min_contacts} contacts, prior +-{'/'.join(f'{b:g}' for b in self.bound)} mm / deg"
                + (f" about {'/'.join(f'{c:g}' for c in self.center)} mm" if np.any(self.center) else "")
                + f", contacts >= {self.contact_n:g} N in each chunk's "
                + ("whole" if self.rest_s is None else f"last {self.rest_s:g} s")
                + (f", free space < {self.free_n:g} N ({'Gaussian' if self.free_gaussian else 'Student-t'}, margin "
                   f"{self.free_margin:g} mm, scale {'sigma' if self.free_sigma is None else f'{self.free_sigma:g} mm'}, "
                   f"<= {self.free_max})"
                   if self.free_n else ", no free space") + f", gate P >= {self.gate:g}")

    def describe(self):
        if self.explore_mode == "reference":
            return (f"observe open loop along the reference path (sunrise-wrapper's: chunks of {self.obs_chunk:g} of it, "
                    f"noise SD {'/'.join(f'{v:g}' for v in self.traj_std)} mm / deg every {self.obs_anchor_wp} waypoints, "
                    f"zero from progress {self.traj_decay:g}"
                    f"{f' and at {self.traj_time_s:g} s into the trial' if self.traj_time_s else ''}; <= {self.obs_chunks} chunks, moves <= {self.obs_max_move:g}"
                    + (f"; ends once the last {self.stop_n} estimates agree within {self.stop_mm:g} mm at P >= "
                       f"{self.stop_p:g}, >= {self.stop_k} contacts" if self.stop_n else "")
                    + f"), re-estimating in the background ({self.describe_estimates()}), retrace ("
                    + (f"within {self.retrace_tol[0]:g} mm / {self.retrace_tol[1]:g} deg of the path, chunks <= "
                       f"{self.retrace_most[0]:g} mm / {self.retrace_most[1]:g} deg" if self.retrace_tol else "every step")
                    + ("), then the GOAL-FIELD PLANNER assembles (the CAD's maximum-clearance route to the seat in the "
                       f"latest belief, a move every {self.field_move:g} mm + deg, replanned when the belief moves "
                       f"{self.field_replan[0]:g} mm / {self.field_replan[1]:g} deg or the hook stalls "
                       f"{self.field_stall_mm:g} mm short; <= {self.field_max_plans} plans)" if self.assembler == "field" else
                       f"), then the policy assembles re-estimating every {self.every} step(s) with >= "
                       f"{self.new_contacts} new contacts, until declared or the budget is spent"))
        noise = (f"action noise {self.explore_noise:g}" if self.explore_mode == "action" else
                 f"trajectory noise SD {'/'.join(f'{v:g}' for v in self.traj_std)} mm / deg, zero from progress "
                 f"{self.traj_decay:g}, an anchor every {self.traj_anchor} step(s), <= {self.traj_max_step:g} per step)")
        return (f"explore <= {self.explore_steps} steps ({noise}"
                + (f", leash {self.leash:g} mm" if self.leash is not None else "")
                + (", re-estimating" if self.est_explore else "")
                + (", a declaration ends the trial" if self.declare_ends else ", a declaration ends the exploration")
                + f"), SMC estimate (>= {self.min_contacts} contacts, prior +-"
                f"{'/'.join(f'{b:g}' for b in self.bound)} mm / deg, contacts >= {self.contact_n:g} N in each chunk's "
                + ("whole" if self.rest_s is None else f"last {self.rest_s:g} s") +
                f", <= {self.max_samples} samples, gate {self.gate:g}), retrace, assemble re-estimating every "
                f"{self.every} steps with >= {self.new_contacts} new contacts, until declared or the budget is spent")


def start(args, log):
    """(Estimator, Config) for --estimator smc, else (None, None)."""
    if args.estimator == "none":
        return None, None
    cfg = Config(args, args.eval_set)
    est = Estimator(args.est_sigma, args.est_robust or None, args.est_particles, args.est_axes, log=log,
                    free_margin=args.est_free_margin, free_sigma=args.est_free_sigma, free_max=args.est_free_max,
                    free_gaussian=not args.est_free_robust, method=args.estimator)
    log("closed loop: " + cfg.describe())
    return est, cfg


def est_record(info):
    """The estimates' fields for a trial's record (JSON-safe): est_count, the last one's contacts and P, the final
    belief's error (est_err_*) and the first estimate's (est1_err_*) beside the prior's, and every estimate."""
    out = {k: info[k] for k in ("explore_end", "est_err_mm", "est_err_deg", "prior_err_mm", "prior_err_deg",
                                "retrace_from", "assemble_from") if k in info}
    L = info.get("est_list", [])
    out.update(est_count=len(L), est_list=L)
    if L:
        out.update(est_k=L[-1]["k"], est_p=L[-1]["p"], est_s=round(sum(r["s"] for r in L), 1))
        if "err_mm" in L[0]:
            out.update(est1_err_mm=L[0]["err_mm"], est1_err_deg=L[0]["err_deg"])
    return out


def episode_arrays(steps):
    """The per-step phase and belief for an episode file."""
    return {"phase": np.array([s.get("phase", 2) for s in steps]),
            "bel_T": np.array([s["T_base_bel"] for s in steps])} if steps and "T_base_bel" in steps[0] else {}


# ---------------------------------------------------------------- offline
def cmd_offline(a):
    """The SMC on recorded episodes' contacts (every chunk sample, not an exploration's), scored against their truth."""
    paths = []
    for r in a.runs:
        r = Path(r)
        paths += [r] if r.suffix == ".npz" else sorted(r.glob("episode_*.npz"))
    rows = []
    for path in paths:
        z = np.load(path)
        if "chunk_T" not in z:
            continue
        st = z["chunk_step"]
        if a.phase is not None and "phase" in z:  # only the chunks of this phase's steps
            st_keep = np.isin(st, np.flatnonzero(z["phase"] == PHASES.index(a.phase)))
        else:
            st_keep = np.ones(len(st), bool)
        chunks = [{"t": z["chunk_t"][m], "T": z["chunk_T"][m], "w_hook": z["chunk_w_hook"][m]}
                  for m in (st_keep & (st == s) for s in np.unique(st))]
        T_bel, T_true, T_fh = z["T_base_bel"], z["T_true"], z["T_fh"]
        poses = contact_poses([c for c in chunks if len(c["t"])], T_bel, T_fh, a.contact_n,
                              a.rest_s if a.rest_s >= 0 else None)
        used = thin(poses, a.max_samples)
        if len(used) < 3:
            print(f"{path.parent.name}/{path.name}: {len(poses)} contacts, skipped", flush=True)
            continue
        e0 = D.inv_tf(T_bel) @ T_true
        bound = a.bound if a.bound is not None else max(2.0, float(np.ceil(np.abs(np.r_[e0[:3, 3] * 1e3, np.degrees(
            Rotation.from_matrix(e0[:3, :3]).as_rotvec())]).max())))
        t0 = time.perf_counter()
        g, p = estimate_local(used, bound, len(rows), a.sigma, a.robust or None, a.particles, a.axes)
        e = D.inv_tf(T_bel @ D.pose_tf(g[:3], g[3:])) @ T_true
        rows.append({"file": f"{path.parent.name}/{path.name}", "k": len(poses), "used": len(used), "bound": bound,
                     "err_mm": float(np.linalg.norm(e[:3, 3]) * 1e3),
                     "err_deg": float(np.degrees(Rotation.from_matrix(e[:3, :3]).magnitude())),
                     "prior_mm": float(np.linalg.norm(e0[:3, 3]) * 1e3),
                     "prior_deg": float(np.degrees(Rotation.from_matrix(e0[:3, :3]).magnitude())),
                     "err_xyz_rv": np.r_[e[:3, 3] * 1e3, np.degrees(Rotation.from_matrix(e[:3, :3]).as_rotvec())].round(2).tolist(),
                     "p": p, "s": time.perf_counter() - t0})
        r = rows[-1]
        print(f"{r['file']}: {r['k']:5d} contacts ({r['used']} used, prior +-{bound:g}): error {r['err_mm']:5.2f} mm "
              f"{r['err_deg']:5.2f} deg (prior {r['prior_mm']:4.1f} mm {r['prior_deg']:4.1f} deg), P {p:.2f}, "
              f"{r['s']:.1f} s", flush=True)
    if not rows:
        raise SystemExit("no episodes with contacts")
    ok = np.array([r["err_mm"] <= TOL[0] and r["err_deg"] <= TOL[1] for r in rows])
    em, ed = np.array([r["err_mm"] for r in rows]), np.array([r["err_deg"] for r in rows])
    print(f"\n{len(rows)} episodes: within {TOL[0]:g} mm / {TOL[1]:g} deg {ok.mean():.2f}; error median {np.median(em):.2f} mm "
          f"{np.median(ed):.2f} deg, 90th pct {np.percentile(em, 90):.2f} mm {np.percentile(ed, 90):.2f} deg; mean P "
          f"{np.mean([r['p'] for r in rows]):.2f}")
    if a.out:
        Path(a.out).write_text(json.dumps({"settings": {k: v for k, v in vars(a).items() if k != "func"},
                                           "rows": rows}, indent=1))


def replay_belief(seq, gate, stop):
    """Estimates' bookkeeping over a replayed sequence (dicts with g, p, edge, err, phase): the final belief's error
    (None: none taken), and where Estimates.settled would have ended the observation ((index, error) or None)."""
    final, stop_at, kept = None, None, []
    for i, e in enumerate(seq):
        ok = e["p"] >= gate and not e["edge"]
        if ok:
            final = e["err"]
        if not e["edge"]:
            kept.append(e)
        n, sp, smm, sk = stop
        if stop_at is None and n and e["phase"] == 0 and len(kept) >= n and ok and e["k"] >= sk:
            L = kept[-n:]
            if all(x["p"] >= sp for x in L) and np.ptp(np.array([x["g"][:3] for x in L]), axis=0).max() <= smm:
                stop_at = (i, e["err"])
    return final, stop_at


def err6_of(e):
    """A relative transform as x, y, z mm, rotation vector deg."""
    return np.r_[e[:3, 3] * 1e3, np.degrees(Rotation.from_matrix(e[:3, :3]).as_rotvec())].round(3).tolist()


def cmd_replay(a):
    """Every estimate of closed-loop runs again, from the contacts (and free space) up to the step it was asked at,
    with these settings; the belief as Estimates keeps it and the early stop, against the recorded estimates."""
    bound = np.broadcast_to(np.asarray(a.bound, dtype=float), 6).copy()
    c6 = np.r_[a.center, 0.0, 0.0, 0.0]
    rest = a.rest_s if a.rest_s >= 0 else None
    stop = (a.stop_n, a.stop_p, a.stop_mm, a.stop_k)
    out, t_all = [], []
    for run in a.runs:
        run = Path(run)
        trials = [json.loads(line) for line in open(run / "trials.jsonl") if line.strip()]
        for r in trials:
            if a.cases is not None and r["case"] not in a.cases:
                continue
            z = np.load(run / f"episode_{r['trial']:03d}.npz")
            st = z["chunk_step"]
            T_bel, T_true, T_fh = z["T_base_bel"], z["T_true"], z["T_fh"]
            T_c = T_bel @ D.make_tf(np.eye(3), np.asarray(a.center) * 1e-3)
            steps = np.unique(st)
            W = z["chunk_w_hook"]
            if a.gcorr and "tare" in z.files:  # rebuilt as the robot now reads it: gravity-corrected after the tare
                wm = D.WrenchModel()
                wm.load_gcorr(a.gcorr)
                wm.g0_F = D.WrenchModel.gravity_dir_flange(z["T_bf"][0][:3, :3])
                W = D.hook_wrench_from_flange(z["chunk_raw"] - z["tare"], T_fh) - wm.hook_correction(
                    z["chunk_T"][:, :3, :3], T_fh)
            chunks = [{"t": z["chunk_t"][st == k], "T": z["chunk_T"][st == k], "w_hook": W[st == k]} for k in steps]
            rf, af = r.get("retrace_from", 10 ** 9), r.get("assemble_from", 10 ** 9)
            new, old = [], []
            for i, e in enumerate(r.get("est_list", [])):
                if a.obs_only and e["step"] >= rf:  # --obs-only: the observation's estimates (the assembly's belief)
                    continue
                ch = [c for k, c in zip(steps, chunks) if k <= e["step"]]
                poses = contact_poses(ch, T_c, T_fh, a.contact_n, rest)
                if len(poses) < 3:
                    continue
                free = free_poses(ch, T_c, T_fh, a.free_n) if a.free_n > 0 else None
                info, t0 = {}, time.perf_counter()
                g, pc = estimate_local(thin(poses, a.max_samples), bound, r["trial"] * 1000 + i, a.sigma,
                                       a.robust or None, a.particles, a.axes, free, a.free_margin, a.free_sigma,
                                       a.free_max, info, not a.free_robust)
                t_all.append(time.perf_counter() - t0)
                axes = slice(0, 3) if a.axes == "xyz" else slice(0, 6)
                ph = 0 if e["step"] < rf else (1 if e["step"] < af else 2)
                new.append({"g": g + c6, "p": pc, "edge": bool(np.any(np.abs(g[axes]) >= 0.95 * bound[axes])),
                            "err": pose_err(T_c @ D.pose_tf(g[:3], g[3:]), T_true)[0], "phase": ph,
                            "step": e["step"], "free": info.get("free", 0), "k": len(poses),
                            **{key: info.get(key) for key in ("fit", "free_pen", "rival_dll", "rival_g", "best_dll")},
                            "err6": err6_of(D.inv_tf(T_true) @ T_c @ D.pose_tf(g[:3], g[3:])),
                            "s": time.perf_counter() - t0})
                old.append({"g": np.array(e["g"]), "p": e["p"], "edge": e["on_edge"], "err": e["err_mm"], "phase": ph,
                            "step": e["step"], "k": e["k"]})
            e0 = D.inv_tf(T_bel) @ T_true
            ty = e0[1, 3] * 1e3
            prior = pose_err(T_bel, T_true)[0]
            fn, sn = replay_belief(new, a.gate, stop)
            fo, so = replay_belief(old, a.old_gate, stop)
            out.append({"run": run.name, "case": r["case"], "true_y": ty, "prior": prior, "new": new, "old": old,
                        "final_new": prior if fn is None else fn, "final_old": prior if fo is None else fo,
                        "stop_new": sn, "stop_old": so, "obs_steps": rf})
            row = out[-1]
            fmt = lambda L: " ".join(f"{e['g'][1]:+.0f}{'e' if e['edge'] else ('' if e['p'] >= a.gate else '?')}" for e in L)
            def at(stop_, L):
                return "-" if stop_ is None else "step %d (%.1f mm)" % (L[stop_[0]]["step"], stop_[1])
            used = int(np.median([e["free"] for e in new])) if new else 0
            print(f"{run.name} case {r['case']:2d} (true y {ty:+.0f}): final {row['final_old']:5.1f} -> "
                  f"{row['final_new']:5.1f} mm; stop {at(so, old)} -> {at(sn, new)} of {rf}; free used {used}", flush=True)
            print(f"    old y: {fmt(old)}\n    new y: {fmt(new)}", flush=True)
    if not out:
        raise SystemExit("no estimates")

    def summary(tag):
        E = [e for r in out for e in r[tag]]
        fin = np.array([r[f"final_{tag}"] for r in out])
        side = [np.sign(e["g"][1]) == np.sign(r["true_y"]) for r in out for e in r[tag] if not e["edge"]]
        good = np.array([e["p"] for e in E if not e["edge"] and e["err"] < 4])
        bad = np.array([e["p"] for e in E if not e["edge"] and e["err"] >= 4])
        stops = [(r[f"stop_{tag}"], r) for r in out if r[f"stop_{tag}"] is not None]
        print(f"{tag}: {len(E)} estimates, on the edge {np.mean([e['edge'] for e in E]):.0%}, y on the true side "
              f"{np.mean(side):.0%}; final belief error median {np.median(fin):.1f} mm, <= 3 mm {np.sum(fin <= 3)} / "
              f"{len(fin)}, max {fin.max():.1f}; P good {np.median(good) if len(good) else np.nan:.2f} (n {len(good)}), "
              f"wrong {np.median(bad) if len(bad) else np.nan:.2f} (n {len(bad)}, >= gate "
              f"{np.mean(bad >= a.gate) if len(bad) else 0:.0%}); early stop in {len(stops)} / {len(out)}, error at stop "
              f"max {max([s[1] for s, _ in stops], default=float('nan')):.1f} mm")
    summary("old")
    summary("new")
    print(f"time per estimate median {np.median(t_all):.1f} s, 90th pct {np.percentile(t_all, 90):.1f} s")
    if a.out:
        Path(a.out).write_text(json.dumps(out, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve", help="the estimator behind a pipe (Estimator starts it)")
    o = sub.add_parser("offline", help="the SMC on recorded episodes, scored against their truth")
    o.add_argument("runs", nargs="+", help="run directories or episode_NNN.npz files")
    o.add_argument("--contact-n", type=float, default=6.0)
    o.add_argument("--rest-s", type=float, default=0.1, help="< 0: all samples")
    o.add_argument("--sigma", type=float, default=1.0)
    o.add_argument("--robust", type=float, default=4.0, help="0: Gaussian")
    o.add_argument("--axes", choices=["6dof", "xyz"], default="6dof")
    o.add_argument("--bound", type=float, help="default: each episode's own belief error, rounded up (at least 2)")
    o.add_argument("--max-samples", type=int, default=300)
    o.add_argument("--particles", type=int, default=4096)
    o.add_argument("--phase", choices=PHASES, help="only this phase's contacts (closed-loop episodes)")
    o.add_argument("--out", help="rows as JSON")
    q = sub.add_parser("replay", help="a closed-loop run's estimates again with these settings, against the recorded")
    q.add_argument("runs", nargs="+", help="run directories (trials.jsonl + episode_NNN.npz)")
    q.add_argument("--cases", type=D.parse_cases)
    q.add_argument("--contact-n", type=float, default=6.0)
    q.add_argument("--rest-s", type=float, default=0.1, help="< 0: all samples")
    q.add_argument("--sigma", type=float, default=1.0)
    q.add_argument("--robust", type=float, default=4.0, help="0: Gaussian")
    q.add_argument("--axes", choices=["6dof", "xyz"], default="xyz")
    q.add_argument("--bound", type=float, nargs="+", default=[4.0, 20.0, 4.0, 2.0, 2.0, 2.0])
    q.add_argument("--center", type=float, nargs=3, default=[-1.0, 0.0, 0.0])
    q.add_argument("--max-samples", type=int, default=300)
    q.add_argument("--particles", type=int, default=4096)
    q.add_argument("--free-n", type=float, default=1.5, help="0: no free space")
    q.add_argument("--free-margin", type=float, default=3.0)
    q.add_argument("--free-sigma", type=float, default=0.5)
    q.add_argument("--free-max", type=int, default=800)
    q.add_argument("--gate", type=float, default=0.9)
    q.add_argument("--old-gate", type=float, default=0.0, help="the recorded run's gate")
    q.add_argument("--stop-n", type=int, default=3)
    q.add_argument("--stop-p", type=float, default=0.95)
    q.add_argument("--stop-mm", type=float, default=2.0)
    q.add_argument("--stop-k", type=int, default=60)
    q.add_argument("--free-robust", action="store_true", help="free space under the contacts' Student-t")
    q.add_argument("--obs-only", action="store_true", help="only the estimates asked before the retrace")
    q.add_argument("--gcorr", type=Path, help="fit_hook_gcorr.py json: rebuild the wrenches gravity-corrected (from "
                   "chunk_raw - tare, g0 at the episode's first flange pose), as the robot reads them since 2026-12-09")
    q.add_argument("--out", help="the replayed estimates as JSON")
    a = p.parse_args()
    if a.cmd == "serve":
        serve()
    elif a.cmd == "replay":
        cmd_replay(a)
    else:
        cmd_offline(a)


if __name__ == "__main__":
    main()

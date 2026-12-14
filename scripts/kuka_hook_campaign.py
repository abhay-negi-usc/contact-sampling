#!/usr/bin/env python3
"""A campaign of hook-policy trials on the iiwa over LBRServer (FRI), one after another from the eval set's start poses,
the hook taken back out of the eyelet between trials, every trial's data and metrics recorded.

EACH TRIAL (eval case c of --eval-set; its start pose, its belief error x --error-scale):
  0. the start check (sunrise-wrapper's check_and_disassemble_if_needed, before every trial here): a hook still engaged
     (RESET_NEAR) is first taken out of the eyelet by THE RESET below; one that is not is left where it is;
  1. approach: a straight line to --lift-mm above the start (believed eyelet frame), then down to the start; a start
     the table limit would hold within --table-margin of the table is skipped; with --model-match the start is re-sent
     shifted by its miss until the hook lands on it (ModelMatch.approach), that correction carried into the episode;
  2. tare and the start check (as kuka_hook_deploy robot);
  3. the policy (kuka_hook_deploy.run_episode: the guards, the table limit), then, if it declared done, the pull test;
     success = declared done and caught by the pull test (the sim's criterion);
     CLOSED-LOOP ESTIMATION (--estimator smc): in place of the policy alone, kuka_hook_smc's protocol (the sim study's,
     bench_nominal/rlest): --explore-steps of the noisy policy, an SMC estimate of the eyelet from their contacts
     (it replaces the belief when P(correct) >= --est-gate), the explored path retraced to the start, then the policy
     with the new belief, re-estimating from all the trial's contacts every --est-every steps until it declares or
     --max-steps (the whole trial's budget) runs out; each estimate and its error against the calibrated eyelet are
     recorded (est_list; est_err_* the final belief's); the live view's estimated eyelet moves with them, and
     hook_rl/deploy/live_estimate.png (the same file for every run: --est-live-plot) plots them against the call as they
     come, kept per trial in estimates/trial_NNN.png (kuka_hook_smc.draw_plot);
     ARM PLANNING (--arm-plan): the joints of every streamed path (chunks, the reset) use the arm angle to stay off
     the joint limits, the wrist singularity (A6 = 0) and the table (kuka_hook_deploy.ArmPlanner); the approach lines
     (cable-assembly's move_l) hold it, so at the station above each start the elbow is first turned in place (the
     flange still) to the arm angle with the most margin over the approach and the reference path ahead
     (kuka_hook_deploy.reconfigure): no trial inherits the last one's;
     COLLISION CHECK: every commanded path (the approach lines, each chunk, the pull, the reset) is solved to joints and
     refused before it moves if any link or the hook would come within --collision-mm of the table (the plane the
     eyelet stands in; hook-eyelet contact is not checked: it is the task). A refused approach or chunk skips the
     trial ("skipped: ...", left out of the success rate, counted in the outcomes) and the reset follows; a refused
     reset asks the operator;
  4. saved: episode_NNN.npz (kuka_hook_deploy robot's format, plus the reset's samples: kuka_hook_newton_view.py
     --replay shows it), a line in trials.jsonl and trials.csv, summary.json rewritten;
  5. reset (below), then the next trial.

THE RESET is sunrise-wrapper's disassembly (experiments/complex_assembly_motion.py execute_disassembly, the paths and
rules of config/assembly_config.json's --sw-assembly entry, hook_v6): the candidates are its two disassembly
trajectories (left, right) and the assembly trajectory reversed, all hook poses in the eyelet frame; the rules on
the hook's position in the eyelet frame pick one (x > 2 mm, y beyond +-12 mm or z < -10 mm: left if y >= 0 else
right; otherwise the reversed assembly), it is followed from its waypoint nearest the hook (mm + deg) to its end,
the pre-assembly pose ~(-42, -2, 25) mm, pitched 72 deg; then the hook is lifted --park-mm. Being eyelet-frame
paths, they move with the mount: the flange follows T_true H inv(T_fh) with this run's --flange-to-hook (not
hook_v6's). A hook farther than RESET_NEAR from the eyelet is only lifted. Paths are densified, timed at
--reset-mm-s / --reset-deg-s, guarded, and checked against the table first.

THE OPERATOR is asked only when a person is needed: a tare refused, a failed start check, a reset that tripped a
guard or would pass the table, a lost FRI session ("fix it by hand, then Enter; s skips the trial, q quits"; with
--no-prompt the campaign stops instead). q + Enter at any time stops it after the current trial. Live view:
kuka_hook_newton_view.py (hardware_v7.sh view), the arm at 100 Hz.

    /media/rp/Elements1/abhay_ws/envs/hook_fri/bin/python scripts/kuka_hook_campaign.py \
        --flange-to-hook ... --success-flange ... [--cases 0-99] [--error-scale 0] [--fake-fri]
    hook_rl/deploy/hardware_v7.sh campaign [--error-scale 0.5]
"""

import argparse
import csv
import json
import math
import select
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import kuka_hook_deploy as D
import kuka_hook_fri as F
import kuka_hook_live as L
import kuka_hook_smc as S

try:  # the model-based reset (goal field + CAD); its planner runs in a mujoco_env subprocess
    import hook_disassembly_planner as HP
except ImportError:  # pragma: no cover
    HP = None

SW = Path("/home/rp/abhay_ws/sunrise-wrapper-abhay")
# mm: a hook within this of the eyelet's origin and below this height (eyelet z) is engaged. It holds sunrise-wrapper's
# test (the hook's z within the assembly path's z range +-1 mm: -5.0..25.7 for hook_v6) near the eyelet, and anything
# lower; its test has no lateral bound, but a hook beside the eyelet is not in it, and a path from there would open
# with a long straight line at the eyelet's height.
RESET_NEAR = (45.0, 35.0)
# table_escape's via poses: the hook turned about its own axes by these (deg, either way) and/or lifted (mm, eyelet z)
ESCAPE_DEG = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0)
ESCAPE_LIFT_MM = (0.0, 5.0, 10.0, 15.0)
SEED_Q_DEG = (-17.7, 74.6, 21.0, -80.1, -99.3, 108.0, -12.5)  # the arm at the cell's starts (robot_v7, 2026-11-02)
CSV_FIELDS = ("trial", "case", "outcome", "success", "end", "steps", "policy_s", "declared", "seated", "seat_mm",
              "rotation_deg", "linking", "pull_caught", "pull_moved_mm", "pull_fz_n", "peak_force", "peak_torque",
              "min_table_mm", "table_limited", "tare_n", "tare_nm", "start_err_mm", "start_err_deg", "reset", "reset_ok",
              "reset_s", "start_reset", "start_reset_ok", "start_reset_s", "approach_miss", "belief_error", "start_bel_mm_deg",
              "est_count", "est_k", "est_p", "est_err_mm", "est_err_deg", "est1_err_mm", "est1_err_deg", "prior_err_mm",
              "prior_err_deg")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def pose6(H):
    """(mm, rotation vector deg) of a hook pose."""
    return np.concatenate([H[:3, 3] * 1e3, np.degrees(Rotation.from_matrix(H[:3, :3]).as_rotvec())])


class Disassembly:
    """sunrise-wrapper's disassembly candidates and selection rules (module docstring), hook poses in the eyelet frame."""

    def __init__(self, assembly="hook_v6"):
        cfg = json.loads((SW / "config" / "assembly_config.json").read_text())[assembly]
        self.rules = cfg.get("disassembly_selection_rules")
        self.w = float(cfg.get("translation_to_rotation_weight", 1.0))
        self.paths = {}
        for entry in cfg.get("disassembly_traj_file_paths") or ["reverse_assembly"]:
            if entry == "reverse_assembly":
                self.paths[entry] = self._read(cfg["ideal_traj_file_path"])[::-1]
            else:
                self.paths[Path(entry).name] = self._read(entry)

    @staticmethod
    def _read(path):
        z = np.genfromtxt(path, delimiter=",", names=True)
        H = np.tile(np.eye(4), (len(z), 1, 1))
        H[:, :3, :3] = Rotation.from_quat(np.stack([z["qx"], z["qy"], z["qz"], z["qw"]], -1)).as_matrix()
        H[:, :3, 3] = np.stack([z["x"], z["y"], z["z"]], -1)
        return H

    def _cond(self, c, p_mm):
        v = p_mm["xyz".index(c["axis"])]
        t = float(c.get("threshold_mm", c.get("threshold_deg")))
        return {">": v > t, "<": v < t, ">=": v >= t, "<=": v <= t, "==": v == t}[c["op"]]

    def choose(self, H_now):
        """(label, the poses from the nearest waypoint to the end, that waypoint's index, the rule's reason)."""
        p = H_now[:3, 3] * 1e3
        label, why = "reverse_assembly", "no rules"
        if self.rules:
            trig = self.rules.get("trigger", {})
            hits = [self._cond(c, p) for c in trig.get("conditions", [])]
            fired = all(hits) if trig.get("mode", "any") == "all" else any(hits)
            if fired:
                br = self.rules["branch"]
                label = Path(br["if_true"] if self._cond(br, p) else br["if_false"]).name
                why = f"triggered; {br['axis']} {br['op']} {br.get('threshold_mm')} -> {label}"
            else:
                label, why = Path(self.rules.get("default", "reverse_assembly")).name, "not triggered: the default"
        H = self.paths[label]
        dp = np.linalg.norm(H[:, :3, 3] * 1e3 - p, axis=1)
        dr = np.degrees(Rotation.from_matrix(H[:, :3, :3] @ H_now[:3, :3].T).magnitude())
        i = int(np.argmin(self.w * dp + dr))
        return label, H[i:], i, why


class Campaign:
    def __init__(self, args):
        self.args = args
        self.pol = D.Policy(args.policy)
        self.T_fh = D.kuka_tf(np.asarray(args.flange_to_hook[:3]) * 1e-3, args.flange_to_hook[3:])
        self.T_true = D.kuka_tf(np.asarray(args.success_flange[:3]) * 1e-3, args.success_flange[3:]) @ self.T_fh
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.out = args.out_dir or D.BULK / "campaign_v7" / f"{'fake_' if args.fake_fri else ''}{stamp}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.logf = open(self.out / "session.log", "a")
        self.live = L.from_address(args.live_view)
        self.dis = Disassembly(args.sw_assembly)
        self.records, self.quit = [], False
        self.est = self.est_cfg = None
        self.planner = None
        self.escape_floor = None  # table_escape's floor for the FRI table check (mm)

    # ---- logging and the operator
    def log(self, msg):
        print(msg, flush=True)
        self.logf.write(msg + "\n")
        self.logf.flush()
        if self.live is not None and msg.strip():
            self.live.say(msg.strip().splitlines()[-1])

    def typed_quit(self):
        """q + Enter typed since the last look: stop after this trial."""
        while select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line:
                return self.quit
            if line.strip().lower() == "q":
                self.log("q typed: the campaign stops after this trial")
                self.quit = True
        return self.quit

    def operator(self, why):
        """A person is needed: 'go' (fixed, carry on), 'skip' (this trial) or 'quit'."""
        self.log(f"OPERATOR: {why}")
        if self.args.no_prompt:
            self.log("--no-prompt: stopping the campaign")
            return "quit"
        ans = input("  fix it by hand (the arm holds), then Enter to carry on; s skips this trial, q quits: ").strip().lower()
        return {"s": "skip", "q": "quit"}.get(ans, "go")

    def ensure_connected(self, wait_s=120.0):
        """Before every trial and after every operator answer, the arm must be commandable. A session that left
        commanding (the app paused or stopped on the smartPAD, a safety stop) is waited for: once LBRServer runs again
        the driver takes the new session, holding the arm where it is. A driver that has exited, or a session not
        back within wait_s, gets a fresh driver (which waits --fri-timeout for LBRServer); q at the prompt quits."""
        if self.io.commanding():
            return
        if self.io.arm._proc is not None and self.io.arm._proc.poll() is None:
            self.log(f"the FRI session is not commanding: restart LBRServer on the smartPAD (client IP {F.CLIENT}, "
                     f"POSITION, {self.args.control_mode}); waiting up to {wait_s:.0f} s")
            t_end = time.time() + wait_s
            while time.time() < t_end:
                if self.io.commanding():
                    self.log("FRI commanding again")
                    return
                time.sleep(0.5)
            self.log("no commanding session: starting the FRI driver afresh")
        else:
            self.log("the FRI driver has exited: connecting again (restart LBRServer on the smartPAD)")
        while True:
            try:
                self.io.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                self.connect()
                return
            except Exception as e:  # noqa: BLE001 -- cable-assembly's ArmError: no session within --fri-timeout
                if self.operator(f"no FRI session ({e}): start LBRServer on the smartPAD") == "quit":
                    self.quit = True
                    raise SystemExit("the campaign stops: no FRI session")

    def connect(self):
        a = self.args
        self.io = F.open_fri(a, self.live, self.log, a.force_limit, a.torque_limit, q0=np.deg2rad(SEED_Q_DEG))
        self.guard = D.Guard(self.pol.bounds_mm, self.io.q_lo, self.io.q_hi, a.joint_margin, a.force_limit, a.torque_limit)
        self.clear = D.Clearance(a.arm_points, self.T_fh, a.table_mm)
        self.io.clear = self.clear
        self.io.collide_mm = a.collision_mm if a.collision_mm >= 0 else None
        self.io.planner = D.ArmPlanner(self.clear) if a.arm_plan else None
        if self.est_cfg is not None:  # --chunk-s / --settle-s on every chunk and move
            S.apply_timing(self.io, self.est_cfg)
        self.table = (self.clear, a.table_mode, a.table_margin) if a.table_mode != "none" else None

    # ---- the reset
    def hook_now(self):
        return D.inv_tf(self.T_true) @ self.io.flange() @ self.T_fh

    def reset(self, start_check=False):
        """sunrise-wrapper's disassembly if the hook is engaged, then the park lift (as a trial's start check: nothing,
        if the hook is not engaged). (label, ok, s, samples, why not ok)."""
        a, t0 = self.args, time.time()
        H = self.hook_now()
        p = H[:3, 3] * 1e3
        samples = []
        engaged = np.linalg.norm(p) < RESET_NEAR[0] and p[2] < RESET_NEAR[1]
        if start_check and not engaged:
            return "none", True, 0.0, samples, ""
        if start_check:
            self.log(f"start check: the hook is in the eyelet ({np.round(p, 1)} mm, eyelet frame): disassembling first")
        if engaged and self.planner is not None:
            r = self.planner.plan(pose6(H))
            if not r.get("ok"):
                return "goal field", False, time.time() - t0, samples, f"no disassembly plan: {r.get('why')}"
            Hs = [D.pose_tf(p[:3], p[3:]) for p in r["dense"]]
            label = "goal field"
            self.log(f"reset: hook at {np.round(pose6(H), 1)} (mm, deg; eyelet frame): goal-field plan, "
                     f"{r['segments']} segment(s), {len(Hs)} poses, >= {r['min_mm']:.2f} mm clear of the CAD "
                     f"({'escaping the contact first, ' if r.get('escaped') else ''}{r['ms']:.0f} ms)")
        elif engaged:
            label, Hs, i, why = self.dis.choose(H)
            self.log(f"reset: hook at {np.round(pose6(H), 1)} (mm, deg; eyelet frame): {label} from waypoint {i} "
                     f"({len(Hs)} to go; rule: {why})")
        if engaged:
            poses = [self.T_true @ h @ D.inv_tf(self.T_fh) for h in Hs]
            if a.reset_table_mm >= 0:  # exact: the whole arm at the joints the robot will run (path_low)
                low = self.path_low(poses)
                if low < a.reset_table_mm and a.table_escape and self.planner is not None:
                    self.log(f"reset: the path would bring the arm {low:.0f} mm from the table (limit "
                             f"{a.reset_table_mm:g} mm): table escape")
                    esc = self.table_escape(H, a.reset_table_mm)
                    if esc is not None:
                        label, Hs, poses, low = esc
                if low < a.reset_table_mm:
                    return label, False, time.time() - t0, samples, f"the path would bring the arm {low:.0f} mm from the table"
            else:  # the earlier check: the wrist links carried with the flange from the joints of now
                q = self.io.joints()
                low = min(self.clear(q, T) for T in poses[::5] + [poses[-1]])
                if low < a.table_margin - 10.0:
                    return label, False, time.time() - t0, samples, f"the path would bring the arm {low:.0f} mm from the table"
            self.io.escape_floor_mm = self.escape_floor if label.startswith("goal field via") else None
            try:
                smp = self.io.follow_poses(poses, a.reset_mm_s, a.reset_deg_s, "reset")
            finally:
                self.io.escape_floor_mm = None
            samples.append(smp)
        else:
            label = "lift only"
            self.log(f"reset: hook at {np.round(p, 1)} mm, clear of the eyelet: lift only")
        T_up = self.io.flange()
        T_up = D.make_tf(np.eye(3), self.T_true[:3, :3] @ np.array([0.0, 0.0, a.park_mm * 1e-3])) @ T_up
        self.io.move_to(T_up)
        return label, True, time.time() - t0, samples, ""

    def path_low(self, poses, per_pose=False):
        """The table clearance (mm) of the whole arm along flange poses as the reset runs them (follow_poses: timed at
        --reset-mm-s / --reset-deg-s), at the joints the IO's ArmPlanner (or its IK) gives: the lowest, -inf where there
        is no IK (per_pose: each pose's, None where there is no IK).""" 
        a = self.args
        q0 = np.asarray(self.io.joints(), dtype=float)
        prev, t, times = self.io.flange(), 0.0, []
        for T in poses:
            lin = float(np.linalg.norm(T[:3, 3] - prev[:3, 3])) * 1e3
            ang = float(np.degrees(Rotation.from_matrix(prev[:3, :3].T @ T[:3, :3]).magnitude()))
            t += max(lin / a.reset_mm_s, ang / a.reset_deg_s, 1e-3) * 1.25
            times.append(t)
            prev = T
        pl = getattr(self.io, "planner", None)
        if pl is not None:
            qs = pl.path(q0, list(poses), times)
        else:
            qs, q = [], q0
            for T in poses:
                q = self.io.ik(T, q)
                qs.append(q)
                if q is None:
                    break
        if not qs or any(x is None for x in qs):
            return -np.inf if not per_pose else None
        c = np.array([self.clear(x) for x in qs])
        return c if per_pose else float(c.min())

    def table_escape(self, H, limit):
        """Collision avoidance for the reset. The goal field plans on the CAD alone; low by the eyelet with the hook
        pitched past horizontal its path keeps the A6 housing millimetres off the table (2026-12-11: 6-8 mm, where
        the elbow's whole self-motion gains < 1 mm but the hook turned 10 deg back about its own y gains 40). So:
        via poses, the hook turned about its own x, y or z axis by ESCAPE_DEG either way and/or lifted ESCAPE_LIFT_MM
        (eyelet z), each kept if the arm there is limit + 5 mm clear; the smallest change (deg + mm) first, each
        planned through the planner's plan_via (the straight move CAD-checked, then the goal field from the via pose)
        and checked along the whole path (path_low): the first that keeps `limit` is the reset, (label, Hs, poses,
        low); none in --escape-tries: None (the operator, as before)."""
        a = self.args
        q0 = np.asarray(self.io.joints(), dtype=float)
        pl = getattr(self.io, "planner", None)
        T_hf = D.inv_tf(self.T_fh)

        def clear_at(Hv):
            T = self.T_true @ Hv @ T_hf
            q = pl.path(q0, [T], [2.0])[0] if pl is not None else self.io.ik(T, q0)
            return -np.inf if q is None else self.clear(q)

        t0, cands, c_now = time.time(), [], self.clear(q0)
        for lift in ESCAPE_LIFT_MM:
            Hl = H.copy()
            Hl[2, 3] += lift * 1e-3
            turns = [(0, 0.0)] + [(ax, sg * d) for ax in range(3) for d in ESCAPE_DEG for sg in (1.0, -1.0)]
            for ax, d in turns:
                if lift == 0 and d == 0.0:
                    continue
                Hv = Hl.copy()
                Hv[:3, :3] = Hl[:3, :3] @ Rotation.from_rotvec(np.deg2rad(d) * np.eye(3)[ax]).as_matrix()
                c = clear_at(Hv)
                if c >= limit + 5.0:
                    cands.append((abs(d) + lift, -c, ax, d, lift, Hv))
        cands.sort(key=lambda x: (x[0], x[1]))
        tried = 0
        for _, nc, ax, d, lift, Hv in cands[:a.escape_tries]:
            tried += 1
            r = self.planner.plan_via(pose6(H), pose6(Hv))
            if not r.get("ok"):
                continue
            Hs = [D.pose_tf(p[:3], p[3:]) for p in r["dense"]]
            poses = [self.T_true @ h @ T_hf for h in Hs]
            c = self.path_low(poses, per_pose=True)
            if c is None:
                continue
            # the move to the via pose may start below the limit (the arm is there now) but never goes lower than now;
            # from the via pose on, the limit holds
            n_pre = max(1, int(np.ceil(np.abs(pose6(Hv) - pose6(H)).max() / 0.5)))
            low = float(c[n_pre:].min()) if len(c) > n_pre else float(c.min())
            if low >= limit and float(c[:n_pre].min()) >= min(limit, c_now) - 1.0:
                # the FRI check's floor for this move (kuka_hook_fri._check_table): its path starts at the COMMANDED
                # joints, under impedance 1-2 mm above where the arm is (2026-12-11: 8.4 vs 7.0 mm refused)
                self.escape_floor = min(float(c.min()), c_now) - 1.5
                what = " ".join(x for x in (f"{'xyz'[ax]} {d:+.0f} deg" if d else "", f"lift {lift:g} mm" if lift else "") if x)
                self.log(f"table escape: via the hook turned / lifted ({what}; {-nc:.0f} mm clear there), then the goal "
                         f"field: {r['segments']} segment(s), {len(Hs)} poses, >= {r['min_mm']:.2f} mm clear of the CAD, "
                         f">= {low:.0f} mm above the table ({tried} tried, {time.time() - t0:.1f} s)")
                return f"goal field via ({what})", Hs, poses, low
        self.log(f"table escape: none found ({len(cands)} via poses clear of the table, {tried} planned, "
                 f"{time.time() - t0:.1f} s)")
        return None

    def safe_reset(self, start_check=False):
        """reset() with the operator for whatever goes wrong; (label, ok, s, samples, the operator's answer). A reset
        cut off by the FRI session leaving commanding is run again (from where the arm is) once the session is back."""
        for attempt in range(3):
            try:
                label, ok, dt, smp, why = self.reset(start_check)
            except D.RobotFault as e:
                label, ok, dt, smp, why = "fault", False, 0.0, [], str(e)
            if ok or self.io.commanding():
                break
            self.ensure_connected()
        ans = "go"
        if not ok:
            ans = self.operator(f"reset failed ({why}): take the hook out of the eyelet by hand and leave the arm clear")
            self.ensure_connected()
            if ans == "quit":
                self.quit = True
        return label, ok, dt, smp, ans

    # ---- the wrench limit: back off, hold, wait
    def pause(self, steps, why):
        """The wrench guard tripped: back off --pause-backoff-mm along the reverse of the last motion (the hook's
        origin), hold there (compliantly: Cartesian impedance), and wait for the operator. Returns 'go' (carry on:
        the reset takes the hook out, then the next trial), 'skip' or 'quit'."""
        a = self.args
        try:
            T_now = self.io.flange()
            prev = [s["T_bf"] for s in steps if "T_bf" in s]
            T_prev = np.asarray(prev[-1]) if prev else None
            if T_prev is not None:
                d = np.linalg.norm((T_prev @ self.T_fh)[:3, 3] - (T_now @ self.T_fh)[:3, 3]) * 1e3
                if d > 0.2:
                    T_back = D.interp_tf(T_now, T_prev, min(1.0, a.pause_backoff_mm / d))
                    self.io.move_to(T_back)
                    self.log(f"PAUSE: {why}; backed off {min(d, a.pause_backoff_mm):.1f} mm along the last motion")
                else:
                    self.log(f"PAUSE: {why}; the last motion is too short to back off along: holding")
        except D.RobotFault as e:
            self.log(f"PAUSE: {why}; backing off failed ({e}): holding")
        if self.live is not None:
            self.live.say(f"PAUSED: {why}")
        return self.operator(f"wrench limit ({why}): the arm holds. Enter: take the hook out (model-based reset) and "
                             "go on; s: the same, this trial marked skipped; q: stop")

    # ---- a trial
    def trial(self, k, case, z):
        a, pol, T_fh, T_true = self.args, self.pol, self.T_fh, self.T_true
        pos0, quat0, err = z["pos"][case], z["quat"][case], z["err"][case] * a.error_scale
        T_base_bel = T_true @ D.inv_tf(D.error_tf(err))
        T_bel_hook0 = D.make_tf(Rotation.from_quat(quat0, scalar_first=True).as_matrix(), np.asarray(pos0) * 1e-3)
        T_start = T_base_bel @ T_bel_hook0 @ D.inv_tf(T_fh)
        T_lift = D.stations(T_base_bel, T_bel_hook0, T_fh, [(0, 0, 0)], a.lift_mm)[0]
        p0, r0 = D.pose_mm_deg(T_bel_hook0)
        rec = {"trial": k, "case": int(case), "belief_error": np.round(err, 3).tolist(),
               "start_bel_mm_deg": np.round([*p0, *r0], 2).tolist(), "wall_start": time.strftime("%H:%M:%S")}
        if self.live is not None:
            self.live.belief(T_base_bel)
        self.log(f"\n=== episode {k} (eval case {case}): belief error {np.round(err, 1)} (mm, deg); start in bel "
                 f"{np.round(p0, 1)} mm, {np.round(r0, 1)} deg")
        if a.confirm_each and input("  run this trial? [Y/n] ").strip().lower() == "n":
            return {**rec, "outcome": "skipped by the operator", "success": False}
        if "start_clear_mm" in z and z["start_clear_mm"][case] < a.start_clear_mm:  # the set's own CAD check (Warp)
            self.log(f"the start is {z['start_clear_mm'][case]:.1f} mm from the real eyelet (< {a.start_clear_mm:g}): skipped")
            return {**rec, "outcome": "skipped: start in contact with the eyelet", "success": False}
        label, ok, dt, ssmp, ans = self.safe_reset(start_check=True)
        rec.update(start_reset=label, start_reset_ok=ok, start_reset_s=dt)
        if ans != "go":
            return {**rec, "outcome": "start disassembly failed", "success": False}
        q_start = self.io.ik(T_start, self.io.joints())  # exact at the start; the flange-carried estimate from an arm
        start_low = self.clear(q_start) if q_start is not None else self.clear(self.io.joints(), T_start)  # parked
        if self.table is not None and start_low < a.table_margin:  # far off gave 0-6 mm for 73-77 (2026-11-03)
            self.log("the start would hold the arm within the table margin: skipped")
            return {**rec, "outcome": "skipped: start near the table", "success": False}
        match = D.model_match(a, self.log)
        while True:
            try:
                self.io.move_to(T_lift)
                if self.io.planner is not None:  # --arm-plan: the elbow to the arm angle with most margin ahead
                    D.reconfigure(self.io, self.io.planner, T_lift, D.path_ahead(pol, T_base_bel, T_fh, T_lift, T_start),
                                  self.log)
                self.io.move_to(T_start)
                if match is not None:
                    misses = match.approach(self.io, T_start)
                    rec["approach_miss"] = np.round(misses, 2).tolist()
                    self.log(f"approach: landed {misses[0][0]:.1f} mm, {misses[0][1]:.2f} deg from the start; "
                             f"{len(misses) - 1} re-send(s), now {misses[-1][0]:.1f} mm, {misses[-1][1]:.2f} deg "
                             f"(corr {np.round(match.c[:3], 1)} mm {np.round(match.c[3:], 2)} deg)")
                break
            except D.TableCollision as e:
                self.log(f"the approach would hit the table ({e}): skipped")
                return {**rec, "outcome": f"skipped: {e}", "success": False}
            except D.RobotFault as e:
                if not self.io.commanding():  # the session left commanding: wait for LBRServer, approach again
                    self.ensure_connected()
                    continue
                ans = self.operator(f"the approach failed ({e})")
                self.ensure_connected()
                if ans != "go":
                    self.quit |= ans == "quit"
                    return {**rec, "outcome": f"approach failed: {e}", "success": False}
        wm = D.WrenchModel(sign=a.wrench_sign)
        if a.wrench_gcorr:
            wm.load_gcorr(a.wrench_gcorr)
        size, ok, smp0 = D.tare(self.io, wm, a.tare_max)
        if not ok:
            ans = self.operator("tare refused: " + ("no samples" if size is None else
                                                    f"{size[0]:.2f} N, {size[1]:.3f} N m at the start (contact?)"))
            self.quit |= ans == "quit"
            return {**rec, "outcome": "tare refused", "success": False}
        dp, dr = D.pose_mm_deg(D.inv_tf(T_start @ T_fh) @ self.io.flange() @ T_fh)
        rec.update(tare_n=size[0], tare_nm=size[1], start_err_mm=float(np.linalg.norm(dp)),
                   start_err_deg=float(np.linalg.norm(dr)))
        self.log(f"tare: residual {size[0]:.2f} N, {size[1]:.3f} N m; the hook sits {np.linalg.norm(dp):.1f} mm, "
                 f"{np.linalg.norm(dr):.1f} deg from where it was sent")
        if np.linalg.norm(dp) > D.START_TOL[0] or np.linalg.norm(dr) > D.START_TOL[1]:
            ans = self.operator(f"start check failed (limit {D.START_TOL[0]} mm, {D.START_TOL[1]} deg)")
            self.quit |= ans == "quit"
            return {**rec, "outcome": "start check failed", "success": False}
        self.io.min_table_mm = self.clear(self.io.joints())
        t0 = time.time()
        if self.live is not None and hasattr(self.live, "trial"):   # the viewer's trial timer (2026-12-13)
            self.live.trial({"idx": int(k), "t0": t0, "limit": a.trial_s, "end": None, "ok": None, "reason": None})
        if self.est is not None:
            end, steps, chunks, info = S.explore_episode(
                pol, self.io, T_fh, T_base_bel, wm, self.guard, a.max_steps, smp0, self.est, self.est_cfg, case, self.log,
                self.table, match, self.live, T_true,
                S.plot_paths(self.out, f"trial_{k:03d}", f"trial {k} (eval case {case}): belief error {np.round(err, 1)} "
                             "(x, y, z mm, rotation vector deg)", self.est_cfg))
            rec.update(S.est_record(info))
        else:
            end, steps, chunks = D.run_episode(pol, self.io, T_fh, T_base_bel, wm, self.guard, a.max_steps, smp0,
                                               None, self.log, self.table, match,
                                               deadline=None if a.trial_s is None else time.time() + a.trial_s)
        paused = None
        if end.startswith(("guard: force", "guard: torque")):
            paused = self.pause(steps, end)
        seated, seat, rot, link = pol.judge(D.inv_tf(T_true) @ self.io.flange() @ T_fh)
        declared = end == "declared done"
        rec.update(end=end, steps=sum("n_samples" in s for s in steps), policy_s=time.time() - t0, declared=declared,
                   seated=bool(seated), seat_mm=seat, rotation_deg=rot, linking=link,
                   peak_force=max([s.get("peak_force", 0.0) for s in steps] + [0.0]),
                   peak_torque=max([s.get("peak_torque", 0.0) for s in steps] + [0.0]),
                   min_table_mm=float(self.io.min_table_mm),
                   table_limited=sum(bool(s.get("table_changed", False)) for s in steps))
        if declared:
            try:
                rec["pull_caught"], rec["pull_moved_mm"], rec["pull_fz_n"] = D.pull_test(self.io, wm, T_fh)
            except D.RobotFault as e:
                rec["pull_caught"], rec["pull_error"] = None, str(e)
        rec["success"] = bool(declared and rec.get("pull_caught"))
        rec["outcome"] = "assembled" if rec["success"] else ("declared, not caught" if declared else end)
        if self.live is not None and hasattr(self.live, "trial"):
            self.live.trial({"idx": int(k), "t0": t0, "limit": a.trial_s, "end": t0 + rec["policy_s"],
                             "ok": rec["success"], "reason": str(rec["outcome"])[:60]})
        if paused is not None:
            rec.update(paused=end, pause_answer=paused)
            self.quit |= paused == "quit"
        if not rec["success"] and end.startswith("robot fault") and not self.io.commanding():
            rec["outcome"] = f"interrupted: the FRI session left commanding ({end})"  # not the policy's: rerun it
        self.log(json.dumps(rec, default=float))
        label, ok, dt, rsmp, _ = self.safe_reset()
        rec.update(reset=label, reset_ok=ok, reset_s=dt, wall_end=time.strftime("%H:%M:%S"))
        rs = {f"{n}_{f}": np.concatenate([s[f] for s in smp]) for n, smp in (("reset", rsmp), ("start_reset", ssmp))
              if smp for f in ("t", "T", "raw")}
        np.savez(self.out / f"episode_{k:03d}.npz",
                 **{f: np.array([s[f] for s in steps]) for f in ("T_bf", "q", "x", "action", "w_hook", "wall")},
                 **({f"chunk_{f}": np.concatenate([c[f] for c in chunks]) for f in ("t", "T", "raw", "w_hook", "step")}
                    if chunks else {}),
                 **rs, **S.episode_arrays(steps), T_base_bel=T_base_bel, T_true=T_true, T_fh=T_fh, tare=wm.tare,
                 gcorr=wm.gcorr if wm.gcorr is not None else np.zeros((0, 6)),
                 g0_F=wm.g0_F if wm.g0_F is not None else np.zeros(0), corr=D.corr_array(steps))
        return rec

    def save(self, done):
        a = self.args
        n = len(self.records)
        ran = [r for r in self.records if not str(r.get("outcome", "")).startswith(("skipped", "tare", "start check",
                                                                                    "approach", "interrupted"))]
        k = sum(r["success"] for r in ran)
        lo, hi = wilson(k, len(ran))
        ok_s = [r["policy_s"] for r in ran if r["success"]]
        summary = {"done": done, "trials": n, "ran": len(ran), "assembled": k,
                   "success_rate": k / len(ran) if ran else None, "wilson95": [lo, hi],
                   "declared": sum(bool(r.get("declared")) for r in ran),
                   "seated": sum(bool(r.get("seated")) for r in ran),
                   "policy_s_median_success": float(np.median(ok_s)) if ok_s else None,
                   "outcomes": {o: sum(r["outcome"] == o for r in self.records)
                                for o in sorted({r["outcome"] for r in self.records})},
                   "settings": {k_: (str(v) if isinstance(v, Path) else v) for k_, v in vars(a).items()}}
        (self.out / "summary.json").write_text(json.dumps({"summary": summary, "trials": self.records}, indent=1,
                                                          default=float))
        with open(self.out / "trials.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in self.records:
                w.writerow({k_: (json.dumps(v) if isinstance(v, list) else v) for k_, v in r.items()})
        return summary

    def publish_tally(self):
        """The success tracker: a tally beside the live estimate plot (live_tally.json: kuka_hook_smc.draw_plot draws
        it, and the last plot is redrawn now so it shows at once) and in the Newton viewer (kuka_hook_live tally)."""
        recs = self.records
        ran = [r for r in recs if not str(r.get("outcome", "")).startswith(("skipped", "tare", "start check",
                                                                              "approach", "interrupted"))]
        k = sum(bool(r.get("success")) for r in ran)
        lo, hi = wilson(k, len(ran))
        sym = lambda r: ("P" if r.get("paused") else "Y" if r.get("success") else  # noqa: E731
                         "-" if r not in ran else "n")
        t = {"run": self.out.name, "assembled": k, "ran": len(ran), "trials": len(recs),
             "rate": (k / len(ran)) if ran else None, "ci": [lo, hi] if ran else [None, None],
             "paused": sum(bool(r.get("paused")) for r in recs), "skipped": len(recs) - len(ran),
             "last": [sym(r) for r in recs[-15:]], "time": time.strftime("%H:%M:%S")}
        if self.live is not None:
            self.live.tally(t)
        if self.est_cfg is not None and getattr(self.est_cfg, "live_plot", None):
            try:
                path = S.tally_path(self.est_cfg.live_plot)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(t))
                tmp.replace(path)
                if self.est is not None and S.LAST_PLOT is not None:
                    self.est.plot(S.LAST_PLOT)
            except OSError:
                pass

    def run(self):
        a = self.args
        z = np.load(a.eval_set)
        cases = list(a.cases)
        self.log(f"campaign: {len(cases)} trials, eval cases {cases[0]}..{cases[-1]} of {a.eval_set.name}, belief "
                 f"error x{a.error_scale}; policy {a.policy}; out {self.out}")
        self.log(f"mount {a.flange_to_hook}; success {a.success_flange}; reset: " + (
            "goal-field plan on the CAD (hook_disassembly_planner)" if a.reset_planner == "goalfield" else
            f"{a.sw_assembly}'s disassembly ({', '.join(self.dis.paths)})"))
        if not a.yes and input(f"  LBRServer in {a.control_mode} on the smartPAD, the cell clear? start [y/N] ").strip().lower() != "y":
            return
        self.est, self.est_cfg = S.start(a, self.log)  # its warm-up before the session, not while the arm holds
        if a.reset_planner == "goalfield":
            if HP is None:
                raise SystemExit("--reset-planner goalfield needs hook_disassembly_planner.py next to this script")
            self.planner = HP.Client(self.log)
        if self.est_cfg is not None:  # --assembler field plans with the same planner process
            self.est_cfg.planner = self.planner
        self.connect()
        self.publish_tally()  # 0 / 0: the tracker starts over with this run
        try:
            H = self.hook_now()
            self.log(f"the hook at {np.round(pose6(H), 1)} (mm, deg; eyelet frame); the arm "
                     f"{self.clear(self.io.joints()):.0f} mm above the table")
            for k, case in enumerate(cases):
                if self.quit or self.typed_quit():
                    break
                self.ensure_connected()
                rec = self.trial(k, case, z)
                self.records.append(rec)
                with open(self.out / "trials.jsonl", "a") as f:
                    f.write(json.dumps(rec, default=float) + "\n")
                s = self.save(done=False)
                self.publish_tally()
                self.log(f"--- after {len(self.records)} trial(s): {s['assembled']} / {s['ran']} assembled")
        finally:
            s = self.save(done=True)
            lo, hi = s["wilson95"]
            self.log(f"\n=== campaign: {s['assembled']} / {s['ran']} assembled ({s['ran'] and 100 * s['assembled'] / s['ran']:.0f}%, "
                     f"95% CI {100 * lo:.0f}-{100 * hi:.0f}%); outcomes {s['outcomes']}; {self.out}")
            self.io.close() if hasattr(self, "io") else None
            self.est.close() if self.est is not None else None
            self.planner.close() if self.planner is not None else None
            self.logf.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", type=Path, default=D.BULK / "policy_T20z_k.npz")
    p.add_argument("--flange-to-hook", type=float, nargs=6, required=True, help="KUKA mm, deg (calibrated)")
    p.add_argument("--success-flange", type=float, nargs=6, required=True, help="KUKA mm, deg (calibrated)")
    p.add_argument("--eval-set", type=Path, default=D.BULK.parent / "bench_nominal" / "eval_set_T20z_500.npz")
    p.add_argument("--cases", type=D.parse_cases, default=D.parse_cases("0-99"), help="the trials' start poses")
    p.add_argument("--error-scale", type=float, default=0.0, help="times each case's belief error (0: exact)")
    p.add_argument("--max-steps", type=int, default=150)
    p.add_argument("--trial-s", type=float, help="the trial's time limit, s (wall clock, from the policy's or the exploration's "
                   "start): no step starts after it (outcome timeout); default none")
    p.add_argument("--force-limit", type=float, default=250.0)
    p.add_argument("--torque-limit", type=float, default=30.0)
    p.add_argument("--tare-max", type=float, nargs=2, default=[25.0, 10.0], metavar=("N", "NM"))
    p.add_argument("--wrench-sign", type=float, default=1.0)
    p.add_argument("--wrench-gcorr", type=Path, default=None,
                   help="gravity correction of the hook wrench (fit_hook_gcorr.py json), applied after each start tare")
    p.add_argument("--joint-margin", type=float, default=D.JOINT_MARGIN_DEG)
    p.add_argument("--table-mm", type=float, default=33.0)
    p.add_argument("--table-mode", choices=["none", "clamp", "project", "stop"], default="project")
    p.add_argument("--table-margin", type=float, default=30.0)
    p.add_argument("--collision-mm", type=float, default=10.0,
                   help="refuse any commanded path (approach, chunk, reset) whose joint path brings a link or the hook "
                        "this close to the table: the trial is skipped (a reset asks the operator); < 0: off")
    p.add_argument("--arm-points", type=Path, default=D.ARM_POINTS)
    p.add_argument("--lift-mm", type=float, default=D.LIFT_MM, help="the station above each start (bel z)")
    p.add_argument("--start-clear-mm", type=float, default=3.0, help="skip a case whose start is closer than this to the "
                   "real eyelet (the eval set's start_clear_mm: the CAD separation at the start, where it has one)")
    p.add_argument("--park-mm", type=float, default=60.0, help="lift after the reset (eyelet z)")
    p.add_argument("--reset-table-mm", type=float, default=-1.0,
                   help="the reset's table check, exact (every link at the joints the robot will run): refused below this "
                        "many mm; < 0 (default): the earlier check (wrist links carried with the flange, --table-margin - 10)")
    p.add_argument("--table-escape", action="store_true", help="a reset the table check refuses is re-planned through a "
                   "via pose (the hook turned about its own axes / lifted) that clears the table (table_escape; needs "
                   "--reset-table-mm >= 0 and the goal-field planner)")
    p.add_argument("--escape-tries", type=int, default=12, help="table_escape: via poses planned at most")
    p.add_argument("--reset-mm-s", type=float, default=20.0)
    p.add_argument("--reset-deg-s", type=float, default=20.0)
    p.add_argument("--sw-assembly", default="hook_v6", help="sunrise-wrapper assembly_config.json entry")
    p.add_argument("--table-barrier", action="store_true", help="kuka_hook_deploy.TABLE_BARRIER (2026-12-12): below the "
                   "table margin each chunk must climb half way back to it, plus the planned-vs-realized shortfall learned "
                   "in the episode; an action that cannot is replaced by a straight lift (the corners' table skips)")
    p.add_argument("--policy-envelope", type=Path, help="the policy's training envelope (json lo / hi / margin of the hook "
                   "in the belief frame): a step leaving it is undone instead (kuka_hook_deploy.ENVELOPE)")
    p.add_argument("--reset-planner", choices=["goalfield", "sunrise"], default="goalfield",
                   help="the reset: goalfield (default; hook_disassembly_planner: a maximum-clearance path out, planned "
                        "on the CAD through the goal field) or sunrise (the hook_v6 disassembly trajectories)")
    p.add_argument("--pause-backoff-mm", type=float, default=3.0, help="on the wrench limit: back off this far, hold, "
                                                                       "wait for the operator")
    p.add_argument("--confirm-each", action="store_true", help="ask before each trial")
    p.add_argument("--no-prompt", action="store_true", help="stop the campaign where it would ask the operator")
    p.add_argument("--yes", action="store_true", help="skip the start confirmation")
    p.add_argument("--live-view", default="127.0.0.1:6009", help="to kuka_hook_newton_view.py (off: don't)")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--model-match", action="store_true", help="each chunk sent shifted so the arm settles as the training spring did (kuka_hook_deploy.ModelMatch)")
    p.add_argument("--arm-plan", action="store_true", help="steer the arm angle off the joint limits, the wrist "
                   "singularity and the table along every streamed path (kuka_hook_deploy.ArmPlanner); else it is held")
    S.add_args(p, contact_n=6.0, sigma=1.0, robust=4.0, axes="xyz")  # the robot: kuka_hook_smc CONTACT LABELS
    F.add_fri_args(p)
    a = p.parse_args()
    if a.table_barrier:
        D.TABLE_BARRIER = {"recover": 0.5, "ema": 0.5, "lift": True, "hard_mm": float(a.collision_mm)}
        print(f"table barrier on: {D.TABLE_BARRIER}")
    if a.policy_envelope:
        D.ENVELOPE = D.load_envelope(a.policy_envelope)
        print(f"policy envelope {a.policy_envelope}: lo {np.round(D.ENVELOPE['lo'], 1).tolist()} hi "
              f"{np.round(D.ENVELOPE['hi'], 1).tolist()} (mm / deg, with the margin)", flush=True)
    Campaign(a).run()


if __name__ == "__main__":
    main()

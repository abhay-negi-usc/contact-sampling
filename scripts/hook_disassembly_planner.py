#!/usr/bin/env python3
"""Model-based disassembly of the hook: a collision-free, maximum-clearance path from wherever the hook is (eyelet
frame) out to a free exit pose, planned on the CAD through the goal field (goal_field.py), not a replayed trajectory.

The goal field holds, for every collision-free pose of the hook about the eyelet on a 1 mm / 1 deg grid (206 M nodes),
V = the largest worst-case separation any path to the pre-assembly pose can keep, and moves that keep it. Following it
from two poses gives two maximum-clearance paths into the eyelet; they meet (at the latest at the pre-assembly pose),
so from the hook's pose H to the exit pose E:

    connect  H (and E) to the best of its 64 surrounding grid nodes: max of min(V, clearance of the straight segment)
    follow   the field from H's node until it meets E's path, then E's path backwards to E: out the way the
             field's widest route comes in (a hook already seated first drops 3 mm to the pre-assembly pose)
    shortcut straight segments that stay at least (predicted clearance - --tol) clear (validate_goal_field.shortcut)
    check    the exact mesh separation densely along the result (hook_warp_contact on the GPU); refused if any
             point is in contact (< --min-clear-mm)

E defaults to the reference path's first pose, ~(-42, -2, 25) mm pitched 72 deg, free with 1.84 mm to spare at the
gate; the campaign then lifts the hook --park-mm straight up. Poses are (x, y, z mm, rotation vector deg) of the hook
in the eyelet frame (CAD frames: the identity is the hook seated, as config/calibration.yaml's hook_v7 calibration).

    python hook_disassembly_planner.py plan X Y Z RX RY RZ        # one plan, printed (mujoco_env)
    python hook_disassembly_planner.py serve                      # JSON lines on stdin / stdout (Client below)
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
FIELD = Path(os.environ.get("HOOK_GOAL_FIELD", "/home/rp/abhay_ws/sim_local/goal_field_compact.npz"))
MUJOCO_PY = "/home/rp/miniconda3/envs/mujoco_env/bin/python"
EXIT = np.array([-42.0, -2.0, 25.0, -5.0, 72.0, 0.0])  # the reference path's first pose, on the grid


class Planner:
    def __init__(self, field=FIELD, exit_pose=EXIT, step=0.25, tol=0.3, min_clear=0.05, log=print):
        import validate_goal_field as vg
        from goal_field import GoalField
        t0 = time.time()
        vg._field = GoalField.load_compact(field)
        vg.use_warp()
        self.vg, self.F = vg, vg._field
        self.exit, self.step, self.tol, self.min_clear = np.asarray(exit_pose, float), step, tol, min_clear
        cE, sE = self.connect(self.exit)
        if cE is None:
            raise RuntimeError(f"the exit pose {self.exit} is not connected to the field")
        self.path_E, self.clear_E = self.F.follow(cE), sE
        self.index_E = {tuple(np.round(p).astype(int)): k for k, p in enumerate(self.path_E)}
        log(f"disassembly planner: goal field {field.name} ({len(self.F.V)} nodes) in {time.time() - t0:.1f} s; exit "
            f"{self.exit.tolist()} reaches the eyelet in {len(self.path_E) - 1} grid steps, >= {sE:.2f} mm clear")

    def connect(self, start):
        """The best of the 64 grid nodes around start: (node, min(V, segment clearance)) or (None, -inf)."""
        vg = self.vg
        from build_separation_field import CORNERS
        base = np.floor(start).astype(np.int64)
        cands = [(c, v) for c in base + CORNERS if (v := self.F.value_mm(c)) is not None]
        if not cands:
            return None, -np.inf
        seg = vg.segments_min(np.repeat(np.asarray(start, float)[None], len(cands), 0),
                              np.array([c for c, _ in cands], float), self.step)
        score = np.minimum([v for _, v in cands], seg)
        k = int(np.argmax(score))
        return cands[k][0], float(score[k])

    def escape(self, start, sep_now, reach_mm=4, reach_deg=3, keep=64):
        """A hook in contact (as seated: the wire in the crook) has no free grid node beside it. The nearest free,
        connected nodes within reach_mm / reach_deg, scored by min(V, clearance of the straight move there), the move
        allowed to start in contact but never to go deeper than the hook already is (by 0.3 mm): (node, score)."""
        vg = self.vg
        base = np.round(start).astype(np.int64)
        r = np.arange(-reach_mm, reach_mm + 1)
        a = np.arange(-reach_deg, reach_deg + 1)
        off = np.array(np.meshgrid(r, r, r, a, a, a, indexing="ij")).reshape(6, -1).T
        d = np.linalg.norm(np.hstack([off[:, :3], off[:, 3:] * vg.LEVER_MM_PER_DEG]), axis=1)
        order = np.argsort(d)
        cands = []
        for k in order:
            c = base + off[k]
            v = self.F.value_mm(c)
            if v is not None:
                cands.append((c, v, d[k]))
                if len(cands) >= keep:
                    break
        if not cands:
            return None, -np.inf
        ends = np.array([c for c, _, _ in cands], float)
        pts = [vg.densify(np.asarray(start, float), e, self.step, include_end=True) for e in ends]
        sep = vg._sep(np.vstack(pts))
        splits = np.cumsum([len(q) for q in pts])[:-1]
        floor = min(sep_now, 0.0) - 0.3
        best, best_score = None, -np.inf
        for (c, v, dist), sp in zip(cands, np.split(sep, splits)):
            body = sp[len(sp) // 3:]                  # the last two thirds must be clear: it has left the contact
            if sp.min() < floor or body.min() <= 0:
                continue
            score = min(v, float(body.min())) - 0.05 * dist
            if score > best_score:
                best, best_score = c, score
        return best, best_score

    def search(self, H, sep_now, budget_s=30.0, batch=96, step=2.0, clear=0.2, reach=(30.0, 30.0, 30.0, 35.0, 35.0, 35.0),
               seed=0):
        """Where the field is out of reach (the hook twisted or displaced beyond the field's tube, or wedged in
        contact): a CAD-checked search tree (RRT, batched on the GPU) grown from the hook's pose until one of its
        poses connects to the field (connect(): min(V, segment clearance) > clear). Edges are straight in (x, y, z,
        rotation vector) and checked densely; an edge leaving the start may begin in contact but never go deeper,
        every other point keeps `clear` mm. Targets: the field's path from the exit (its tube, jittered), the exit,
        and random poses within `reach` (mm, deg) of the hook. Returns (poses from H to the connecting pose, node,
        score) or (None, None, -inf)."""
        vg = self.vg
        rng = np.random.default_rng(seed)
        W = np.array([1, 1, 1] + [vg.LEVER_MM_PER_DEG] * 3)
        X, parent, nsep = [np.asarray(H, float)], [-1], [sep_now]
        tube = np.asarray(self.path_E, float)
        t_end = time.perf_counter() + budget_s
        reach = np.asarray(reach)
        tried = set()
        while time.perf_counter() < t_end and len(X) < 20000:
            u = rng.random(batch)
            tgt = np.where((u < 0.45)[:, None], tube[rng.integers(0, len(tube), batch)] + rng.uniform(-3, 3, (batch, 6)),
                           np.where((u < 0.55)[:, None], self.exit + rng.uniform(-2, 2, (batch, 6)),
                                    X[0] + rng.uniform(-1, 1, (batch, 6)) * reach))
            A = np.array(X)
            d = np.linalg.norm(((tgt[:, None, :] - A[None]) * W), axis=2)
            near = np.argmin(d, axis=1)
            vec = tgt - A[near]
            n = np.linalg.norm(vec * W, axis=1, keepdims=True)
            new = A[near] + vec * np.minimum(1.0, step / np.maximum(n, 1e-9))
            pts = [vg.densify(A[i], b, self.step, include_end=True) for i, b in zip(near, new)]
            sep = vg._sep(np.vstack(pts))
            splits = np.cumsum([len(q) for q in pts])[:-1]
            added = []
            for i, b, sp in zip(near, new, np.split(sep, splits)):
                if nsep[i] < clear:  # still in (measured) contact: each move must leave it, never go deeper
                    ok = sp.min() >= min(nsep[i], 0.0) - 0.05 and sp[-1] >= nsep[i] + 0.1
                else:
                    ok = sp.min() >= clear
                key = tuple(np.round(b, 1))
                if ok and key not in tried:
                    tried.add(key)
                    X.append(b)
                    parent.append(int(i))
                    nsep.append(float(sp[-1]))
                    added.append(len(X) - 1)
            for k in [k for k in added if nsep[k] >= clear][:24]:  # try to join the field from the newest free poses
                c, sc = self.connect(X[k])
                if c is not None and sc > clear:
                    path, j = [], k
                    while j >= 0:
                        path.append(X[j])
                        j = parent[j]
                    return np.array(path[::-1]), c, sc
        return None, None, -np.inf

    def plan(self, H):
        """{ok, poses (n x 6), min_mm, predicted_mm, steps, why, ms} from hook pose H (mm, rotvec deg) to the exit."""
        t0 = time.perf_counter()
        H = np.asarray(H, float)
        vg = self.vg
        sep_now = float(vg._sep(H)[0])
        c, s = self.connect(H)
        escaped, prefix, how = False, H[None], "field"
        if c is None or s <= 0:
            c, s = self.escape(H, sep_now)
            escaped = c is not None
            s = max(s, 0.0) if c is not None else s
            how = "escape + field"
        if c is None:  # beyond the field's tube: search the CAD's free space until the field is in reach
            prefix, c, s = self.search(H, sep_now)
            how = "search + field"
            if c is None:
                return {"ok": False, "why": f"no CAD-free route to the goal field found from the hook (separation here "
                                            f"{sep_now:.2f} mm)", "ms": (time.perf_counter() - t0) * 1e3}
        path_H = self.F.follow(c)
        if path_H is None:
            return {"ok": False, "why": "the hook's node is not connected to the eyelet's free space (a pocket)",
                    "ms": (time.perf_counter() - t0) * 1e3}
        meet = next((i for i, p in enumerate(path_H) if tuple(np.round(p).astype(int)) in self.index_E), None)
        if meet is None:  # a pocket's route ends at the assembled pose: go through the pre-assembly pose
            j = len(self.path_E) - 1
            raw = np.vstack([prefix, path_H, np.array([[0, 0, -3, 0, 0, 0.0]]), self.path_E[:j][::-1], self.exit])
        else:
            j = self.index_E[tuple(np.round(path_H[meet]).astype(int))]
            raw = np.vstack([prefix, path_H[:meet + 1], self.path_E[:j][::-1], self.exit])
        raw = raw[np.r_[True, np.any(np.abs(np.diff(raw, axis=0)) > 1e-9, axis=1)]]
        values = [self.F.value_mm(np.round(p).astype(int)) for p in raw[1:-1]]
        predicted = min([s, self.clear_E] + [v for v in values if v is not None])
        # the start may be (measured) in contact: the leading poses until the first one clear by self.min_clear
        # are the way out of it (each segment may not go deeper than where it starts); the rest is shortcut and must
        # keep self.min_clear everywhere
        node_sep = vg._sep(raw)
        free = np.flatnonzero(node_sep >= max(self.min_clear, 0.2))
        f0 = int(free[0]) if len(free) else len(raw) - 1
        lead, rest = raw[:f0 + 1], raw[f0:]
        lead_ok, first = True, sep_now
        for a_, b_, sa in zip(lead[:-1], lead[1:], node_sep[:f0]):
            m = float(vg.segment_min(a_, b_, self.step))
            first = min(first, m)
            lead_ok &= m >= min(sa, 0.0) - 0.05
        short_rest = vg.shortcut(rest, max(predicted - self.tol, self.min_clear), self.step) if len(rest) > 1 else rest
        short = np.vstack([lead[:-1], short_rest])
        min_mm = float(vg.path_min(short_rest, self.step)) if len(short_rest) > 1 else float(node_sep[-1])
        ok = lead_ok and min_mm >= self.min_clear
        # densified in the checked (x, y, z, rotation vector) coordinates, so a flange path through these poses
        # follows the checked path (a flange interpolation between far waypoints would swing the hook on an arc)
        dense = np.vstack([np.vstack([vg.densify(a_, b_, 0.5) for a_, b_ in zip(short[:-1], short[1:])]), short[-1:]])
        return {"ok": bool(ok), "escaped": escaped, "how": how, "poses": short.tolist(), "dense": dense.tolist(), "min_mm": min_mm, "first_mm": first, "start_sep_mm": sep_now,
                "predicted_mm": float(predicted), "grid_steps": int(len(raw) - 1), "segments": int(len(short) - 1),
                "why": "" if ok else f"dense check {min_mm:.2f} mm (first segment {first:.2f})",
                "ms": (time.perf_counter() - t0) * 1e3}

    def plan_via(self, H, V):
        """plan() from V, after the straight move H -> V (the table escape of kuka_hook_campaign: the goal field plans
        on the CAD alone, and a hook pitched past horizontal low by the eyelet puts the A6 housing on the table, so
        the campaign first turns or lifts the hook to a via pose that clears it). The move may not come closer to the
        CAD than min(H's separation, 0.2 mm) - 0.05 (out of a contact never deeper, from free space never into one);
        the result is plan(V)'s with the move put in front of poses and dense, and via / via_mm added."""
        t0 = time.perf_counter()
        H, V = np.asarray(H, float), np.asarray(V, float)
        vg = self.vg
        sep_now = float(vg._sep(H)[0])
        seg = float(vg.segment_min(H, V, self.step))
        if seg < min(sep_now, 0.2) - 0.05:
            return {"ok": False, "via": V.tolist(), "via_mm": seg, "start_sep_mm": sep_now,
                    "why": f"the move to the via pose comes {seg:.2f} mm from the CAD (start {sep_now:.2f})",
                    "ms": (time.perf_counter() - t0) * 1e3}
        r = self.plan(V)
        r.update(via=V.tolist(), via_mm=seg, start_sep_mm=sep_now, ms=(time.perf_counter() - t0) * 1e3)
        if not r.get("ok"):
            r["why"] = f"from the via pose: {r.get('why')}"
            return r
        r["poses"] = [H.tolist()] + r["poses"]
        r["dense"] = np.vstack([vg.densify(H, V, 0.5), np.asarray(r["dense"], float)]).tolist()
        r["segments"] = int(r["segments"]) + 1
        return r

    def plan_assemble(self, H):
        """{ok, poses, dense (n x 6), min_mm, predicted_mm, how, segments, why, ms}: the ASSEMBLY plan from hook pose
        H (mm, rotvec deg, eyelet frame) to the assembled pose (identity): connect H to the field (or escape a contact,
        or go straight to the exit pose when beyond the field's tube and that move is clear, or search the CAD's free
        space), follow the field to the pre-assembly pose, shortcut (the same clearance rule as plan()), then the
        fixed 3 mm lift into the crook, which ends in resting contact (validate_goal_field.solve's assembly)."""
        t0 = time.perf_counter()
        H = np.asarray(H, float)
        vg = self.vg
        sep_now = float(vg._sep(H)[0])
        c, s = self.connect(H)
        prefix, how, path_H = H[None], "field", None
        if c is None or s <= 0:
            c2, s2 = self.escape(H, sep_now)
            if c2 is not None:
                c, s, how = c2, max(s2, 0.0), "escape + field"
            else:
                c = None
        if c is None:
            seg = float(vg.segment_min(H, self.exit, self.step))
            if seg >= max(self.min_clear, 0.2):
                prefix, path_H, s, how = np.vstack([H, self.exit]), np.asarray(self.path_E, float), min(seg, self.clear_E), "exit + field"
            else:
                prefix, c, s = self.search(H, sep_now)
                how = "search + field"
                if c is None:
                    return {"ok": False, "why": f"no CAD-free route to the goal field found from the hook (separation here "
                                                f"{sep_now:.2f} mm)", "ms": (time.perf_counter() - t0) * 1e3}
        if path_H is None:
            path_H = self.F.follow(c)
            if path_H is None:
                return {"ok": False, "why": "the hook's node is not connected to the eyelet's free space (a pocket)",
                        "ms": (time.perf_counter() - t0) * 1e3}
            path_H = np.asarray(path_H, float)
        PRE, ASM = np.array([0, 0, -3, 0, 0, 0.0]), np.zeros(6)
        raw = np.vstack([prefix, path_H])
        if not np.allclose(raw[-1], ASM):  # the field ends at the pre-assembly pose: the lift follows
            raw = raw if np.allclose(raw[-1], PRE) else np.vstack([raw, PRE])
        else:  # a pocket's route ends at the assembled pose: lift from the pre-assembly pose all the same
            raw = np.vstack([raw[:-1], PRE])
        raw = raw[np.r_[True, np.any(np.abs(np.diff(raw, axis=0)) > 1e-9, axis=1)]]
        values = [self.F.value_mm(np.round(p).astype(int)) for p in raw[1:]]
        predicted = min([s] + [v for v in values if v is not None])
        node_sep = vg._sep(raw)
        free = np.flatnonzero(node_sep >= max(self.min_clear, 0.2))
        f0 = int(free[0]) if len(free) else len(raw) - 1
        lead, rest = raw[:f0 + 1], raw[f0:]
        lead_ok, first = True, sep_now
        for a_, b_, sa in zip(lead[:-1], lead[1:], node_sep[:f0]):
            m = float(vg.segment_min(a_, b_, self.step))
            first = min(first, m)
            lead_ok &= m >= min(sa, 0.0) - 0.05
        short_rest = vg.shortcut(rest, max(predicted - self.tol, self.min_clear), self.step) if len(rest) > 1 else rest
        short = np.vstack([lead[:-1], short_rest, ASM[None]])
        min_mm = float(vg.path_min(short_rest, self.step)) if len(short_rest) > 1 else float(node_sep[-1])
        ok = lead_ok and min_mm >= self.min_clear
        dense = np.vstack([np.vstack([vg.densify(a_, b_, 0.5) for a_, b_ in zip(short[:-1], short[1:])]), short[-1:]])
        return {"ok": bool(ok), "how": how, "poses": short.tolist(), "dense": dense.tolist(), "min_mm": min_mm,
                "first_mm": first, "start_sep_mm": sep_now, "predicted_mm": float(predicted),
                "segments": int(len(short) - 1), "why": "" if ok else f"dense check {min_mm:.2f} mm (first segment {first:.2f})",
                "ms": (time.perf_counter() - t0) * 1e3}


def serve(args):
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    try:
        P = Planner(step=args.step, tol=args.tol, log=lambda m: print(m, file=sys.stderr, flush=True))
        out.write(json.dumps({"ok": True}) + "\n")
    except Exception as e:  # noqa: BLE001
        out.write(json.dumps({"ok": False, "error": repr(e)}) + "\n")
        return
    for line in sys.stdin:
        try:
            r = json.loads(line)
            kind = r.get("kind")
            res = (P.plan_assemble(r["H"]) if kind == "assemble" else P.plan_via(r["H"], r["V"]) if kind == "via"
                   else P.plan(r["H"]))
            out.write(json.dumps(res) + "\n")
        except Exception as e:  # noqa: BLE001
            out.write(json.dumps({"ok": False, "why": repr(e)}) + "\n")


class Client:
    """The planner in a mujoco_env subprocess (the campaign runs in the FRI env, without Warp's geometry)."""

    def __init__(self, log=print, timeout_s=120.0):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("PLANNER_CUDA", "0"), OMP_NUM_THREADS="1")
        self.proc = subprocess.Popen([MUJOCO_PY, "-u", str(Path(__file__).resolve()), "serve"], cwd=str(SCRIPTS),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self.timeout_s, self.log = timeout_s, log
        hello = self._read()
        if not hello or not hello.get("ok"):
            raise RuntimeError(f"the disassembly planner did not start: {hello}")
        log("disassembly planner ready (goal field, CAD check on the GPU)")

    def _read(self):
        import select
        r, _, _ = select.select([self.proc.stdout], [], [], self.timeout_s)
        line = self.proc.stdout.readline() if r else ""
        return json.loads(line) if line else None

    def plan(self, H6):
        self.proc.stdin.write(json.dumps({"H": [float(v) for v in H6]}) + "\n")
        self.proc.stdin.flush()
        return self._read() or {"ok": False, "why": f"no answer in {self.timeout_s:.0f} s"}

    def plan_assemble(self, H6):
        """Planner.plan_assemble in the subprocess: the assembly path from H6 (eyelet frame) to the seat."""
        self.proc.stdin.write(json.dumps({"H": [float(v) for v in H6], "kind": "assemble"}) + "\n")
        self.proc.stdin.flush()
        return self._read() or {"ok": False, "why": f"no answer in {self.timeout_s:.0f} s"}

    def plan_via(self, H6, V6):
        """Planner.plan_via in the subprocess: the straight move H6 -> V6 (CAD-checked), then the plan from V6."""
        self.proc.stdin.write(json.dumps({"H": [float(v) for v in H6], "V": [float(v) for v in V6], "kind": "via"}) + "\n")
        self.proc.stdin.flush()
        return self._read() or {"ok": False, "why": f"no answer in {self.timeout_s:.0f} s"}

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("H", type=float, nargs=6)
    p.add_argument("--assemble", action="store_true", help="the assembly plan (to the seat) instead of the exit")
    s = sub.add_parser("serve")
    for q in (p, s):
        q.add_argument("--step", type=float, default=0.25, help="dense check step, mm / deg")
        q.add_argument("--tol", type=float, default=0.3, help="shortcut: allowed loss of clearance, mm")
    a = ap.parse_args()
    if a.cmd == "serve":
        return serve(a)
    P = Planner(step=a.step, tol=a.tol)
    r = P.plan_assemble(a.H) if a.assemble else P.plan(a.H)
    np.set_printoptions(precision=2, suppress=True, linewidth=140)
    print({k: v for k, v in r.items() if k != "poses"})
    if "poses" in r:
        print(np.array(r["poses"]))


if __name__ == "__main__":
    main()

"""Policy-analysis runs of the hook policy in the Newton cell (kuka_hook_newton.py, unmodified), 2026-12-12.
PROBE_WRENCH (env): ''      the policy as deployed
                    'zero'  the policy's wrench input set to 0 every step (no force information)
                    'bias'  a constant wrench added to its input per episode, U(+-) the training bias (4 N, 0.8/0.8/0.2 N m)
The episode files keep the observation the policy actually saw (x) and the true hook wrench (w_hook)."""
import os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
import kuka_hook_deploy as D

MODE = os.environ.get("PROBE_WRENCH", "")
if MODE:
    _orig = D.Policy.wrench_features
    _rng = np.random.default_rng(int(os.environ.get("PROBE_SEED", "0")))
    _state = {"bias": None, "n": 0}

    def wrench_features(self, w):
        if MODE == "zero":
            return np.zeros_like(_orig(self, w))
        if MODE == "bias":
            if _state["bias"] is None:
                _state["bias"] = (_rng.uniform(-1, 1, 6) * np.array([4, 4, 4, 0.8, 0.8, 0.2]))
            return _orig(self, np.asarray(w, float) + _state["bias"])
        raise SystemExit(f"PROBE_WRENCH {MODE!r}?")
    D.Policy.wrench_features = wrench_features
    _orig_run = D.run_episode

    def run_episode(*a, **k):                      # a new bias per episode
        _state["bias"] = None
        return _orig_run(*a, **k)
    D.run_episode = run_episode

import kuka_hook_newton as N

# 2026-12-12 corner tests: PROBE_TABLE_BARRIER=1 turns on D.TABLE_BARRIER (as kuka_hook_campaign --table-barrier);
# PROBE_HARD_TABLE_MM=10 emulates the robot IO's hard table check (FriIO._check_table: a chunk whose joints come within
# that of the table is refused with TableCollision -> "skipped"), which NewtonIO does not have.
if os.environ.get("PROBE_TABLE_BARRIER"):
    D.TABLE_BARRIER = {"recover": 0.5, "ema": 0.5, "lift": True, "hard_mm": float(os.environ.get("PROBE_HARD_TABLE_MM", "10"))}
_HARD = os.environ.get("PROBE_HARD_TABLE_MM")
if _HARD:
    _hard = float(_HARD)
    _orig_move = N.NewtonIO.move_path

    def move_path(self, path, speed=None):
        if speed is None and len(path):
            qs = D.sent_joints(self, self.q, list(path))
            if qs is not None:
                low = min(self.clear(q) for q in qs)
                if low < _hard:
                    raise D.TableCollision(f"chunk: the path would bring the arm {low:.0f} mm from the table (limit {_hard:.0f} mm)")
        return _orig_move(self, path, speed)
    N.NewtonIO.move_path = move_path

if __name__ == "__main__":
    print(f"[probe] wrench intervention: {MODE or 'none'}; table barrier {D.TABLE_BARRIER}; hard table check {_HARD or 'off'}",
          flush=True)
    N.main()

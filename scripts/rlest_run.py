#!/usr/bin/env python3
"""Closed-loop test of contact estimators with the hook RL assembly policy, on eval_hook_rl.py's protocol (its
options pass through): the uncertainty-trained policy explores with action noise for --explore-steps, ONE estimate
from every contact sample so far may replace the belief (--est-min-samples 1 --est-new-samples 1000000000: no
online estimates otherwise), the explored path is retraced (--retrace), and the policy assembles with that belief.

The estimator (--estimator JSON) is built here in place of contact_estimators.ContactEstimator:
  record   saves each case's estimator inputs (robot-frame hook poses, hook-frame wrenches, the belief as the prior)
           and, for offline scoring only, the truth and the true-frame poses; no estimate (the no-update control)
  lookup   each case's estimate from a file (rlest_estimate.py, made offline from record's inputs): it replaces the
           belief when accepted, else the belief stays
  oracle   the truth (the ceiling of a perfect estimate; a diagnostic, never an estimator)
  contact  a contact_estimators.ContactEstimator (its "estimator" config): the earlier contact-manifold methods
Cases are keyed by their index in --eval-set (matched on the belief error). The episodes are deterministic up to
the estimate (same workers, seeds, cases), so lookup and oracle check that each case has the recorded sample count
(--estimator "ref": the record directory); a mismatch keeps the belief and is logged (mismatch.txt).

    python scripts/rlest_run.py CKPT --out-dir DIR --estimator '{"kind": "record", "dir": D}' [eval_hook_rl args]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import contact_estimators
import eval_hook_rl as EV
import hook_rl_env as E


def estimate_now(self, i):
    """hook_rl_env.HookAssemblyBatch.estimate_now, with estimators that see the environment (estimate_case) and
    may decline (None: the belief stays)."""
    k = len(self.rec_pose[i])
    if k < self.est_min_samples:
        return
    t0 = time.perf_counter()
    if hasattr(self.estimator, "estimate_case"):
        out = self.estimator.estimate_case(self, i)
    else:
        out = self.estimator.estimate(*self.recorded(i), *self.believed_in_base(i))
    self.est_time[i] += time.perf_counter() - t0
    if out is not None:
        self.update_belief(i, *out)
    self.est_last[i], self.est_count[i] = k, self.est_count[i] + 1


E.HookAssemblyBatch.estimate_now = estimate_now


def truth_in_base(env, i):
    """The true eyelet's pose in episode i's robot frame (mm, quaternion wxyz)."""
    rt = env.base_rot[i].T
    return rt @ -env.base_pos[i], Rotation.from_matrix(rt).as_quat(scalar_first=True)


class Cases:
    def __init__(self, cfg):
        self.err = np.load(cfg["eval_set"])["err"]
        self.ref = Path(cfg["ref"]) if cfg.get("ref") else None
        self.log = Path(cfg["log"]) if cfg.get("log") else None

    def index(self, env, i):
        d = np.abs(self.err - env.err0[i]).max(1)
        c = int(np.argmin(d))
        assert d[c] < 1e-9, f"no evaluation case with belief error {env.err0[i]}"
        return c

    def check(self, env, i, c):
        """Whether case c reached its estimate with the recorded number of samples."""
        if self.ref is None:
            return True
        k_ref = int(np.load(self.ref / f"case{c:04d}.npz")["k"])
        ok = k_ref == len(env.rec_pose[i])
        if not ok and self.log:
            with open(self.log, "a") as f:
                f.write(f"case {c}: {len(env.rec_pose[i])} samples, recorded {k_ref}\n")
        return ok


class Record(Cases):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.dir = Path(cfg["dir"])
        self.dir.mkdir(parents=True, exist_ok=True)

    def estimate_case(self, env, i):
        c = self.index(env, i)
        poses, wrench = env.recorded(i)
        pp, pq = env.believed_in_base(i)
        tp, tq = truth_in_base(env, i)
        np.savez(self.dir / f"case{c:04d}.npz", case=c, k=len(poses), poses=poses, wrench=wrench, prior_pos=pp,
                 prior_quat=pq, truth_pos=tp, truth_quat=tq, true_poses=np.array(env.rec_true[i]).reshape(-1, 7),
                 step=int(env.steps[i]))
        return None


class Lookup(Cases):
    def __init__(self, cfg):
        super().__init__(cfg)
        z = np.load(cfg["file"])
        self.est = {int(c): (p, q, bool(a)) for c, p, q, a in zip(z["case"], z["pos"], z["quat"], z["accept"])}

    def estimate_case(self, env, i):
        c = self.index(env, i)
        if c not in self.est or not self.check(env, i, c):
            return None
        p, q, accept = self.est[c]
        return (np.asarray(p, float), np.asarray(q, float)) if accept else None


class Oracle(Cases):
    def estimate_case(self, env, i):
        c = self.index(env, i)
        return truth_in_base(env, i) if self.check(env, i, c) else None


KINDS = {"record": Record, "lookup": Lookup, "oracle": Oracle}
_ORIGINAL = contact_estimators.ContactEstimator


def factory(kind, map_path, **cfg):
    if kind == "contact":
        inner = dict(cfg["estimator"])
        return _ORIGINAL(inner.pop("kind"), map_path, **inner)
    return KINDS[kind](cfg)


if __name__ == "__main__":
    contact_estimators.ContactEstimator = factory
    sys.argv[0] = EV.__file__
    EV.main()

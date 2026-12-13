"""Hook assembly with a clearance penalty before the goal: a policy that threads without touching, so that a
free-space (kinematic) certificate can cover its whole approach (LOG.md).

ClearanceBatch is HookAssemblyBatch with:
  - the hook's and eyelet's collision geoms given margin = gap = MARGIN_MM: MuJoCo then reports every pair closer
    than the margin in d.contact, with its distance, but keeps pairs at positive distance inactive (they never enter
    the solver), so the physics is unchanged (check_physics below);
  - every `clear_every` physics substeps, the smallest hook-eyelet contact distance is read (record() is reused as
    the substep hook);
  - per policy step that starts outside the assembled region (so G must be entered without contact):
        reward -= W_TOUCH * [clearance <= 0] + W_CLEAR * clip((MARGIN_MM - clearance) / MARGIN_MM, 0, 1)
Contact inside the goal region (the seat) is free, as before.

Distances come from MuJoCo's convex-part collision (libccd), which reads separated parts closer than they are,
so the penalty errs towards more clearance.
"""

import numpy as np

import hook_rl_env as E


class ClearanceBatch(E.HookAssemblyBatch):
    MARGIN_MM = 1.0
    W_TOUCH = 0.3
    W_CLEAR = 0.3
    CLEAR_EVERY = 5

    def __init__(self, n, **kw):
        super().__init__(n, **kw)
        m = self.m
        self.eyelet_body = m.body("eyelet").id
        ids = np.flatnonzero((m.geom_group == E.COLLISION_GROUP)
                             & np.isin(m.geom_bodyid, [self.hook_body, self.eyelet_body]))
        m.geom_margin[ids] = self.MARGIN_MM * 1e-3
        m.geom_gap[ids] = self.MARGIN_MM * 1e-3
        self.record_every = self.CLEAR_EVERY  # record() below is the substep hook; nothing is recorded
        self._clr = np.full(n, np.inf)
        self.last_clearance = np.full(n, np.inf)

    def record(self, i):
        d = self.d[i]
        nc = d.ncon
        if nc == 0:
            return
        b = self.m.geom_bodyid[d.contact.geom[:nc]]
        sel = (((b[:, 0] == self.hook_body) & (b[:, 1] == self.eyelet_body))
               | ((b[:, 1] == self.hook_body) & (b[:, 0] == self.eyelet_body)))
        if sel.any():
            self._clr[i] = min(self._clr[i], float(d.contact.dist[:nc][sel].min()) * 1e3)

    def step(self, action):
        self._clr = np.full(self.n, np.inf)
        outside = self.hold == 0  # not in G at the start of this step
        obs, reward, done, timeout, info = super().step(action)
        clr = self._clr
        self.last_clearance = clr.copy()
        pen = self.W_TOUCH * (clr <= 0) + self.W_CLEAR * np.clip((self.MARGIN_MM - clr) / self.MARGIN_MM, 0, 1)
        return obs, (reward - pen * outside).astype(np.float32), done, timeout, info


def check_physics(policy, n=16, steps=60, seed=3):
    """Largest pose difference between HookAssemblyBatch and ClearanceBatch rollouts (same starts, same policy)."""
    import torch
    from eval_hook_rl import load_policy
    ac, kw = load_policy(policy)
    dim = ac.norm.mean.shape[0]
    out = []
    for cls in (E.HookAssemblyBatch, ClearanceBatch):
        env = cls(n, seed=seed, auto_reset=False, task="nominal", end_on_success=False,
                  max_delta=np.array(kw.get("max_delta", E.MAX_DELTA)))
        obs = env.reset(level=env.task_level)
        clr = []
        for _ in range(steps):
            with torch.no_grad():
                a = np.clip(ac.mean(ac.norm(torch.as_tensor(obs[:, :dim]))).numpy(), -1, 1)
            obs, *_ = env.step(a)
            if isinstance(env, ClearanceBatch):
                clr.append(env.last_clearance.copy())
        p, q, *_ = env.poses()
        out.append((p, q, np.array(clr)))
    return np.abs(out[0][0] - out[1][0]).max(), np.abs(out[0][1] - out[1][1]).max(), out[1][2]

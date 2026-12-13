#!/usr/bin/env python3
"""Learned probing for the peg and hole: a PPO policy mapping the probes so far to the next one, trained on the
information the probes' contacts carry about the hole's pose (the objective of peg_probe_bench.py's D-optimal
designs), then scored on peg_probe_bench.py's cases by its SMC and grid search.

Environment (GPU, --envs episodes at once): a hole pose drawn uniformly within +-PRIOR_BOUND per episode; --probes
steps of one probe each (a peg_probe.action_lines action, executed as a guarded move against the true hole, the
contact recorded with hook-pose noise --noise, mm and deg per axis).
Observation (the policy's; nothing privileged): per probe slot its action, whether it touched, and the recorded
contact relative to its aim point (/ BACK), zeros for slots still to come, and the step (one-hot): the whole
history, from which the policy has to infer the hole's pose itself (amortised adaptive design, as Foster et al.
2021's deep adaptive design).
Reward: the gain in 0.5 log det of the Fisher information at the true pose (rows whitened by --sigma, tolerance
units, from the prior's precision): the entropy reduction of a Gaussian posterior, the D-optimal objective. The critic
also sees the true pose and the log eigenvalues of the information so far (training only).

PPO: clipped objective, GAE with gamma 1 (a fixed budget of probes), a Gaussian policy with a learned
state-independent std, running observation normalisation. Every --log-every iterations a line of log.jsonl: mean
return (nats), contacts per episode, and the share of episodes whose 5 identifiable directions are all determined to
tolerance (Fisher eigenvalue above 3.84) after 6 probes and after all.

    python scripts/peg_probe_rl.py train --out-dir D --noise 0.3 --sigma 0.33
    python scripts/peg_probe_rl.py score --policy D/policy.pt --bench B.npz --out R.npz
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import peg_probe as P
from peg_probe_bench import IDENTIFIABLE, PRIOR_PRECISION, evaluate
from peg_warp_model import PegWarpModel, _quat_mul
from warp_contact import quat_from_rotvec_deg

SLOT = 8  # action 4, contact 1, recorded contact - aim 3
CHI2_1 = 3.84


class ProbeEnv:
    """Batched probing episodes (module docstring)."""

    def __init__(self, model, n, probes, noise, sigma, seed=0):
        self.m, self.n, self.K, self.noise, self.sigma = model, n, probes, noise, sigma
        self.dev = model.device
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.bound = torch.as_tensor(P.PRIOR_BOUND, dtype=torch.float32, device=self.dev)
        self.F0 = torch.diag(torch.as_tensor(PRIOR_PRECISION, dtype=torch.float32, device=self.dev))
        self.obs_dim, self.priv_dim = probes * SLOT + probes, 6 + len(IDENTIFIABLE)

    def reset(self, truth=None):
        self.truth = (truth if truth is not None else
                      (torch.rand(self.n, 6, generator=self.gen, device=self.dev) * 2 - 1) * self.bound)
        self.hist = torch.zeros(self.n, self.K, SLOT, device=self.dev)
        self.rec = torch.zeros(self.n, self.K, 7, device=self.dev)
        self.clean = torch.zeros(self.n, self.K, 7, device=self.dev)
        self.hit = torch.zeros(self.n, self.K, dtype=torch.bool, device=self.dev)
        self.F = self.F0.expand(self.n, 6, 6).clone()
        self.logdet = torch.logdet(self.F)
        self.t = 0
        return self.obs()

    def obs(self):
        step = torch.zeros(self.n, self.K, device=self.dev)
        if self.t < self.K:
            step[:, self.t] = 1
        return torch.cat([self.hist.flatten(1), step], 1)

    def lam(self):
        """Fisher eigenvalues (n, 5) of the identifiable directions, data only (the prior removed)."""
        F = self.F - self.F0
        return torch.linalg.eigvalsh(F[:, IDENTIFIABLE][:, :, IDENTIFIABLE])

    def privileged(self):
        F = self.F[:, IDENTIFIABLE][:, :, IDENTIFIABLE]
        return torch.cat([self.truth / self.bound, torch.log(torch.linalg.eigvalsh(F)) / 10], 1)

    def step(self, action, noise_gen=None):
        a = action.clamp(-1, 1)
        start, d = P.action_lines(a)
        upright = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev).expand(self.n, 4)
        sp = torch.cat([start, upright], 1)
        s, hit = self.m.guarded(self.truth, sp, d, 2 * P.BACK)
        clean = sp.clone()
        clean[:, :3] = start + s[:, None] * d
        gen = noise_gen or self.gen
        rec = clean.clone()
        if self.noise > 0:
            rec[:, :3] += self.noise * torch.randn(self.n, 3, generator=gen, device=self.dev)
            turn = quat_from_rotvec_deg(self.noise * torch.randn(self.n, 3, generator=gen, device=self.dev))
            q = _quat_mul(turn, torch.cat([upright[:, 1:], upright[:, :1]], 1))  # xyzw
            rec[:, 3:] = torch.cat([q[:, 3:], q[:, :3]], 1)
        J, _ = self.m.rows(self.truth, clean)
        J = J / self.sigma * hit[:, None]
        self.F = self.F + torch.einsum("na,nb->nab", J, J)
        logdet = torch.logdet(self.F)
        reward = 0.5 * (logdet - self.logdet)
        self.logdet = logdet
        aim = start + P.BACK * d
        self.hist[:, self.t] = torch.cat([a, hit[:, None].float(), (rec[:, :3] - aim) / P.BACK * hit[:, None]], 1)
        self.rec[:, self.t], self.clean[:, self.t], self.hit[:, self.t] = rec, clean, hit
        self.t += 1
        return self.obs(), reward, self.t >= self.K


class Normaliser(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x):
        m, v, c = x.mean(0), x.var(0, unbiased=False), len(x)
        tot = self.count + c
        d = m - self.mean
        self.mean += d * c / tot
        self.var = (self.var * self.count + v * c + d ** 2 * self.count * c / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-5, 5)


def mlp(i, o, hidden=(256, 256)):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, priv_dim, act_dim=4, init_log_std=-0.5):
        super().__init__()
        self.norm = Normaliser(obs_dim)
        self.actor = mlp(obs_dim, act_dim)
        self.critic = mlp(obs_dim + priv_dim, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist(self, o):
        return torch.distributions.Normal(self.actor(o), self.log_std.exp())

    def value(self, o, priv):
        return self.critic(torch.cat([o, priv], 1))[:, 0]


def train(args):
    torch.manual_seed(args.seed)
    model = PegWarpModel()
    env = ProbeEnv(model, args.envs, args.probes, args.noise, args.sigma, args.seed)
    dev = model.device
    ac = ActorCritic(env.obs_dim, env.priv_dim).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    log = open(out / "log.jsonl", "a")
    K, n = args.probes, args.envs
    for it in range(args.iterations):
        t0 = time.perf_counter()
        O, PV, A, LP, V, R = [], [], [], [], [], []
        o = env.reset()
        with torch.no_grad():
            for t in range(K):
                ac.norm.update(o)
                on = ac.norm(o)
                pv = env.privileged()
                dist = ac.dist(on)
                a = dist.sample()
                O.append(on), PV.append(pv), A.append(a), LP.append(dist.log_prob(a).sum(-1)), V.append(ac.value(on, pv))
                o, r, _ = env.step(a)
                R.append(r)
                if t == 5:
                    det6 = (env.lam()[:, 0] > CHI2_1).float().mean().item()
            V, R = torch.stack(V), torch.stack(R)
            adv = torch.zeros_like(R)
            last = torch.zeros(n, device=dev)
            for t in reversed(range(K)):  # GAE, gamma 1, terminal after the last probe
                nv = V[t + 1] if t + 1 < K else torch.zeros(n, device=dev)
                delta = R[t] + nv - V[t]
                last = delta + args.lam * last
                adv[t] = last
            ret = adv + V
        O, PV, A, LP = (torch.cat(x) for x in (O, PV, A, LP))
        adv, ret = adv.flatten(), ret.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        N = len(O)
        for _ in range(args.epochs):
            perm = torch.randperm(N, device=dev)
            for b in range(0, N, args.minibatch):
                i = perm[b:b + args.minibatch]
                dist = ac.dist(O[i])
                lp = dist.log_prob(A[i]).sum(-1)
                ratio = (lp - LP[i]).exp()
                pl = -torch.min(ratio * adv[i], ratio.clamp(1 - args.clip, 1 + args.clip) * adv[i]).mean()
                vl = (ac.value(O[i], PV[i]) - ret[i]).pow(2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pl + args.value_coef * vl - args.entropy * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), args.max_grad_norm)
                opt.step()
        if it % args.log_every == 0 or it == args.iterations - 1:
            row = {"iteration": it, "episodes": (it + 1) * n, "return_nats": float(R.sum(0).mean()),
                   "contacts": float(env.hit.float().sum(1).mean()), "determined_6": det6,
                   "determined_all": float((env.lam()[:, 0] > CHI2_1).float().mean()),
                   "std": ac.log_std.exp().tolist(), "value_loss": float(vl), "seconds": time.perf_counter() - t0}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        if (it + 1) % args.save_every == 0 or it == args.iterations - 1:
            torch.save({"model": ac.state_dict(), "obs_dim": env.obs_dim, "priv_dim": env.priv_dim,
                        "args": vars(args)}, out / "policy.pt")


def score(args):
    """The policy (mean actions) on peg_probe_bench.py's cases, scored by its evaluate()."""
    ck = torch.load(args.policy, weights_only=False)
    targs = ck["args"]
    model = PegWarpModel()
    ac = ActorCritic(ck["obs_dim"], ck["priv_dim"]).to(model.device)
    ac.load_state_dict(ck["model"])
    import ast
    bargs = ast.literal_eval(str(np.load(args.bench, allow_pickle=True)["args"]))
    rng = np.random.default_rng(bargs["seed"])  # peg_probe_bench.py's draws: candidates, then the cases
    rng.uniform(-1, 1, (bargs["candidates"], 4))
    truths = dict(enumerate(rng.uniform(-1, 1, (bargs["cases"], 6)) * P.PRIOR_BOUND))
    for r in np.load(args.bench, allow_pickle=True)["records"]:
        assert np.allclose(truths[r["case"]], r["truth"]), "the regenerated cases differ from the bench's"
    cases = sorted(truths)[: args.cases]
    T = torch.as_tensor(np.array([truths[c] for c in cases]), dtype=torch.float32, device=model.device)
    recs = []
    for noise, sigma in zip(args.noise, args.sigma):
        env = ProbeEnv(model, len(cases), targs["probes"], noise, sigma, seed=12345)
        o = env.reset(T)
        gen = torch.Generator(device=model.device).manual_seed(int(noise * 1000) + 1)
        with torch.no_grad():
            for _ in range(targs["probes"]):
                o, _, _ = env.step(ac.actor(ac.norm(o)), noise_gen=gen)
        rec, clean, hit = (x.cpu().numpy().astype(np.float64) for x in (env.rec, env.clean, env.hit))
        hit = hit.astype(bool)
        for j, case in enumerate(cases):
            seed = 1000 * case + int(round(noise * 10))
            for k in args.at:
                if k > targs["probes"]:
                    continue
                out = evaluate(model, T[j].cpu().numpy().astype(np.float64), rec[j, :k], clean[j, :k], hit[j, :k],
                               sigma, seed, args.grid_step if k in args.grid_at else 0, args.grid_starts)
                recs.append({"case": case, "truth": truths[case], "noise": noise, "strategy": args.label, "k": k,
                             "actions": env.hist[j, :k, :4].cpu().numpy(), **out})
            if j % 16 == 0:
                print(f"noise {noise}: case {case} scored", flush=True)
        np.savez(args.out, records=np.array(recs, dtype=object), args=str(vars(args)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out-dir", required=True)
    t.add_argument("--noise", type=float, default=0.3)
    t.add_argument("--sigma", type=float, default=0.33)
    t.add_argument("--probes", type=int, default=12)
    t.add_argument("--envs", type=int, default=4096)
    t.add_argument("--iterations", type=int, default=600)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--minibatch", type=int, default=8192)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--lam", type=float, default=0.95)
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--entropy", type=float, default=0.0)
    t.add_argument("--value-coef", type=float, default=0.5)
    t.add_argument("--max-grad-norm", type=float, default=1.0)
    t.add_argument("--log-every", type=int, default=10)
    t.add_argument("--save-every", type=int, default=50)
    t.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--policy", required=True)
    s.add_argument("--bench", required=True, help="peg_probe_bench.py output: its arguments give the cases")
    s.add_argument("--out", required=True)
    s.add_argument("--label", default="rl")
    s.add_argument("--cases", type=int, default=128)
    s.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.3])
    s.add_argument("--sigma", type=float, nargs="+", default=[0.05, 0.33])
    s.add_argument("--at", type=int, nargs="+", default=[4, 5, 6, 8, 12])
    s.add_argument("--grid-at", type=int, nargs="+", default=[6, 12])
    s.add_argument("--grid-step", type=float, default=1.0)
    s.add_argument("--grid-starts", type=int, default=64)
    args = p.parse_args()
    train(args) if args.cmd == "train" else score(args)


if __name__ == "__main__":
    main()

"""Does the hook RL policy (policy_T15y_v7cell_it500) estimate the eyelet pose implicitly, and does it represent contact modes?
2026-12-12. Reads Newton-cell episodes (kuka_hook_newton.py through newton_probe.py) and, optionally, robot episodes
(kuka_hook_campaign.py), recomputes the actor's activations from the inputs it saw, and tests them against ground truth.

The actor is memoryless apart from its previous action: 21 inputs (hook pose in the BELIEVED eyelet frame 9, hook wrench 6,
previous action 6) -> 256 -> 256 -> 128 -> 7, ELU. Ground truth per step: the belief error E (true eyelet in the believed
frame, constant per episode), the true hook pose in the true eyelet frame, CAD clearance (contact) and the contact mode
(nearest labelled sim contact state, constraint-cone + HDBSCAN labels c0-c5).

    python probe_analysis.py --runs nominal:DIR ... [--robot DIR ...] --out OUTDIR
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = os.path.join(HERE, "modes")
sys.path.insert(0, MODES)
from sim_modal_recovery import EyeletClearance, feat  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DIMS = ["x", "y", "z", "rx", "ry", "rz"]


# ------------------------------------------------------------------ policy
class Actor:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.mean, self.var, self.clip = z["norm_mean"], z["norm_var"], float(z["norm_clip"])
        self.W = [(z[f"W{k}"], z[f"b{k}"]) for k in range(int(z["n_layers"]))]

    def layers(self, X, rand=None):
        """Normalised input, each hidden layer's ELU output, the output. rand: same-shaped random weights (control)."""
        h = np.clip((X - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip)
        out = [h]
        W = rand if rand is not None else self.W
        for k, (A, b) in enumerate(W):
            h = h @ A.T + b
            if k < len(W) - 1:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0.0)))
            out.append(h)
        return out

    def random_like(self, seed=0):
        g = np.random.default_rng(seed)
        R = []
        for A, b in self.W:
            lim = 1.0 / np.sqrt(A.shape[1])                      # PyTorch's default Linear init
            R.append((g.uniform(-lim, lim, A.shape), g.uniform(-lim, lim, b.shape)))
        return R


def mmrv(T):
    T = np.asarray(T)
    return np.c_[T[..., :3, 3].reshape(-1, 3) * 1e3,
                 Rotation.from_matrix(T[..., :3, :3].reshape(-1, 3, 3)).as_rotvec(degrees=True)]


# ------------------------------------------------------------------ data
def load_episodes(d, cond, src):
    summ = {}
    p = os.path.join(d, "summary.json")
    if os.path.exists(p):
        js = json.load(open(p))
        summ = {i: e for i, e in enumerate(js.get("episodes") or js.get("trials") or [])}
    eps = []
    for f in sorted(glob.glob(os.path.join(d, "episode_*.npz"))):
        k = int(os.path.basename(f).split("_")[1].split(".")[0])
        z = np.load(f, allow_pickle=True)
        if "x" not in z or len(z["x"]) < 2:
            continue
        x, act, T_bf = z["x"].astype(float), z["action"].astype(float), z["T_bf"].astype(float)
        T_fh, T_true = z["T_fh"].astype(float), z["T_true"].astype(float)
        T_bel = z["bel_T"].astype(float) if "bel_T" in z.files else np.repeat(z["T_base_bel"][None], len(x), 0)
        inv = np.linalg.inv
        true_hook = mmrv(inv(T_true)[None] @ T_bf @ T_fh)
        bel_hook = mmrv(inv(T_bel) @ T_bf @ T_fh)
        E = mmrv(inv(T_bel) @ T_true[None])                       # true eyelet in the believed frame (per step)
        rec = summ.get(k, {})
        eps.append(dict(cond=cond, src=src, file=f, n=len(x), x=x, act=act, true=true_hook, bel=bel_hook, E=E,
                        w=z["w_hook"].astype(float), success=bool(rec.get("success")), outcome=str(rec.get("outcome", "")),
                        case=rec.get("case", k)))
    return eps


class Labeller:
    def __init__(self, radius=8.0):
        self.clr = EyeletClearance(os.path.join(MODES, "eyelet_sdf.npz"))
        z = np.load(os.path.join(MODES, "prep.npz"), allow_pickle=True)
        lab = np.load(os.path.join(MODES, "labels.npz"), allow_pickle=True)["1a_hdbscan"].astype(str)
        con = z["con"].astype(bool)
        self.P, self.lab = z["P"][con], lab[con]
        self.tree = cKDTree(feat(self.P))
        self.radius = radius

    def __call__(self, poses):
        sep = self.clr(poses)
        d, i = self.tree.query(feat(poses))
        mode = np.where(d < self.radius, self.lab[i], "unlabelled")
        return sep, mode, d


# ------------------------------------------------------------------ probes (GPU)
def standardize(Xtr, Xte):
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp_min(1e-6)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def ridge_fit(X, Y, lam):
    X1 = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1)
    A = X1.T @ X1 + lam * torch.eye(X1.shape[1], device=X.device)
    A[-1, -1] -= lam
    return torch.linalg.solve(A, X1.T @ Y)


def ridge_pred(X, B):
    return torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1) @ B


def r2(Y, P):
    ss = ((Y - Y.mean(0)) ** 2).sum(0).clamp_min(1e-9)
    return 1 - ((Y - P) ** 2).sum(0) / ss


def folds(groups, k=5, seed=0):
    u = np.unique(groups)
    g = np.random.default_rng(seed).permutation(u)
    parts = np.array_split(g, k)
    return [(np.isin(groups, np.setdiff1d(u, p)), np.isin(groups, p)) for p in parts]


def ridge_cv(X, Y, groups, lams=(1e-2, 1e-1, 1, 10, 100, 1000)):
    """Episode-grouped 5-fold R2 per target dim; lambda picked inside each training fold (held-out episodes)."""
    X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    Y = torch.as_tensor(Y, dtype=torch.float32, device=DEV)
    P = torch.zeros_like(Y)
    for tr, te in folds(groups):
        trg = groups[tr]
        inner = folds(trg, k=4, seed=1)[0]
        Xtr, Ytr = X[tr], Y[tr]
        best, bl = -1e9, lams[0]
        for lam in lams:
            a, b = standardize(Xtr[inner[0]], Xtr[inner[1]])
            B = ridge_fit(a, Ytr[inner[0]], lam)
            s = float(r2(Ytr[inner[1]], ridge_pred(b, B)).mean())
            if s > best:
                best, bl = s, lam
        a, b = standardize(Xtr, X[te])
        P[te] = ridge_pred(b, ridge_fit(a, Ytr, bl))
    return r2(Y, P).cpu().numpy()


def mlp_cv(X, Y, groups, hidden=128, epochs=300):
    X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    Y = torch.as_tensor(Y, dtype=torch.float32, device=DEV)
    P = torch.zeros_like(Y)
    for tr, te in folds(groups):
        a, b = standardize(X[tr], X[te])
        ym, ys = Y[tr].mean(0), Y[tr].std(0).clamp_min(1e-6)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ELU(), torch.nn.Linear(hidden, hidden),
                                  torch.nn.ELU(), torch.nn.Linear(hidden, Y.shape[1])).to(DEV)
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        yt = (Y[tr] - ym) / ys
        for _ in range(epochs):
            perm = torch.randperm(len(a), device=DEV)
            for i in range(0, len(a), 4096):
                j = perm[i:i + 4096]
                loss = ((net(a[j]) - yt[j]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            P[te] = net(b) * ys + ym
    return r2(Y, P).cpu().numpy()


def logreg_cv(X, y, groups, wds=(1e-4, 1e-3, 1e-2), epochs=400):
    """Episode-grouped balanced accuracy of a multinomial linear classifier (and its confusion matrix)."""
    classes = np.unique(y)
    yi = torch.as_tensor(np.searchsorted(classes, y), device=DEV)
    X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    pred = torch.zeros(len(y), dtype=torch.long, device=DEV)
    cw = torch.as_tensor(len(y) / (len(classes) * np.bincount(np.searchsorted(classes, y), minlength=len(classes)).clip(1)),
                         dtype=torch.float32, device=DEV)

    def train(a, t, wd):
        lin = torch.nn.Linear(a.shape[1], len(classes)).to(DEV)
        opt = torch.optim.Adam(lin.parameters(), 1e-2, weight_decay=wd)
        lf = torch.nn.CrossEntropyLoss(weight=cw)
        for _ in range(epochs):
            loss = lf(lin(a), t)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return lin

    def bacc(t, p):
        return float(np.mean([(p[t == c] == c).float().mean().item() for c in range(len(classes)) if (t == c).any()]))

    for tr, te in folds(groups):
        inner = folds(groups[tr], k=4, seed=1)[0]
        Xtr, ytr = X[tr], yi[tr]
        best, bw = -1, wds[0]
        for wd in wds:
            a, b = standardize(Xtr[inner[0]], Xtr[inner[1]])
            lin = train(a, ytr[inner[0]], wd)
            with torch.no_grad():
                s = bacc(ytr[inner[1]], lin(b).argmax(1))
            if s > best:
                best, bw = s, wd
        a, b = standardize(Xtr, X[te])
        lin = train(a, ytr, bw)
        with torch.no_grad():
            pred[te] = lin(b).argmax(1)
    cm = np.zeros((len(classes), len(classes)), int)
    for t, p in zip(yi.cpu().numpy(), pred.cpu().numpy()):
        cm[t, p] += 1
    return bacc(yi, pred), classes.tolist(), cm.tolist()


def kmeans(X, k, iters=100, seed=0):
    X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    X = (X - X.mean(0)) / X.std(0).clamp_min(1e-6)
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g)[:k].to(DEV)].clone()
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        for j in range(k):
            if (a == j).any():
                C[j] = X[a == j].mean(0)
    return a.cpu().numpy()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="COND:DIR (sim episodes)")
    ap.add_argument("--robot", nargs="*", default=[], help="robot campaign dirs (transfer test)")
    ap.add_argument("--probe-conds", nargs="+", default=["protocol", "wide"], help="conditions the probes are fitted on")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps-per-episode", type=int, default=400)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    actor = Actor(a.policy)
    lab = Labeller()
    eps = []
    for spec in a.runs:
        cond, d = spec.split(":", 1)
        for dd in sorted(glob.glob(d)):
            eps += load_episodes(dd, cond, "sim")
    for d in a.robot:
        eps += load_episodes(d, "robot", "robot")
    print(f"{len(eps)} episodes: " + ", ".join(f"{c} {sum(e['cond'] == c for e in eps)}" for c in sorted({e['cond'] for e in eps})),
          flush=True)
    res = {"episodes": {}, "check": {}, "probes": {}, "modes": {}, "behaviour": {}, "sensitivity": {}, "robot": {}}
    for c in sorted({e["cond"] for e in eps}):
        E_ = [e for e in eps if e["cond"] == c]
        res["episodes"][c] = dict(n=len(E_), success=int(sum(e["success"] for e in E_)),
                                  steps=int(sum(e["n"] for e in E_)))

    # per-step table
    rows = []
    for gi, e in enumerate(eps):
        n = min(e["n"], a.max_steps_per_episode)
        sep, mode, md = lab(e["true"][:n])
        F = np.linalg.norm(e["w"][:n, :3], axis=1)
        rows.append(dict(g=np.full(n, gi), cond=np.full(n, e["cond"]), x=e["x"][:n], act=e["act"][:n], true=e["true"][:n],
                         bel=e["bel"][:n], E=e["E"][:n], sep=sep, mode=np.where(sep < 0.5, mode, "free"), F=F,
                         t=np.arange(n), succ=np.full(n, e["success"])))
    T = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    L = actor.layers(T["x"])
    Lr = actor.layers(T["x"], rand=actor.random_like())
    names = ["input", "h1", "h2", "h3", "output"]
    err = np.abs(L[-1] - T["act"][:, :L[-1].shape[1]]).max(1)
    res["check"] = dict(forward_vs_saved_action_max_abs=float(np.percentile(err, 99)),
                        contact_share=float((T["sep"] < 0.5).mean()),
                        contact_force_agree=float(np.mean((T["sep"] < 0.5) == (T["F"] > 2.0))),
                        mode_counts={m: int((T["mode"] == m).sum()) for m in np.unique(T["mode"])})
    print("check", json.dumps(res["check"]), flush=True)

    fit = np.isin(T["cond"], a.probe_conds)
    con = T["sep"] < 0.5
    subsets = {"all": fit, "free": fit & ~con, "contact": fit & con}
    # 1. is the belief error E (and the true hook pose) decodable, per layer?
    for sname, m in subsets.items():
        if m.sum() < 500:
            continue
        g = T["g"][m]
        for tgt in ("E", "true"):
            Y = T[tgt][m]
            keep = Y.std(0) > 1e-6
            for nm, Z in list(zip(names[:4], L[:4])) + [(f"random_{n}", Z) for n, Z in zip(names[1:4], Lr[1:4])]:
                r = ridge_cv(Z[m], Y[:, keep], g)
                res["probes"].setdefault(sname, {}).setdefault(tgt, {})[nm] = dict(zip(np.array(DIMS)[keep], np.round(r, 3).tolist()))
            for nm, Z in (("input", L[0]), ("h3", L[3])):
                r = mlp_cv(Z[m], Y[:, keep], g)
                res["probes"][sname][tgt][f"mlp_{nm}"] = dict(zip(np.array(DIMS)[keep], np.round(r, 3).tolist()))
            print("probe", sname, tgt, {k: round(float(np.mean(list(v.values()))), 3) for k, v in res["probes"][sname][tgt].items()},
                  flush=True)

    # 2. contact modes: linear decodability per layer, and unsupervised clusters of h3
    mm = fit & con & (T["mode"] != "unlabelled") & (T["mode"] != "free")
    if mm.sum() > 500:
        y, g = T["mode"][mm], T["g"][mm]
        for nm, Z in list(zip(names[:4], L[:4])) + [(f"random_{n}", Z) for n, Z in zip(names[1:4], Lr[1:4])]:
            ba, cls, cm = logreg_cv(Z[mm], y, g)
            res["modes"][nm] = dict(balanced_accuracy=round(ba, 3), classes=cls, confusion=cm)
        res["modes"]["chance"] = round(1.0 / len(np.unique(y)), 3)
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        k = len(np.unique(y))
        for nm, Z in (("input", L[0]), ("h3", L[3]), ("random_h3", Lr[3])):
            cl = kmeans(Z[mm], k)
            res["modes"][f"kmeans_{nm}"] = dict(ARI=round(adjusted_rand_score(y, cl), 3), NMI=round(normalized_mutual_info_score(y, cl), 3))
        res["modes"]["counts"] = {c: int((y == c).sum()) for c in np.unique(y)}
        print("modes", {k: (v["balanced_accuracy"] if isinstance(v, dict) and "balanced_accuracy" in v else v)
                        for k, v in res["modes"].items() if k not in ("counts",)}, flush=True)

    # 3. behaviour: does the action depend on the true offset beyond what the policy is shown?
    for sname, m in (("free", fit & ~con), ("contact", fit & con)):
        if m.sum() < 500:
            continue
        g = T["g"][m]
        A = T["act"][m][:, :6]
        base = np.c_[T["x"][m][:, :9], T["x"][m][:, 15:21]]          # pose + previous action (not the wrench)
        r_base = ridge_cv(base, A, g)
        r_E = ridge_cv(np.c_[base, T["E"][m]], A, g)
        r_w = ridge_cv(np.c_[base, T["x"][m][:, 9:15]], A, g)
        Em = T["E"][m]
        corr = {d: float(np.corrcoef(A[:, i], Em[:, i])[0, 1]) if Em[:, i].std() > 1e-6 else None for i, d in enumerate(DIMS)}
        res["behaviour"][sname] = dict(r2_pose_prevaction=np.round(r_base, 3).tolist(), r2_plus_E=np.round(r_E, 3).tolist(),
                                       r2_plus_wrench=np.round(r_w, 3).tolist(),
                                       dR2_E=float(np.mean(r_E - r_base)), dR2_wrench=float(np.mean(r_w - r_base)),
                                       corr_action_E=corr)
        print("behaviour", sname, "dR2 E", round(res["behaviour"][sname]["dR2_E"], 3), "dR2 wrench",
              round(res["behaviour"][sname]["dR2_wrench"], 3), flush=True)

    # 4. sensitivity of the action to each input group, per contact mode (in normalised input units)
    Wt = [(torch.as_tensor(A, dtype=torch.float32, device=DEV), torch.as_tensor(b, dtype=torch.float32, device=DEV)) for A, b in actor.W]

    def f(h):
        for k, (A, b) in enumerate(Wt):
            h = h @ A.T + b
            if k < len(Wt) - 1:
                h = torch.nn.functional.elu(h)
        return h[:, :6]
    groups_in = {"pose": slice(0, 9), "wrench": slice(9, 15), "prev_action": slice(15, 21)}
    for md in np.unique(T["mode"][fit]):
        m = fit & (T["mode"] == md)
        if m.sum() < 200:
            continue
        idx = np.random.default_rng(0).choice(np.flatnonzero(m), min(3000, m.sum()), replace=False)
        h0 = torch.as_tensor(L[0][idx], dtype=torch.float32, device=DEV).requires_grad_(True)
        J = torch.autograd.functional.jacobian(lambda h: f(h).sum(0), h0).permute(1, 0, 2)   # (n, 6, 21)
        J = J.abs().mean(0).cpu().numpy()
        tot = J.sum()
        res["sensitivity"][md] = {k: round(float(J[:, s].sum() / tot), 3) for k, s in groups_in.items()}
        res["sensitivity"][md]["n"] = int(m.sum())

    # 5. transfer: probes fitted on sim, applied to the robot's own episodes
    rb = T["cond"] == "robot"
    if rb.any():
        res["robot"]["steps"] = int(rb.sum())
        res["robot"]["contact_share"] = float(con[rb].mean())
        for sname, ms, mr in (("all", fit, rb), ("contact", fit & con, rb & con)):
            if mr.sum() < 50:
                continue
            for nm, Z in (("input", L[0]), ("h3", L[3])):
                Xs = torch.as_tensor(Z[ms], dtype=torch.float32, device=DEV)
                Xr = torch.as_tensor(Z[mr], dtype=torch.float32, device=DEV)
                Ys = torch.as_tensor(T["E"][ms], dtype=torch.float32, device=DEV)
                Yr = torch.as_tensor(T["E"][mr], dtype=torch.float32, device=DEV)
                keep = (Ys.std(0) > 1e-6) & (Yr.std(0) > 1e-6)
                a_, b_ = standardize(Xs, Xr)
                B = ridge_fit(a_, Ys[:, keep], 10.0)
                rr = r2(Yr[:, keep], ridge_pred(b_, B)).cpu().numpy()
                res["robot"].setdefault(sname, {})[nm] = dict(zip(np.array(DIMS)[keep.cpu().numpy()], np.round(rr, 3).tolist()))
        print("robot", json.dumps(res["robot"]), flush=True)

    # figure data: 2-D PCA of h3 in contact, by mode and by E_y
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        m = fit & con
        idx = np.random.default_rng(0).choice(np.flatnonzero(m), min(20000, m.sum()), replace=False)
        Z = L[3][idx] - L[3][idx].mean(0)
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        pc = Z @ Vt[:2].T
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
        for md in np.unique(T["mode"][idx]):
            q = T["mode"][idx] == md
            ax[0].scatter(pc[q, 0], pc[q, 1], s=2, label=f"{md} ({q.sum()})")
        ax[0].legend(markerscale=5, fontsize=7)
        ax[0].set_title("last hidden layer (PCA), contact states, by CAD contact mode")
        s = ax[1].scatter(pc[:, 0], pc[:, 1], s=2, c=T["E"][idx][:, 1], cmap="coolwarm")
        fig.colorbar(s, ax=ax[1], label="belief error y (mm)")
        ax[1].set_title("same points, by belief error y")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "h3_pca.png"), dpi=140)
    except Exception as ex:  # figures are optional
        print("figure skipped:", ex)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    print("written", os.path.join(a.out, "results.json"))


if __name__ == "__main__":
    main()

"""Export the real hook v7-mount trials for the paper (sunrise-wrapper MIP/ICP) estimator: contact-map building and
offline replay (sunrise-wrapper-a0/experiments/offline_paper_est_v7.py, run in the sunrise_wrapper env).

Per completed trial with an episode file, one npz under OUT/<run>/t<trial>.npz:
  H        (n, 4, 4)  hook (= sunrise peg) poses in the robot base, every --dec-th chunk sample (chunk_T @ T_fh)
  W        (n, 6)     hook-frame wrench, N / N m, rebuilt like the SMC replays: (raw - tare) to the hook frame minus the
                      gravity/payload correction of --gcorr
  Wraw     (n, 6)     the untared robot wrench in the hook frame (raw to the hook frame): the representation the paper's
                      map and observations used (sunrise logged the iiwa's external wrench, offset included)
  step     (n,)       chunk step of each sample
  T_true, T_bel, T_fh (4, 4)
  est_step (m,)       steps of the trial's live estimates (est_list), est_phase (0 observe / 1 retrace / 2 assemble)
and OUT/index.json with the per-trial record (run, trial, case, outcome, success, seated, n, rf, af).
Reset-phase samples (reset_*) are not exported: the hand / reset motion is not contact with a known eyelet pose.

    python v7_export_paper.py RUN_DIR... --gcorr G.json --out ~/abhay_ws/sim_local/v7_deploy/paper_est/export
"""
import argparse
import json
from pathlib import Path

import numpy as np

import kuka_hook_smc as S  # noqa: F401  (sets up the import path for D)
from kuka_hook_smc import D


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--gcorr", type=Path, required=True)
    p.add_argument("--dec", type=int, default=5, help="keep every dec-th chunk sample (chunks are ~100 Hz)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    idx_path = a.out / "index.json"
    index = json.loads(idx_path.read_text()) if idx_path.exists() else []
    done = {(r["run"], r["trial"]) for r in index}
    for run in map(Path, a.runs):
        if not (run / "trials.jsonl").exists():
            continue
        trials = {}
        for line in open(run / "trials.jsonl"):
            if line.strip():
                r = json.loads(line)
                if "wall_end" in r:
                    trials[r["trial"]] = r
        for t, r in sorted(trials.items()):
            f = run / f"episode_{t:03d}.npz"
            if (run.name, t) in done or not f.exists():
                continue
            z = np.load(f)
            if "chunk_T" not in z.files or not len(z["chunk_T"]):
                continue
            T_fh = z["T_fh"]
            wm = D.WrenchModel()
            wm.load_gcorr(a.gcorr)
            wm.g0_F = D.WrenchModel.gravity_dir_flange(z["T_bf"][0][:3, :3])
            W = D.hook_wrench_from_flange(z["chunk_raw"] - z["tare"], T_fh) - wm.hook_correction(
                z["chunk_T"][:, :3, :3], T_fh)
            keep = np.arange(0, len(W), a.dec)
            H = z["chunk_T"][keep] @ T_fh
            rf, af = r.get("retrace_from") or 10 ** 9, r.get("assemble_from") or 10 ** 9
            es = [e["step"] for e in (r.get("est_list") or [])]
            eph = [0 if s < rf else (1 if s < af else 2) for s in es]
            d = a.out / run.name
            d.mkdir(exist_ok=True)
            Wraw = D.hook_wrench_from_flange(z["chunk_raw"][keep], T_fh)
            np.savez_compressed(d / f"t{t:03d}.npz", H=H, W=W[keep], Wraw=Wraw, step=z["chunk_step"][keep], T_true=z["T_true"],
                                T_bel=z["T_base_bel"], T_fh=T_fh, est_step=np.asarray(es, int),
                                est_phase=np.asarray(eph, int))
            index.append({"run": run.name, "trial": t, "case": r.get("case"), "outcome": r.get("outcome"),
                          "success": r.get("success"), "seated": r.get("seated"), "n": int(len(keep)),
                          "rf": rf, "af": af, "n_est": len(es)})
            print(f"{run.name} t{t}: {len(keep)} samples, {len(es)} estimates", flush=True)
        idx_path.write_text(json.dumps(index, indent=0))


if __name__ == "__main__":
    main()

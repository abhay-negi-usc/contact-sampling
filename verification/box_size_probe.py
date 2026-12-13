#!/usr/bin/env python3
"""How small must a start box be for the reach certificate (crown_reach.py) to go through? Boxes of half-width h
(mm and deg on every axis) centred on random nominal starts; no splitting. Reports the certified share, failure
reasons and steps per h, and the box count a full partition of the nominal start set at that h would need.

    conda run -n mujoco_env python verification/box_size_probe.py --policy P --model M --starts 200
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "scripts"), str(HERE)]
import crown_reach as C  # noqa: E402
import hook_rl_env as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--starts", type=int, default=200)
    ap.add_argument("--h", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.125, 0.25, 0.5])
    ap.add_argument("--rho-scale", type=float, default=1.0, help="multiply the model residual bound (diagnostic)")
    ap.add_argument("--margin", type=float, default=C.MARGIN, help="mesh clearance required (mm)")
    ap.add_argument("--out", default="/home/rp/abhay_ws/sim_local/verification/box_probe.json")
    args = ap.parse_args()
    C.MARGIN = args.margin
    rng = np.random.default_rng(0)
    model = json.loads(Path(args.model).read_text())
    model["rho_p_mm"] = [x * args.rho_scale for x in model["rho_p_mm"]]
    model["rho_r_deg"] = [x * args.rho_scale for x in model["rho_r_deg"]]
    net = C.Net(args.policy)
    consts = C.hook_constants()
    k3 = 1.5 * C.remainder_constants(rng)[0]
    k3c = 1.5 * C.remainder_constants(rng, om=0.5, th=np.deg2rad(8.0))[0]
    from weighted_sep import WeightedSep
    st = C.Stepper(net, model, consts, k3, WeightedSep(verbose=False))
    env = E.HookAssemblyBatch(1, task="nominal")
    P = E.NOMINAL_PERTURB
    centres = rng.uniform(-P, P, (args.starts, 6))
    rows = []
    for h in args.h:
        hw = np.full(6, max(h, 1e-6))
        slo, shi = centres - hw, centres + hw
        status, steps, mc = C.propagate(st, env, slo, shi, k3c, 60, 40)
        names, counts = np.unique(status.astype(str), return_counts=True)
        ok = status == "goal"
        nbox = float(np.prod(2 * P / (2 * max(h, 1e-6))))
        row = {"h": h, "certified": float(ok.mean()), "reasons": dict(zip(names.tolist(), counts.tolist())),
               "steps_ok_p50": float(np.median(steps[ok])) if ok.any() else None,
               "fail_step_p50": float(np.median(steps[~ok])) if (~ok).any() else None,
               "min_clear_ok_p10_p50": np.percentile(mc[ok], [10, 50]).round(3).tolist() if ok.any() else None,
               "boxes_for_full_set": nbox}
        rows.append(row)
        print(json.dumps(row), flush=True)
    Path(args.out).write_text(json.dumps({"policy": args.policy, "model": args.model, "rho_scale": args.rho_scale,
                                          "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""train_hook_rl.py with the clearance-penalised environment (clearance_env.ClearanceBatch).

The penalty's settings are this script's own options; every other option goes to train_hook_rl.py unchanged. The
environment class is swapped in hook_rl_env before the workers fork, so they build ClearanceBatch.

    conda run -n mujoco_env python verification/train_clearance.py --margin-mm 1.0 --w-touch 0.3 --w-clear 0.3 \
        -- --out-dir /home/rp/abhay_ws/sim_local/verification/train_c1 --task nominal --start-level 9 \
        --init-from /media/rp/Elements1/abhay_ws/contact-sampling/hook_rl/final_policy/policy.pt ...
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "scripts"), str(HERE)]

import hook_rl_env as E  # noqa: E402
from clearance_env import ClearanceBatch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin-mm", type=float, default=ClearanceBatch.MARGIN_MM)
    ap.add_argument("--w-touch", type=float, default=ClearanceBatch.W_TOUCH)
    ap.add_argument("--w-clear", type=float, default=ClearanceBatch.W_CLEAR)
    ap.add_argument("--clear-every", type=int, default=ClearanceBatch.CLEAR_EVERY)
    own, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    ClearanceBatch.MARGIN_MM, ClearanceBatch.W_TOUCH = own.margin_mm, own.w_touch
    ClearanceBatch.W_CLEAR, ClearanceBatch.CLEAR_EVERY = own.w_clear, own.clear_every
    E.HookAssemblyBatch = ClearanceBatch
    import train_hook_rl
    sys.argv = [sys.argv[0]] + rest
    print(f"clearance penalty: margin {own.margin_mm} mm, touch {own.w_touch}, clear {own.w_clear}, "
          f"every {own.clear_every} substeps", flush=True)
    train_hook_rl.main()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""rlest_run.py lookup files from rlest_estimate.py's estimates: case, pos, quat, accept. --gate P accepts an estimate
only if its P(correct) >= P (cases without one are rejected); without a gate every estimate is accepted.

    python scripts/rlest_lookup.py EST.npz OUT.npz [--gate 0.9]
"""

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("est")
    ap.add_argument("out")
    ap.add_argument("--gate", type=float)
    args = ap.parse_args()
    z = np.load(args.est)
    accept = np.ones(len(z["case"]), bool) if args.gate is None else np.nan_to_num(z["p_correct"], nan=-1) >= args.gate
    np.savez(args.out, case=z["case"], pos=z["pos"], quat=z["quat"], accept=accept)
    print(f"{args.out}: {len(accept)} estimates, {accept.sum()} accepted")


if __name__ == "__main__":
    main()

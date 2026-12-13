"""New policy envelope (2026-12-12): the union of the original (policy_envelope.json: paper-interior sim offsets) and the
0.5-99.5 percentiles of the hook pose in the belief frame at every policy step of the given corner runs (the policy's
own visits at the range bounds, envelope guard off), plus the same 5 mm / deg margin."""
import glob, json, sys
import numpy as np
from scipy.spatial.transform import Rotation
orig_p, out_p, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
o = json.load(open(orig_p))
V = []
for d in runs:
    for f in sorted(glob.glob(d + "/episode_*.npz")):
        z = np.load(f, allow_pickle=True)
        Tb = z["bel_T"] if "bel_T" in z.files else np.repeat(z["T_base_bel"][None], len(z["T_bf"]), 0)
        T = np.linalg.inv(Tb) @ z["T_bf"] @ z["T_fh"]
        V.append(np.c_[T[:, :3, 3] * 1e3, Rotation.from_matrix(T[:, :3, :3]).as_rotvec(degrees=True)])
V = np.concatenate(V)
lo_c, hi_c = np.percentile(V, 0.5, 0), np.percentile(V, 99.5, 0)
lo, hi = np.minimum(o["lo"], lo_c), np.maximum(o["hi"], hi_c)
json.dump({"lo": lo.round(2).tolist(), "hi": hi.round(2).tolist(), "margin": o["margin"], "axes": o.get("axes"),
           "note": f"policy_T15y_v7cell_it500: union of {orig_p.split('/')[-1]} and the 0.5-99.5 percentiles over "
                   f"{len(V)} policy steps of the range-bound corner runs {[r.split('/')[-1] for r in runs]} (Newton cell, "
                   f"table barrier on, envelope guard off), 2026-12-12; margin as the original"},
          open(out_p, "w"), indent=1)
print("steps", len(V)); print("orig lo", np.round(o["lo"], 1).tolist(), "hi", np.round(o["hi"], 1).tolist())
print("corner lo", lo_c.round(1).tolist(), "hi", hi_c.round(1).tolist()); print("new lo", lo.round(1).tolist(), "hi", hi.round(1).tolist())

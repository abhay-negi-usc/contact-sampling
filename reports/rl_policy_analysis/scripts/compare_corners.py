import glob, json, sys, collections
import numpy as np
for d in sys.argv[1:]:
    p = d + "/summary.json"
    try:
        e = json.load(open(p))["episodes"]
    except Exception:
        print(d.split("/")[-1], "no summary yet"); continue
    oc = collections.Counter("table skip" if str(x.get("outcome", "")).startswith("skipped") else
                             "envelope stop" if "envelope" in str(x.get("outcome", "")) else str(x.get("outcome", ""))[:28] for x in e)
    mt = [x.get("min_table_mm") for x in e if x.get("min_table_mm") is not None]
    print(f"{d.split('/')[-1]:22s} n {len(e)}  assembled {sum(bool(x.get('success')) for x in e)}  outcomes {dict(oc)}  "
          f"min table p10/50 {np.percentile(mt, 10):.0f}/{np.percentile(mt, 50):.0f} mm, below 10 mm {sum(m < 10 for m in mt)}")

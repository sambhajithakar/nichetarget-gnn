"""Analysis W (v9): tie-aware top-25 overlap between the three sections of donor B1 (stage-1 default rule)."""
import argparse, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v9_posthoc as P
ap = argparse.ArgumentParser(); ap.add_argument("--repo"); ap.add_argument("--out"); a = ap.parse_args()
B = {s: P.load(os.path.join(a.repo, "results/replication", s)) for s in ["B1_1", "B1_2", "B1_3"]}
rows = []
for x, y in [("B1_1", "B1_2"), ("B1_1", "B1_3"), ("B1_2", "B1_3")]:
    for m, c in P.M.items():
        ov, n = P.pair(B[x], B[y], c); rows.append({"a": x, "b": y, "method": m, "overlap": ov, "chance": 625 / n})
pd.DataFrame(rows).to_csv(os.path.join(a.out, "W_B1_within_donor.csv"), index=False)

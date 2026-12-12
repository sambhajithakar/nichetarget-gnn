"""S2 ablation: M2/M3 rankings from Train-T effects estimated without the spill covariate, on the main universe."""
import argparse, glob, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from nichetarget import transniche as T  # noqa: E402
from fit_train import N_TOP  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fit", required=True)
ap.add_argument("--effects", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
F = pickle.load(open(a.fit, "rb"))
U = F["U"]
Bs, Ss = [], []
for gsm in F["train_gsm"]:
    e = np.load(os.path.join(a.effects, gsm + ".npz"), allow_pickle=True)
    pos = {g: k for k, g in enumerate(e["genes"])}
    idx = [pos[g] for g in U]
    Bs.append(e["beta"][idx].reshape(-1)); Ss.append(e["se"][idx].reshape(-1))
B, S = np.stack(Bs, 1), np.stack(Ss, 1)
sc = T.transniche_score(B, S)
np.savez(a.out, top_M3=T.top_n(sc["pred_prob"], N_TOP, tiebreak=sc["mu"]), top_M2=T.top_n(sc["z_fixed"], N_TOP))
print("ok")

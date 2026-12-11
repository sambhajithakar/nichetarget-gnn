"""Post hoc analysis E (v9, 11 Dec 2026): partial inhibition (alpha = 0.25/0.5/0.75) vs full knockout (alpha = 1).
Reuses the saved Rep1 ensemble member 0 (results/xenium_rep1/model0_params.pkl); rebuilds the graph exactly as run_xenium.py
(section rep1, read-out rule 'de', seed 0) and the same 10,157 scan cells. Exploratory; not pre-specified."""
import argparse, json, os, pickle, sys, time
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--repo"); ap.add_argument("--data"); ap.add_argument("--lr")
ap.add_argument("--alpha", type=float); ap.add_argument("--out"); ap.add_argument("--chunk", type=int, default=4000)
a = ap.parse_args()
sys.path.insert(0, a.repo); sys.path.insert(0, os.path.join(a.repo, "scripts"))
import run_xenium as RX
from nichetarget import np_graph as NG, np_model as NM, np_counterfactual as NC, np_baselines as NB
d = pickle.load(open(a.data, "rb"))
X, genes, coords, cluster = d["X"], list(d["genes"]), d["coords"], d["cluster"]
lineage_of = RX.CLUSTER_MAP_REP1
cell_type = np.array([lineage_of.get(int(c), 10) for c in cluster])
target_cells = np.where(np.isin(cluster, RX.TARGET_CLUSTERS_REP1))[0]
ref_cells = np.where(np.isin(cluster, RX.REF_CLUSTERS_REP1))[0]
de = NB.de_score(X, target_cells, ref_cells)
readout_idx = np.argsort(de)[::-1][:RX.N_READOUT]; readout = [genes[i] for i in readout_idx]
gi = {g: i for i, g in enumerate(genes)}
lr = pd.read_csv(a.lr)
lr_known = sorted(set((l, r) for l, r in zip(lr.ligand, lr.receptor) if l in gi and r in gi and l != r))
dvals, nbr = NG.knn(coords, RX.K_GRAPH); scale = float(np.quantile(dvals, 0.999))
g = NG.build_graph(X, coords, cell_type, len(RX.LINEAGES), genes, lr_known, readout, k=RX.K_GRAPH, k_niche=RX.K_NICHE, dist_scale=scale)
g.edge_dist = np.clip(g.edge_dist, 0, 1).astype(np.float32)
niche = NG.kmeans(g.niche_comp, RX.N_NICHES, seed=0, n_init=5)
tiles = NG.spatial_tiles(coords, RX.TILE_UM)
is_t = np.zeros(g.n, bool); is_t[target_cells] = True
picked, tot = [], 0
for t in np.random.default_rng(0).permutation(len(tiles)):
    c = tiles[t][is_t[tiles[t]]]
    if len(c): picked.append(c); tot += len(c)
    if tot >= RX.N_SCAN: break
scan_cells = np.sort(np.concatenate(picked))
model = NM.NicheTargetGNN(len(genes), len(RX.LINEAGES), len(g.lr_idx), seed=0)
model.load(pickle.load(open(os.path.join(a.repo, "results/xenium_rep1/model0_params.pkl"), "rb")))
print(json.dumps({"readout": readout, "n_scan": int(len(scan_cells)), "alpha": a.alpha}), flush=True)
tm = time.time()
rows, _ = NC.scan_targets(model, g, genes, scan_cells, ref_cells, niche, alpha=a.alpha, chunk=a.chunk, axis_cells=target_cells)
print(f"scanned in {time.time()-tm:.0f}s", flush=True)
pd.DataFrame({"gene": [r[0] for r in rows], "efficacy": [r[1] for r in rows], "niche_max": [NC.niche_max(r[2]) for r in rows],
              "is_readout": [r[0] in readout for r in rows]}).to_csv(a.out, index=False)

"""Smoke test for the transniche CLI on synthetic effect files (no download needed)."""
import json, os, tempfile, unittest
import numpy as np

from nichetarget import cli


def fake_tumour(path, gsm, genes, seed):
    rng = np.random.default_rng(seed)
    n = len(genes)
    beta = rng.normal(0.0, 0.2, (n, 5))
    beta[:10] += 0.8                      # ten pairs with a real positive effect
    se = np.full((n, 5), 0.2)
    np.savez_compressed(os.path.join(path, gsm + ".npz"), beta=beta, se=se,
                        gamma=rng.normal(size=n), mean_mal=rng.random(n) + 0.5,
                        det_mal=np.full(n, 0.5), specificity=rng.random(n),
                        genes=np.array(genes), n_tiles=np.int64(100))
    json.dump({"gsm": gsm, "n_malignant": 5000}, open(os.path.join(path, gsm + ".json"), "w"))


class TestCLI(unittest.TestCase):
    def test_rank_and_evaluate(self):
        genes = [f"G{i:03d}" for i in range(60)]
        with tempfile.TemporaryDirectory() as d:
            eff, held = os.path.join(d, "eff"), os.path.join(d, "held")
            os.makedirs(eff); os.makedirs(held)
            for i in range(6):
                fake_tumour(eff, f"T{i}", genes, i)
            for i in range(6, 12):
                fake_tumour(held, f"H{i}", genes, i)
            cli.main(["rank", "--effects", eff, "--out", os.path.join(d, "rank"), "--n-top", "10"])
            r = json.load(open(os.path.join(d, "rank", "ranking.json")))
            self.assertEqual(r["n_genes"], 60)
            self.assertEqual(len(r["top"]["M2"]), 10)
            cli.main(["evaluate", "--rank", os.path.join(d, "rank"), "--effects", held,
                      "--out", os.path.join(d, "eval")])
            e = json.load(open(os.path.join(d, "eval", "endpoints.json")))
            self.assertEqual(e["n_tumours"], 6)
            # the planted pairs must replicate far more often than chance
            self.assertGreater(e["median_rate"]["M2"], e["median_rate"]["chance"] + 0.3)


if __name__ == "__main__":
    unittest.main()

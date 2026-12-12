"""Convert GenePT ada pickle to npz with a restricted unpickler (only numpy array reconstruction + builtins)."""
import pickle, sys, numpy as np
ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
           ("numpy._core.multiarray", "scalar"), ("builtins", "list"), ("builtins", "dict")}
class Safe(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) in ALLOWED:
            return super().find_class(m, n)
        raise pickle.UnpicklingError(f"blocked {m}.{n}")
d = Safe(open(sys.argv[1], "rb")).load()
genes = np.array(list(d.keys()))
M = np.stack([np.asarray(d[g], np.float32) for g in genes])
np.savez_compressed(sys.argv[2], genes=genes, emb=M)
print(len(genes), M.shape)

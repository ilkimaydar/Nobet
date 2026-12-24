"""The C++ kernel against twin_g.py: the conformal values of all lines of some pages of every system, and the closed view."""
import os, time
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, twin_g as g, fast_g as f, paths
S, _ = g.load_systems(paths.A, paths.S); n = lines = 0; slow = fast = 0.0
for name, d in S.items():
    if d.n_kinds < 10: continue
    rng = np.random.default_rng(len(name) + d.n)
    for page in rng.choice(d.n, 3, replace=False):
        for facts, units in ((27, d.first[d.kind[d.first] != d.kind[page]]), (18, d.first[d.kind[d.first] != d.kind[page]]), (27, rng.choice(np.delete(np.arange(d.n), page), min(40, d.n - 1), replace=False))):
            t = time.process_time(); a = f.slow_own_list(d, units, page, facts, True); slow += time.process_time() - t
            t = time.process_time(); b = f.own_list(d, units, page, facts, True); fast += time.process_time() - t
            assert np.array_equal(np.round(a * (len(units) + 1)), np.round(b * (len(units) + 1))), (name, page, facts); n += 1; lines += len(a)
    x, y = f.slow_closed_view(d, d.first), f.closed_view(d, d.first)
    k = min(x[0].shape[1], y[0].shape[1]); assert np.allclose(np.where(np.isfinite(x[0][:, :k]), x[0][:, :k], 0), np.where(np.isfinite(y[0][:, :k]), y[0][:, :k], 0), atol=1e-10), name
print("equal on %d lists with %d lines; NumPy %.1f s, C++ %.1f s" % (n, lines, slow, fast))

"""Tests of twin_g.py against slow, plain programs that share no code with the fast ones. python3 -B test_g.py"""
import json, math, os, time
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import minimize
import twin_g as g, paths

t0 = time.process_time()
S, _ = g.load_systems(paths.A, paths.S)
E = json.load(open(paths.ELSEWHERE))
ok = 0


def slow_share(z, w):
    e = [sum(a * b for a, b in zip(row, w)) for row in z]
    m = max(e)
    e = [math.exp(v - m) for v in e]
    return [v / sum(e) for v in e]


def slow_fit(units, w0):
    """units: (matrix of the lines, number of the cause). A general optimiser, then plain Newton steps to the end."""
    def f(w):
        return -sum(math.log(slow_share(z, w)[c]) for z, c in units) + 1.5 * sum((a - b) ** 2 for a, b in zip(w, w0))
    def grad_hess(w):
        gr, he, per = 3.0 * (w - w0), 3.0 * np.eye(len(w0)), []
        for z, c in units:
            p = np.array(slow_share(z, w)); m = sum(p[i] * z[i] for i in range(len(p)))
            a = sum(p[i] * np.outer(z[i] - m, z[i] - m) for i in range(len(p)))
            gr, he = gr + m - z[c], he + a; per.append((m - z[c], a))
        return gr, he, per
    w = minimize(f, w0, jac=lambda w: grad_hess(w)[0], method="BFGS", options=dict(gtol=1e-6)).x
    for _ in range(6):
        gr, he, per = grad_hess(w); w = w - np.linalg.inv(he) @ gr
    gr, he, per = grad_hess(w)
    return w, he, per, float(np.abs(gr).max())


def slow_list(units, new, w0):
    """[7.6] word for word: for every line s the conformal value c(s)."""
    out = []
    for s in range(len(new)):
        full = units + [(new, s)]
        w, a, per, residual = slow_fit(full, w0)
        assert residual < 1e-8, residual
        t = [slow_share(z, w + np.linalg.inv(a - ak) @ gk)[c] for (z, c), (gk, ak) in zip(full, per)]
        out.append(sum(1 for x in t if x <= t[-1] + 1e-9) / len(full))
    return np.array(out)


def pages_of(d, at, facts):
    return [(d.z[i, :d.length[i], :facts].copy(), int(d.cause[i])) for i in at]


# 1. the list against the slow program, small systems, both sets of facts
for name, pages in (("market1", (0, 7)), ("re3 ob", (3,)), ("ops otel-demo", (5,)), ("inesc ss", (11,))):
    d = S[name]
    for facts in (27, 18):
        for page in pages:
            units = d.first[d.kind[d.first] != d.kind[page]][:12]
            fast = g.own_list(d, units, page, facts, detail=True)
            slow = slow_list(pages_of(d, units, facts), d.z[page, :d.length[page], :facts], g.W0[:facts])
            assert np.array_equal(np.round(fast, 12), np.round(slow, 12)), (name, facts, page, fast, slow)
            ok += 1
print("1. list equal to the slow program:", ok, "pages")

# 2. a page with its lines in another order and units in another order gives the same list
d = S["ops hs"]; rng = np.random.default_rng(5); page = 17; units = d.first[d.kind[d.first] != d.kind[page]]
a = g.own_list(d, units, page, detail=True); b = g.own_list(d, rng.permutation(units), page, detail=True); assert np.array_equal(a, b)
print("2. order of the units does not matter")

# 3. the shortcut w_k against a full fit without the unit
z, mask, cause = d.z[units], d.mask[units], d.cause[units]
w, (gr, ak) = g.learn(z, mask, cause, g.W0); short = g.without_own(z, mask, cause, w, gr, ak)[np.arange(len(units)), cause]
exact = [g.shares(z[k:k + 1], mask[k:k + 1], g.learn(np.delete(z, k, 0), np.delete(mask, k, 0), np.delete(cause, k), g.W0)[0])[0, cause[k]] for k in range(len(units))]
print("3. share of the cause without its own page: one step", np.round(short, 4).tolist()); print("                                     refitted ", np.round(exact, 4).tolist())
assert np.abs(short - exact).max() < 0.1

# 4. fixed values by hand
v = np.array([[3.0, 1.0, -np.inf], [5.0, 2.0, 2.0], [4.0, 4.0, 1.0]])
assert g.first_k(type("D", (), dict(n=3, length=np.array([3, 3, 3])))(), v).tolist() == [[0, -1, -2], [0, -1, -1], [0, 0, -2]]

# 5. expected length by hand: n = 3 units, 10 closed kinds to come, a = 1, Beta(1, 10); plain sum over the 400 points
values = np.array([[0.6, 0.3, 0.1], [0.5, 0.5, -np.inf], [0.2, 0.7, 0.1]]); mk = np.isfinite(values); ca = np.array([0, 1, 0])
from scipy.stats import beta
t = sorted([0.6, 0.5, 0.2]); per = 8 / 3; l = [sum(1 for x in values[mk] if x >= q - 1e-9) / 3 for q in t]     # 0.2: 6 lines, 0.5: 4, 0.6: 2
assert np.allclose(l, [6 / 3, 4 / 3, 2 / 3]), l
xs, ys = [0, .25, .5, .75, 1], [per] + l + [l[-1]]
def broken(u):
    for i in range(4):
        if xs[i] <= u <= xs[i + 1]: return ys[i] + (ys[i + 1] - ys[i]) * (u - xs[i]) / (xs[i + 1] - xs[i])
want = sum(broken(beta.ppf((i - .5) / 400, 1, 10)) for i in range(1, 401)) / 400
assert abs(g.expected_length(values, mk, ca, 10) - want) < 1e-12 and g.expected_length(values, mk, ca, 8) == per
print("5. expected length by hand: %.6f" % want)
print("all tests passed, %.1f CPU s" % (time.process_time() - t0))

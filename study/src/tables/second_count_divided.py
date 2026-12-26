"""Second count (2026-12-26); like the first one it needs first_new.npz, which is not given out, and stands here to be read: the divided record on the last test (keys split.last* and the columns for the last test) and the interval over the ten records with nine closed kinds
on AIOps 2026 (keys last.nine_rec_low, last.nine_rec_high). It shares no code with the first count (src/study/split_rival.py, src/study/split_last.py): the
weights come from L-BFGS on the formula of the method, the cut from sorted shares and whole numbers, the intervals from own draws. Only the facts of the pages, the stored lists and the seeds of the random
divisions are the same, because they define what is counted.
It wrote results/paper/second_count_last.txt.     python3 -B src/tables/second_count_divided.py   (some minutes)"""
import collections, csv, math, os
import numpy as np
from scipy.optimize import minimize
P = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
H = os.path.join(P, "..", "results", "paper")
F = np.load("first_new.npz")
rows = lambda f: list(csv.DictReader(open(f"{H}/{f}", newline="", encoding="utf-8")))                    # noqa: E731
START = np.zeros(27)                                                                                      # one point for every unit of strength, whatever the signal, only rising load at zero; every fact is divided by its scale
for r in rows("table_facts.csv"):
    START[int(r["nr"]) - 1] = float(r["start"]) * float(r["scale"])
SIZES, out, bad = (9, 12, 14, 18, 20, 25, 30, 40, 50, 60, 80, 100), [], 0


class Pages:
    def __init__(self, k):
        page, kind, fact, cause = F[f"{k}/page"], F[f"{k}/kind"], F[f"{k}/fact"].astype(float), F[f"{k}/cause"]
        self.of = {}
        for i in range(int(page.max()) + 1):
            m = page == i
            self.of[int(kind[i])] = (fact[m], int(np.argmax(cause[m])))
            assert cause[m].sum() == 1

    def weights(self, teach):
        """minus the logarithms of the shares of the causes, plus 1.5 times the squared distance from the start"""
        if not len(teach):
            return START
        X = np.concatenate([self.of[j][0] for j in teach])
        n = np.array([len(self.of[j][0]) for j in teach])
        a = np.r_[0, np.cumsum(n)[:-1]]
        C = X[a + np.array([self.of[j][1] for j in teach])].sum(0)

        def loss(w):
            p = X @ w
            top = np.maximum.reduceat(p, a)
            e = np.exp(p - np.repeat(top, n))
            z = np.add.reduceat(e, a)
            return (top + np.log(z)).sum() - C @ w + 1.5 * ((w - START) ** 2).sum(), (e / np.repeat(z, n)) @ X - C + 3.0 * (w - START)
        return minimize(loss, START, jac=True, method="L-BFGS-B", options=dict(maxiter=5000, maxfun=20000, ftol=1e-16, gtol=1e-9)).x

    def share(self, w, j):
        p = self.of[j][0] @ w
        e = np.exp(p - p.max())
        return e / e.sum()

    def lists(self, teach, cut, new):
        """lines read and whether the cause is among them; the examples are the kinds of the cut without the new one, and the new one"""
        w, got = self.weights(teach), {}
        s = {j: self.share(w, j) for j in {*cut, *new}}
        for j in new:
            bar = sorted(s[i][self.of[i][1]] for i in cut if i != j)
            lost = (len(bar) + 1) // 10                                                                       # so many of the examples may be lost at the miss rate 1/10
            on = s[j] >= bar[lost - 1] - 1e-9 if lost else np.ones(len(s[j]), bool)
            got[j] = (int(on.sum()), bool(on[self.of[j][1]]))
        return got


size_of_cut = lambda n: 9 if n < 39 else 19 if n < 59 else 29                                              # noqa: E731
one = {(r["key"], r["kind"]): r for r in rows("rows_split_last.csv") if r["form"] == "size by rule"}
two = {(r["key"], int(r["closed_kinds"]), int(r["record"])): r for r in rows("rows_split_growing_last.csv") if r["form"] == "size by rule"}
full, grown, lists, differ = {}, collections.defaultdict(list), 0, 0.0
for k in ("net26", "rca100", "sock23"):
    s, z = Pages(k), np.load(f"{P}/../results/systems/{k}.npz")
    m, a, K = z["methods"].tolist(), int(np.argmin(np.abs(z["alphas"] - 0.10))), len(s.of)
    o, cut = m.index("own points"), size_of_cut(K - 1)
    ours = {int(z["kind"][i]): float(z["kind_lines"][i, o, a]) for i in np.flatnonzero(z["first"])}
    L, C = np.zeros(K), np.zeros(K)
    for d in range(60):
        order = np.random.default_rng([1, d]).permutation(K).tolist()
        for i in range(0, K, cut + 1):
            new = order[i:i + cut + 1]
            block = new + [j for j in order if j not in new][:cut + 1 - len(new)]                             # the last block is filled up with the first kinds of the order
            for j, (x, y) in s.lists([j for j in order if j not in block], block, new).items():
                L[j] += x / 60
                C[j] += y / 60
    for j in range(K):
        lists += 1
        differ = max(differ, abs(L[j] - float(one[k, str(z["kinds"][j])]["lines"])))
    full[k] = (L, np.array([ours[j] for j in range(K)]), C)
    for i, (n, draw) in enumerate(z["curve_at"].tolist()):
        if n in SIZES:
            order = np.random.default_rng([n, draw]).permutation(K)
            got = []
            for q in range(5):
                c = np.random.default_rng([2, n, draw, q]).permutation(order[:n]).tolist()
                got += [x for x, _ in s.lists(c[size_of_cut(n):], c[:size_of_cut(n)], order[n:n + 40].tolist()).values()]
            page = z["curve_page"][i]
            grown[k, n].append((np.mean(got), z["curve_page_lines"][i][page >= 0][:, o].astype(float).mean()))
            lists += 1
            differ = max(differ, abs(np.mean(got) - float(two[k, n, draw]["lines"])))
out.append(f"divided record: {lists} means over random divisions, largest difference between the two programs {differ:.4f} lines")
bad += differ > 0.35                                                                                      # a near tie may turn one list of sixty

V = {r["key"]: (float(r["value"]), r["rounding"]) for f in ("split_numbers.csv", "last_numbers.csv") for r in rows(f)}


def say(key, v, tol=0.0):
    global bad
    if key not in V:
        out.append(f"       {key:24s} no first count   second {v:.4f}")
        return
    old, f = V[key]
    show = lambda x: f"{100 * x:.0f}" if f == "pct0" else f"{x:{f}}" if f not in ("int", "word") else str(int(round(x)))   # noqa: E731
    ok = abs(old - v) <= tol if tol else show(old) == show(v)
    bad += not ok
    out.append(f"{'equal ' if ok else 'DIFFER'} {key:24s} first {old:.4f}  second {v:.4f}  printed {show(old)} / {show(v)}")


R = {k: x.sum() / y.sum() for k, (x, y, _) in full.items()}
g, logs = np.random.default_rng(7), []
for x, y, _ in full.values():
    i = g.integers(0, len(x), (5000, len(x)))
    logs.append(np.log(x[i].sum(1) / y[i].sum(1)))
q = np.exp(np.mean(logs, 0))
r = math.exp(sum(map(math.log, R.values())) / 3)
say("split.last", r - 1), say("split.last_low", np.quantile(q, 0.025) - 1, 0.015), say("split.last_high", np.quantile(q, 0.975) - 1, 0.015), say("split.last_saves", 1 - 1 / r)
say("split.last_net26", R["net26"] - 1), say("split.last_rca100", 1 - R["rca100"]), say("split.last_sock23", R["sock23"] - 1)
say("split.last_missed", sum((1 - c).sum() for _, _, c in full.values()))
say("split.last_longer", sum(v > 1 for v in R.values()))
T = {int(t["closed_kinds"]): t for t in rows("table_division.csv")}
for n in sorted({n for _, n in grown}):
    v = [np.mean([a for a, _ in x]) / np.mean([b for _, b in x]) for (_, m), x in grown.items() if m == n]
    t = T.get(n)
    old = float(t["last_ratio"]) if t and t.get("last_ratio") not in (None, "") else None
    here = math.exp(sum(map(math.log, v)) / len(v))
    out.append(f"{'       ' if old is None else 'equal  ' if f'{old:.2f}' == f'{here:.2f}' else 'DIFFER '}growing records, {n} closed kinds, {len(v)} systems: {here:.4f}" + ("" if old is None else f"  first {old:.4f}") + "  single " + " ".join(f"{x:.3f}" for x in v))
    bad += old is not None and f"{old:.2f}" != f"{here:.2f}"

with np.load(f"{P}/../results/systems/net26.npz") as z:                                                                  # nine closed kinds on AIOps 2026: from the stored single pages of every record
    m, at = z["methods"].tolist(), np.flatnonzero(z["curve_at"][:, 0] == 9)
    p, w = z["curve_page"], z["curve_page_lines"].astype(float)
    x = np.array([[w[i][p[i] >= 0][:, m.index(c)].mean() for c in ("own points", "rule: largest deviation first")] for i in at])
g = np.random.default_rng(2026)
d = sorted(float(np.divide(*x[g.integers(0, len(x), len(x))].sum(0))) for _ in range(40000))
say("last.nine_rec_low", d[1000], 0.012), say("last.nine_rec_high", d[-1000], 0.012)
out.append(f"       single records, ours / rule: {' '.join(f'{v:.2f}' for v in sorted(x[:, 0] / x[:, 1]))}; exact number of record samples: {math.comb(2 * len(x) - 1, len(x))}")
open(f"{H}/second_count_last.txt", "w").write("\n".join(out) + f"\n{sum(v[:6] in ('equal ', 'DIFFER') for v in out)} comparisons, {bad} differ\n")
print("\n".join(out), f"\n{sum(v[:6] in ('equal ', 'DIFFER') for v in out)} comparisons, {bad} differ")

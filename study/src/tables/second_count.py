"""Second count of the numbers that came with the revision (keys read.*, split.*, agent.first_*, last.lines_14, last.rate_05, last.rule_places, last.type_*), with other code than the first: plain sums from
the stored arrays and rows, own bootstrap, and an own small program of the divided record (weights by scipy's L-BFGS from the formula of the article, cut by sorting).
python3 -B scripts/second_count_r1.py   (about 30 s); writes results/second_count_r1.txt"""
import collections, csv, json, math, os
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
TOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
H = os.path.join(TOP, "results", "paper")
V = {r["key"]: (float(r["value"]), r["rounding"]) for f in ("read_numbers.csv", "split_numbers.csv", "agent_order_numbers.csv", "last_numbers.csv") for r in csv.DictReader(open(f"{H}/{f}", encoding="utf-8"))}
out, bad = [], 0
show = lambda v, f: f"{100 * v:.0f}" if f == "pct0" else f"{v:{f}}" if f != "int" else str(int(round(v)))                       # noqa: E731


def say(key, v, tol=0.0):
    global bad
    old, f = V[key]
    ok = show(old, f) == show(v, f) if not tol else abs(old - v) <= tol
    bad += not ok
    out.append(f"{'equal ' if ok else 'DIFFER'} {key:24s} first {old:.4f}  second {v:.4f}  printed {show(old, f)} / {show(v, f)}")


G, tot, logs, first = {}, collections.Counter(), [], []
for k in ("net26", "rca100", "sock23"):
    z = np.load(f"{TOP}/results/systems/{k}.npz")
    m, a = z["methods"].tolist(), int(np.argmin(np.abs(z["alphas"] - 0.1)))
    o, r = m.index("own points"), m.index("rule: largest deviation first")
    L, C, F, FC = z["time_lines_both"][:, :, a].astype(int), z["time_caught_both"][:, :, a], z["time_lines_A"][:, o, a].astype(int), z["time_caught_A"][:, o, a]
    G[k] = L[:, o].sum() / L[:, r].sum()
    kind = z["kind"][z["time_at"].ravel()]
    ids = sorted(set(kind.tolist()))
    by = np.array([[L[kind == i, o].sum(), L[kind == i, r].sum()] for i in ids])
    g = np.random.default_rng(99)
    logs.append([math.log(s[0] / s[1]) for s in (by[g.integers(0, len(ids), len(ids))].sum(0) for _ in range(4000))])
    tot += collections.Counter(pages=len(L), ours=int((~C[:, o]).sum()), rule=int((~C[:, r]).sum()), only_ours=int((~C[:, o] & C[:, r]).sum()), only_rule=int((C[:, o] & ~C[:, r]).sum()), first=int((~FC).sum()), both_lines=int(L[:, o].sum()), first_lines=int(F.sum()))
    if k == "net26":
        say("read.main_first", F.sum() / L[:, r].sum())
        n = z["time_more"][:, 0]
        say("read.main_early", L[n < 40, o].sum() / L[n < 40, r].sum()), say("read.main_late", L[n >= 80, o].sum() / L[n >= 80, r].sum())
        c = z["curve_at"][:, 0] == 14
        say("last.lines_14", z["curve_lines"][c][:, o, a].mean()), say("last.rule_14", z["curve_lines"][c][:, r, a].mean())
        t = z["left_at"][:, 1]
        say("last.type_ratio", z["left_lines"][t == "type"][:, o, a].astype(float).mean() / z["left_lines"][t == "type control"][:, o, a].astype(float).mean() - 1)
        say("last.type_caught", z["left_caught"][t == "type"][:, o, a].mean()), say("last.type_control", z["left_caught"][t == "type control"][:, o, a].mean())
    if k == "rca100":
        e = m.index("equal points")
        say("read.rca_ours", L[:, o].mean()), say("read.rca_start", L[:, e].mean())
    f = z["first"]
    K = z["kind_lines"][f].astype(float)
    a5, p = int(np.argmin(np.abs(z["alphas"] - 0.05))), m.index("rule: first K services by largest deviation")
    first.append((math.log(K[:, o, a5].sum() / K[:, r, a5].sum()), math.log(K[:, o, a].sum() / K[:, p, a].sum())))
say("read.main", G["net26"]), say("read.last", math.exp(sum(map(math.log, G.values())) / 3))
q = np.exp(np.mean(logs, 0))
say("read.last_low", np.quantile(q, 0.025), 0.012), say("read.last_high", np.quantile(q, 0.975), 0.012)
say("read.missed", tot["ours"]), say("read.missed_rule", tot["rule"]), say("read.pages", tot["pages"]), say("read.only_ours", tot["only_ours"]), say("read.only_rule", tot["only_rule"]), say("read.missed_first", tot["first"])
n = tot["only_ours"] + tot["only_rule"]
say("read.p_value", 2 * sum(math.comb(n, i) for i in range(tot["only_rule"] + 1)) / 2 ** n), say("read.first_saves", 1 - tot["first_lines"] / tot["both_lines"])
say("last.rate_05", math.exp(np.mean([x for x, _ in first]))), say("last.rule_places", math.exp(np.mean([x for _, x in first])))
R = [r for r in csv.DictReader(open(f"{H}/rows_read.csv")) if r["key"] not in ("net26", "rca100", "sock23")]
say("read.opened_missed", sum(r["ours_caught"] == "0" for r in R)), say("read.opened_missed_rule", sum(r["rule_caught"] == "0" for r in R))
S = collections.defaultdict(lambda: [0.0, 0.0])
for r in csv.DictReader(open(f"{H}/rows_split.csv", encoding="utf-8")):
    S[r["form"], r["key"]][0] += float(r["lines"])
    S[r["form"], r["key"]][1] += float(r["ours"])
for f, key in (("size by rule", "split.rule"), ("two halves", "split.halves")):
    v = [a / b for (g, _), (a, b) in S.items() if g == f]
    say(key, math.exp(sum(map(math.log, v)) / len(v)) - 1)
W = collections.defaultdict(lambda: [0.0, 0.0])
for r in csv.DictReader(open(f"{H}/rows_split_growing.csv", encoding="utf-8")):
    if r["form"] == "size by rule":
        W[int(r["closed_kinds"]), r["key"]][0] += float(r["lines"])
        W[int(r["closed_kinds"]), r["key"]][1] += float(r["ours"])
for n, key, f in ((9, "split.k9", lambda x: x - 1), (12, "split.k12", lambda x: x), (14, "split.k14", lambda x: 1 - x), (18, "split.k18", lambda x: 1 - x), (20, "split.k20", lambda x: x - 1), (30, "split.k30", lambda x: x - 1)):
    v = [a / b for (s, _), (a, b) in W.items() if s == n]
    say(key, f(math.exp(sum(map(math.log, v)) / len(v))))
A = list(csv.DictReader(open(f"{H}/agent_orders.csv", encoding="utf-8")))
for c in ("ours", "start", "largest", "baro", "nsigma", "cie"):
    say(f"agent.first_{c}", sum(float(r[c]) for r in A) / len(A))

# the divided record once more with an own program: 20 random orders on three systems, blocks as in the first program
import sys                                                                                                                      # noqa: E402
F = np.load(f"{TOP}/results/rivals/first17.npz")
sys.path[:0] = [f"{TOP}/src/study"]
import split_rival as P                                                                                                        # noqa: E402   (only to compare with)
start = np.r_[np.array(P.START[:18]), np.zeros(9)]
diff = count = 0
for k, cut in (("market2", 9), ("re2_ob", 9), ("bank", 19)):
    page, fact, cause = F[f"{k}/page"], F[f"{k}/fact"].astype(float), F[f"{k}/cause"]
    kind = F[f"{k}/kind"]
    X = {int(kind[i]): (fact[page == i], int(np.flatnonzero(cause[page == i])[0])) for i in range(page.max() + 1)}
    s = P.System(F, k)
    for o in range(4):
        order = np.random.default_rng([1, o]).permutation(len(X)).tolist()
        for a in range(0, len(X), cut + 1):
            block = (order + order)[a:a + cut + 1]
            teach = [j for j in order if j not in block]

            def loss(w):
                v, g = 1.5 * ((w - start) ** 2).sum(), 3.0 * (w - start)
                for j in teach:
                    x, c = X[j]
                    p = x @ w
                    v += logsumexp(p) - p[c]
                    g = g + np.exp(p - logsumexp(p)) @ x - x[c]
                return v, g
            w = minimize(loss, start, jac=True, method="L-BFGS-B", options=dict(maxiter=2000, ftol=1e-15, gtol=1e-9)).x if teach else start
            share = {j: np.exp(X[j][0] @ w - logsumexp(X[j][0] @ w)) for j in block}
            theirs = dict(zip(order[a:a + cut + 1], s.judge(np.array(sorted(teach)), np.array(block), order[a:a + cut + 1])))
            for j in order[a:a + cut + 1]:
                bar = sorted(share[i][X[i][1]] for i in block if i != j)
                lost = int(0.1 * (cut + 1) + 1e-9)                                                                               # so many of the cut + 1 examples may be lost
                mine = int((share[j] >= bar[lost - 1] - 1e-7).sum())
                count += 1
                diff += mine != theirs[j][0]
out.append(f"divided record, own program against the first: {count} lists, {diff} different")
print("\n".join(out), f"\n{len(out) - 1} numbers, {bad} differ")

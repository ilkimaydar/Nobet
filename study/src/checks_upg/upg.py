"""Analyses A to D of plans/PLAN_UPG.md.   python3 -B upg.py PART [PART ...]   with PART in check, main, ablate, sens, wait, time
Writes <part>.csv to the output folder of common.py: one row per system, page and variant (lines on the list, cause on it). Study programs of the tree are used unchanged; only the extra variants are written here."""
import csv, json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.dont_write_bytecode = True
import numpy as np
from common import D, R, PULL, OUT, load
from homelist.points import TIE, Units, learn, without_itself, share
from homelist.reading import chances, chances_fixed

ALPHA, DELAY, LEAST = 0.10, 1200, 9
SCORES = ("share", "rank", "cumulative", "margin", "points")
COLS = {"all": list(range(27)), "no strength": list(range(9, 27)), "no time": [*range(9), *range(15, 27)], "no count": [*range(15), *range(18, 27)],
        "no rankers": list(range(18)), "rankers only": list(range(18, 27)), "strength only": list(range(9))}


def ours_scores(u: Units, start, pull, fact):
    """homelist.reading.chances, giving the chance under five conformity scores computed from the same weights."""
    if u.n == 0:
        return np.ones((len(fact), len(SCORES)))
    n, m, d = u.n, len(fact), fact.shape[1]
    size = np.r_[np.bincount(u.page), m]
    x, there = np.zeros((n + 1, size.max(), d)), np.arange(size.max()) < size[:, None]
    x[there] = np.r_[u.fact, fact]
    target, guess = u.fact[u.cause], learn(u, start, pull)

    def shares(points):
        points = np.where(there[:, :, None], points, -np.inf)
        e = np.exp(points - points.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def bends(p, mean):
        r = x * np.sqrt(p)[:, :, None]
        return r.transpose(0, 2, 1) @ r - mean[:, :, None] * mean[:, None, :]

    v, xt = np.repeat(guess[None], m, 0), x.transpose(0, 2, 1)
    p0 = shares((x @ guess)[:, :, None])
    bend = np.linalg.inv(bends(p0[:, :, 0], (xt @ p0)[:, :, 0]).sum(0) + pull * np.eye(d))
    for _ in range(60):
        slope = (xt @ shares(x @ v.T)).sum(0).T - target.sum(0) - fact + pull * (v - start)
        step = slope @ bend
        v = v - step
        if np.abs((slope * step).sum(1)).max() < 1e-20:
            break
    else:
        v = np.array([learn(u.plus(fact, s), start, pull, guess) for s in range(m)])
    p, out = shares(x @ v.T), np.empty((m, len(SCORES)))
    means, slope = (xt @ p).transpose(2, 0, 1), np.empty((n + 1, d))
    cause = np.concatenate([target, np.zeros((1, d))])
    at = np.r_[np.flatnonzero(u.cause) - np.r_[0, np.cumsum(size[:-1])[:-1]], 0]
    rows = np.arange(n + 1)
    for s in range(m):
        cause[-1], at[-1] = fact[s], s
        b = bends(p[:, :, s], means[s])
        slope[:] = means[s] - cause
        w = v[s] + np.linalg.solve(b.sum(0) + pull * np.eye(d) - b, slope[:, :, None])[:, :, 0]
        z = np.einsum("kld,kd->kl", x, w)
        q = shares(z[:, :, None])[:, :, 0]
        mine = q[rows, at]
        ge = there & (q >= mine[:, None] - TIE)
        zo = np.where(there, z, -np.inf)
        zo[rows, at] = -np.inf
        conf = (mine, -ge.sum(1).astype(float), -(q * ge).sum(1), z[rows, at] - zo.max(1), z[rows, at])
        for j, c in enumerate(conf):
            out[s, j] = (c <= c[-1] + TIE).sum() / (n + 1)
    return out


def others(u: Units, start, pull, fact):
    """plug-in, cross-conformal and in-sample lists from the same facts and learner: chance of every line"""
    if u.n == 0:
        return np.ones((len(fact), 3))
    n, m = u.n, len(fact)
    first = np.flatnonzero(np.r_[True, u.page[1:] != u.page[:-1]])
    w = learn(u, start, pull)
    new = share(fact @ w, np.zeros(m, int), np.array([0]))
    plug = chances_fixed(without_itself(u, w, pull)[u.cause], new)
    ins = chances_fixed(share(u.fact @ w, u.page, first)[u.cause], new)
    count = np.ones(m)
    for k in range(n):
        keep = u.page != k
        page = u.page[keep] - (u.page[keep] > k)
        wk = learn(Units(u.fact[keep], page, u.cause[keep]), start, pull, w) if n > 1 else start
        mine = u.fact[u.page == k]
        t = share(mine @ wk, np.zeros(len(mine), int), np.array([0]))[u.cause[u.page == k]][0]
        count += t <= share(fact @ wk, np.zeros(m, int), np.array([0])) + TIE
    return np.column_stack([plug, count / (n + 1), ins])


def on(c):
    return c > ALPHA + TIE


def rows_of(s, i, names, chance):
    z = s.at_fault[s.page == i]
    return [(s.name, i, str(s.kinds[s.kind[i]]), nm, int(on(chance[:, j]).sum()), int(on(chance[:, j])[z].any()), int((s.page == i).sum())) for j, nm in enumerate(names)]


def write(name, head, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(head)
        w.writerows(rows)


HEAD = ("system", "page", "kind", "variant", "lines", "caught", "offered")


def kind_pages(s):
    first = R.firsts(s, np.arange(s.n))
    for i in first:
        yield i, R.units(s, R.firsts(s, np.flatnonzero(s.kind != s.kind[i])))[0]


def sub(u, cols):
    return Units(u.fact[:, cols], u.page, u.cause)


def run_check(S):
    for k, s in S.items():
        for i, u in list(kind_pages(s))[:3]:
            f = s.fact[s.page == i]
            a = chances(u, D.START, PULL, f)
            b = ours_scores(u, D.START, PULL, f)[:, 0]
            assert np.allclose(a, b), (k, i)
    print("check: own copy of the construction equals homelist.reading.chances on 3 pages of all", len(S), "systems")


def run_main(S):
    rows = []
    for k, s in S.items():
        t = time.process_time()
        for i, u in kind_pages(s):
            f = s.fact[s.page == i]
            rows += rows_of(s, i, ["score " + x for x in SCORES], ours_scores(u, D.START, PULL, f))
            rows += rows_of(s, i, ["plug-in", "cross-conformal", "in-sample"], others(u, D.START, PULL, f))
        print(k, round(time.process_time() - t, 1), "s", flush=True)
    write("main", HEAD, rows)


def run_ablate(S):
    rows = []
    for k, s in S.items():
        t = time.process_time()
        for i, u in kind_pages(s):
            f = s.fact[s.page == i]
            for nm, cols in COLS.items():
                rows += rows_of(s, i, [nm], chances(sub(u, cols), D.START[cols], PULL, f[:, cols])[:, None])
        print(k, round(time.process_time() - t, 1), "s", flush=True)
    write("ablate", HEAD, rows)


def run_sens(S):
    rows = []
    for k, s in S.items():
        t = time.process_time()
        for i, u in kind_pages(s):
            f = s.fact[s.page == i]
            for pull in (0.3, 1.0, 10.0, 30.0):
                rows += rows_of(s, i, [f"pull {pull:g}"], chances(u, D.START, pull, f)[:, None])
            rows += rows_of(s, i, ["start zero"], chances(u, np.zeros(27), PULL, f)[:, None])
        print(k, round(time.process_time() - t, 1), "s", flush=True)
    write("sens", HEAD, rows)


def run_wait(_):
    rows, counts = [], []
    for wait in (0, 30, 60, 120):
        S = load("all", wait=wait)
        for k, s in S.items():
            counts.append((k, wait, s.counts["incidents"], s.counts["asked"], s.counts["spoke"]))
            for i, u in kind_pages(s):
                f = s.fact[s.page == i]
                z = s.at_fault[s.page == i]
                c = chances(u, D.START, PULL, f)
                rule = chances_fixed(s.value[:, s.methods.index("rule: largest deviation first")][np.isin(s.page, R.firsts(s, np.flatnonzero(s.kind != s.kind[i])))][u.cause],
                                     s.value[:, s.methods.index("rule: largest deviation first")][s.page == i])
                for nm, cc in ((f"wait {wait}", c), (f"rule wait {wait}", rule)):
                    rows.append((s.name, str(s.case[i]), str(s.kinds[s.kind[i]]), nm, int(on(cc).sum()), int(on(cc)[z].any()), len(f)))
            print(wait, k, flush=True)
    write("wait", HEAD, rows)
    write("wait_counts", ("system", "wait", "incidents", "asked", "spoke"), counts)


def run_time(S):
    names = [*("score " + x for x in SCORES), "plug-in", "cross-conformal", "in-sample"]
    rows = []
    for k, s in S.items():
        if k.startswith("re"):
            continue
        t = time.process_time()
        for i in range(s.n):
            old = np.flatnonzero(s.when + DELAY < s.when[i])
            if not len(old) or len(np.unique(s.kind[old])) < LEAST:
                continue
            f, z = s.fact[s.page == i], s.at_fault[s.page == i]
            got = {}
            for which, pages in (("A", R.firsts(s, old)), ("B", old)):
                u = R.units(s, pages)[0]
                got[which] = on(np.column_stack([ours_scores(u, D.START, PULL, f), others(u, D.START, PULL, f)]))
            new = int(not np.any(s.kind[old] == s.kind[i]) and i in R.firsts(s, np.arange(s.n)))
            for j, nm in enumerate(names):
                a, b = got["A"][:, j], got["B"][:, j]
                rows.append((k, i, str(s.kinds[s.kind[i]]), nm, int(a.sum()), int(a[z].any()), int(b.sum()), int(b[z].any()), int((a | b).sum()), int((a | b)[z].any()), new, len(f)))
        print(k, round(time.process_time() - t, 1), "s", flush=True)
    write("time", ("system", "page", "kind", "variant", "lines_A", "caught_A", "lines_B", "caught_B", "lines_both", "caught_both", "new", "offered"), rows)


if __name__ == "__main__":
    parts = sys.argv[1:]
    S = load("all") if set(parts) - {"wait"} else {}
    for p in parts:
        t0 = time.time()
        print("==", p, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flush=True)
        globals()["run_" + p](S)
        print("==", p, "done", round(time.time() - t0), "s wall", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flush=True)

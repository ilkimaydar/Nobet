#!/usr/bin/env python3
"""Checks the statements of our experiments by numbers, on random and on hostile pages. About a minute.

1 the faulty service is seldom missed: let every one of n + 1 examples be the new one once; at most floor(alpha (n + 1)) causes may be missed, whatever the facts are
2 the fast form of the list gives the numbers of the rule word for word
3 hidden causes make lists long (at least H - floor(alpha (n + 1)) lists hold more than half of the healthy services)
4 no cut escapes: a list from any fixed ranking that misses at most alpha holds on average at least the part (h - alpha) / 2 of the healthy services
5 the plain way, one set of weights from the closed examples alone, can miss every cause of a new kind"""
import sys

import numpy as np

from nobet.points import Units
from nobet.reading import chances, chances_slow, hidden, known_values, least, on_list

rng = np.random.default_rng(20261224)


def pages(n, d, kind):
    """n pages with d facts: helpful, useless, misleading, tied, or with one page that is unlike all others"""
    size = rng.integers(1, 8, n)
    page = np.repeat(np.arange(n), size)
    cause = np.zeros(len(page), bool)
    cause[np.r_[0, np.cumsum(size)[:-1]] + rng.integers(0, size)] = True
    x = rng.normal(size=(len(page), d))
    if kind == "helpful":
        x[cause] += 1.5
    if kind == "misleading":
        x[cause] -= 1.0
    if kind == "tied":
        x = np.round(x)
    if kind == "one stranger":
        x[page == 0] *= 8
    return Units(x, page, cause)


def main():
    ok = []

    def check(name, good, more):
        ok.append(bool(good))
        print(f"{'PASS' if good else 'FAIL'}  {name}: {more}", flush=True)
    worst, turns, far, broken = -9, 0, 0.0, 0
    for i in range(150):
        kind = ("helpful", "useless", "misleading", "tied", "one stranger")[i % 5]
        n1, alpha = int(rng.integers(8, 21)), float(rng.choice([0.05, 0.1, 0.2, 0.3]))
        u, w = pages(n1, 3, kind), np.ones(3)
        missed, long_ = 0, 0
        reached = known_values(u, w, 3.0)
        H = int(hidden(reached, u).sum())
        for p in range(n1):
            rest, new = u.take(np.flatnonzero(np.arange(n1) != p)), u.page == p
            c = chances(rest, w, 3.0, u.fact[new])
            if i < 25 and p < 4:
                far = max(far, np.abs(c - chances_slow(rest, w, 3.0, u.fact[new])).max())
            on, bad = on_list(c, alpha), u.cause[new]
            missed += not on[bad][0]
            long_ += (~bad).any() and on[~bad].mean() > 0.5
        turns += n1
        worst = max(worst, missed - int(np.floor(alpha * n1 + 1e-9)))
        broken += long_ < H - int(np.floor(alpha * n1 + 1e-9))
    check("1 the faulty service is seldom missed", worst <= 0, f"150 sets of examples, {turns} turns, most misses above the bound: {max(worst, 0)}")
    check("2 fast form of the list", far < 1e-9, f"100 pages, largest difference {far:.1e}")
    check("3 hidden causes make lists long", broken == 0, f"150 sets, {broken} against the statement")
    least_gap = 9.0
    for _ in range(400):
        m, h, cut = int(rng.integers(2, 12)), rng.uniform(0, 1), rng.uniform(-2, 2)
        s = rng.normal(size=(4000, m + 1))
        s[:, 0] += np.where(rng.random(4000) < h, -1.0, 2.0)                             # column 0 is the cause
        on = s >= cut
        above = ((s[:, 1:] > s[:, :1]).sum(1) + 0.5 * (s[:, 1:] == s[:, :1]).sum(1)) / m
        alpha, share = 1 - on[:, 0].mean(), (above > 0.5).mean()
        least_gap = min(least_gap, on[:, 1:].mean() - (share - alpha) / 2)
    check("4 no cut escapes", least_gap >= 0, f"400 rankings and cuts, smallest distance to the bound {least_gap:.3f}")
    n, N, plain, ours = 12, 40, 0, 0
    for _ in range(500):                                                                 # a learner that gives twice the weight to services that have been at fault
        closed = rng.permutation(N)[:n + 1]
        share = lambda s, seen: (2.0 if s in seen else 1.0) / (N + len(seen))            # noqa: E731
        old, new = set(closed[:n].tolist()), int(closed[n])
        reached = [share(s, old - {s}) for s in old]
        plain += 1 + sum(v <= share(new, old) + 1e-12 for v in reached) <= 0.1 * (n + 1)
        full = old | {new}
        t = share(new, full - {new})
        ours += 1 + sum(share(s, full - {s}) <= t + 1e-12 for s in old) <= 0.1 * (n + 1)
    check("5 the new page has to join the examples", plain == 500 and ours == 0, f"500 new kinds: the plain way misses {plain}, the rule of our experiments {ours}")
    check("closed kinds that are needed", [least(a) for a in (0.2, 0.1, 0.05)] == [4, 9, 19], "4, 9 and 19 at 0.20, 0.10 and 0.05")
    print(f"{sum(ok)} of {len(ok)} checks passed")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())

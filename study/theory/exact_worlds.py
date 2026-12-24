"""the proof check: section 3 and 4 of THEORY.md version 7, own program, exact fractions.
Learner: weights = start + sum over the units of (facts of the cause - mean facts of the page), unit k judged with its own summand taken out again
(a one-step learner that treats units alike, all whole numbers after scaling); share of a line = 2^points / sum of 2^points, exact.
A. Theorem 1 and Proposition 3: every unit once the new one, every line of its page once supposed to be the cause.
B. The mean length over the turns = expected length with n closed units (statement 'The length to expect now') against direct enumeration of random orders.
C. 'The length to expect later': Beta law of the bar, by complete enumeration on a small discrete population with distinct values.
D. Order of time: stream of incidents; kinds appear by how often they SPEAK. Condition 'how often a kind occurs tells nothing about its alarms' enough?
E. Closing takes time and hard incidents take longer."""
import random
from fractions import Fraction as F
from itertools import permutations, product
from math import comb
rng = random.Random(24)
def share(w, page, c):
    p = [sum(a * b for a, b in zip(w, x)) for x in page]; m = min(p); return F(2 ** (p[c] - m), sum(2 ** (q - m) for q in p))
def step(page, c):                              # |page| divides the common denominator 12, so points stay whole numbers
    m = len(page); return [12 * page[c][j] - 12 * sum(x[j] for x in page) // m for j in range(len(page[0]))]
def chance(units, new_page, s, w0):
    U = units + [(new_page, s)]; G = [step(*u) for u in U]; w = [a + sum(g[j] for g in G) for j, a in enumerate(w0)]
    T = [share([a - b for a, b in zip(w, g)], *u) for u, g in zip(U, G)]; return F(sum(t <= T[-1] for t in T), len(U))
bad = reach = prop3 = N = 0
for _ in range(700):
    n1 = rng.randint(3, 6); d = rng.randint(1, 2); w0 = [rng.randint(-1, 1) for _ in range(d)]
    U = []
    for _ in range(n1):
        m = rng.choice([1, 2, 3, 4]); page = [tuple(rng.randint(0, 1) for _ in range(d)) for _ in range(m)]
        U.append((page, rng.randrange(m)))
    if rng.random() < .3: U[1] = U[0]                                                       # copies
    al = F(rng.randint(1, 5), rng.choice([5, 6, 7])); miss = H = longer = 0
    if al >= 1: continue
    for i in range(n1):
        page, c = U[i]; rest = U[:i] + U[i + 1:]; C = [chance(rest, page, s, w0) for s in range(len(page))]; lst = [s for s in range(len(page)) if C[s] > al]; miss += c not in lst
        inn = [s for s in range(len(page)) if s != c]
        if inn:
            place = (sum(C[s] > C[c] for s in inn) + F(sum(C[s] == C[c] for s in inn), 2)) / len(inn); hid = place > F(1, 2); H += hid; longer += F(sum(s in lst for s in inn), len(inn)) > F(1, 2)
    top = (al * n1).__floor__(); N += 1; bad += miss > top; reach += miss == top; prop3 += longer < H - top
print("A. worlds", N, "| more causes missed than floor(alpha (n+1)):", bad, "| exactly this number:", reach, "| Proposition 3 violated:", prop3)
# C. later length: fixed values, continuous law approximated by all subsets of a population with distinct ranks: P(a-th smallest of n sits at rank r) is hypergeometric; compare Beta mean
for n, a in ((9, 1), (19, 2), (29, 3)):
    M = 400; mean = sum(F(r, M) * F(comb(r - 1, a - 1) * comb(M - r, n - a), comb(M, n)) for r in range(1, M + 1)); print("C. n", n, "a", a, "mean place of the bar", round(float(mean), 4), "Beta(a, n+1-a) mean", round(a / (n + 1), 4))
# D. kinds: value of the unit's cause v (small = badly shown). Frequencies are dealt at random to the kinds, so they tell nothing about v.
#    A hard kind (small v) speaks less often. Exact probability that the page of the (n+1)-th kind in the order of first SPEAKING incidents is missed, n = 3, alpha = 1/4.
def miss_new(weights, v, n, al):
    """kinds in the order of their first speaking incident = successive sampling proportional to weights (rate of speaking incidents)"""
    K = len(v); tot = F(0); p_all = F(0)
    for order in permutations(range(K), n + 1):
        p, left = F(1), sum(weights)
        for k in order: p *= F(weights[k]) / left; left -= weights[k]
        c = F(1 + sum(v[j] <= v[order[-1]] for j in order[:-1]), n + 1); tot += p * (c <= al); p_all += p
    assert p_all == 1; return tot
v = [1, 2, 3, 4, 5, 6]; n, al = 3, F(1, 4); freq = [1, 1, 1, 1, 1, 1]
print("D. equal frequencies, every incident speaks: miss", miss_new(freq, v, n, al), "= alpha", al)
speak = [F(1, 10), F(1, 5), 1, 1, 1, 1]
print("   equal frequencies, the two worst shown kinds speak in 1 of 10 and 1 of 5 incidents: miss of the 4th kind", miss_new([f * s for f, s in zip(freq, speak)], v, n, al), "=", round(float(miss_new([f * s for f, s in zip(freq, speak)], v, n, al)), 3))
al2 = F(1, 6); print("   last of the six kinds, alpha 1/6:", round(float(miss_new([f * s for f, s in zip(freq, speak)], v, 5, al2)), 3))
# E. exchangeable kinds, one incident each, a page a day; an incident whose cause is badly shown (one of the two smallest values of six) stays open for ever
tot = cnt = 0
for order in permutations(range(6)):
    new = order[-1]; closed = [j for j in order[:-1] if v[j] > 2]; m = len(closed); c = F(1 + sum(v[j] <= v[new] for j in closed), m + 1); tot += c <= al; cnt += 1
print("E. hard incidents are not closed yet when the next kind comes: miss", F(tot, cnt), "at alpha", al)

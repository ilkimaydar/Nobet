"""Run D of plans/PLAN_REF2.md: a second fault laid over the page, last test, the article's construction on the eighteen facts.   python3 -B r10.py
Needs NOBET_ALL_ALARMS (see common.py).
Writes r10_two.csv (one row per system and page) to the output folder."""
import csv, time
from dataclasses import replace
from common import *



def lay_over(a, q, mate):
    """as study_e/extra_e.py: the alarms that a second incident raised after its own fault, laid on top; its cause is not asked for"""
    one, two = near(a, q, WAIT), near(a, Questions(mate, q.time, q.asked_by), WAIT)
    two = two.rows(two.age <= q.time[two.question])
    cat = {f: np.concatenate([getattr(one, f), getattr(two, f)]) for f in ("question", "kind", "severity", "age", "source", "size")}
    cat["cause"] = np.concatenate([one.cause, np.zeros(len(two), dtype=bool)])
    o = np.lexsort((-cat["age"], cat["question"]))
    return replace(one, **{f: v[o] for f, v in cat.items()})


A = untrimmed()
rows = []
for k in A:
    a, ids = A[k]
    s = table_of(a, k, *article_pages(a, k, ids))
    t0 = time.time()
    rng = np.random.default_rng(5)
    mate = np.array([rng.choice(s.case[s.kind != s.kind[i]]) for i in range(s.n)])
    t = lay_over(a, Questions(s.case, s.time, s.asked), mate)
    x, of_row = lines(t), pairs(t)[0]
    value = np.full(len(x.question), -np.inf)
    np.maximum.at(value, of_row, rules(t)[RULE])
    for i in range(s.n):
        u, r = units(s, R.firsts(s, np.flatnonzero(s.kind != s.kind[i])))
        one, two = s.page == i, x.question == i
        got = []
        for fact, val, z in ((s.fact[one], s.val[one], s.at_fault[one]), (x.fact[two], value[two], x.cause[two])):
            p, q = ours(u, fact), rule_list(s, u, r, val)
            got += [int(p.sum()), int(p[z].any()), int(q.sum()), int(q[z].any()), len(fact)]
        rows.append((k, i, int(s.kind[i]), *got))
    print(k, s.n, "pages", round(time.time() - t0, 1), "s", flush=True)
with open(f"{OUT}/r10_two.csv", "w", newline="") as h:
    w = csv.writer(h)
    w.writerow(("system", "page", "kind", "ours_one", "ours_one_caught", "loudest_one", "loudest_one_caught", "offered_one", "ours_two", "ours_two_caught", "loudest_two", "loudest_two_caught", "offered_two"))
    w.writerows(rows)
print("done", flush=True)

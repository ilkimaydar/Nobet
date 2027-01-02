"""Run B of plans/PLAN_REF2.md: the order of time with a later closing (1,200 s, 4 h, 1 day), 27 facts, ours and the loudest-first rule.   python3 -B r7.py
Writes r7_time.csv (one row per system, delay and page) to the output folder. The run with 1,200 s is checked against results/paper/opened_time.csv.
Without the files of AIOps 2026, net26 is left out."""
import csv, time
from common import *

CLOCKED = ("inesc_ob", "inesc_ss", "ops_hs", "ops_otel-demo", "ops_ts", "a25", "bank", "isp", "market1", "market2", *LAST)
STORED = {r["key"]: r for r in csv.DictReader(open(f"{TABLES_IN}/opened_time.csv", newline="", encoding="utf-8"))}
assert set(STORED) == set(CLOCKED)
S = {k.replace(" ", "_"): s for k, s in load("all").items()}
rows = []
for delay in (1200, 14400, 86400):
    for k in CLOCKED:
        if k not in S:
            continue
        s, t0 = S[k], time.time()
        v = s.value[:, s.methods.index("rule: largest deviation first")]
        first_of_kind = set(R.firsts(s, np.arange(s.n)).tolist())
        got = []
        for i in range(s.n):
            old = np.flatnonzero(s.when + delay < s.when[i])
            if not len(old) or len(np.unique(s.kind[old])) < LEAST:
                continue
            new, z = s.page == i, s.at_fault[s.page == i]
            lists = []
            for pages in (R.firsts(s, old), old):
                u, r = units(s, pages)
                lists.append((ours(u, s.fact[new], D.START), on(chances_fixed(v[r][u.cause], v[new]))))
            a, b = lists[0][0] | lists[1][0], lists[0][1] | lists[1][1]
            fresh = int(not np.any(s.kind[old] == s.kind[i]) and i in first_of_kind)
            got.append((k, delay, i, int(s.kind[i]), fresh, int(lists[0][0].sum()), int(lists[0][0][z].any()), int(a.sum()), int(a[z].any()), int(b.sum()), int(b[z].any()), int(new.sum()), len(np.unique(s.kind[old]))))
        if delay == 1200:
            q = STORED[k]
            mine = (len(got), sum(g[4] for g in got), sum(g[6] for g in got if g[4]), sum(g[8] for g in got), sum(g[10] for g in got),
                    round(float(np.mean([g[7] for g in got])), 3), round(float(np.mean([g[9] for g in got])), 3))
            theirs = (int(q["pages"]), int(q["new"]), int(q["A_new"]), int(q["both"]), int(q["rule"]), float(q["lines_both"]), float(q["lines_rule"]))
            assert mine == theirs, (k, mine, theirs)
        rows += got
        print(delay, k, len(got), "pages", round(time.time() - t0, 1), "s", flush=True)
with open(f"{OUT}/r7_time.csv", "w", newline="") as h:
    w = csv.writer(h)
    w.writerow(("system", "delay_s", "page", "kind", "new", "ours_A", "ours_A_caught", "ours", "ours_caught", "loudest", "loudest_caught", "offered", "closed_kinds"))
    w.writerows(rows)
print("done", flush=True)

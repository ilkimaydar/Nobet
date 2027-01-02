"""Run C of plans/PLAN_REF2.md: both lists with the full record (the agent reads their union), all twenty systems, 27 facts.   python3 -B r8.py
Writes r8_union.csv (one row per system and first page of a kind) to the output folder. The first list alone is checked against results/paper/opened_ratio.csv and,
for the last test, results/systems. Without the files of AIOps 2026, net26 is left out."""
import csv, time
from common import *

RATIO = {(r["key"], r["against"]): r for r in csv.DictReader(open(f"{TABLES_IN}/opened_ratio.csv", newline="", encoding="utf-8"))}
S = {k.replace(" ", "_"): s for k, s in load("all").items()}
rows = []
for k, s in S.items():
    t0 = time.time()
    v = s.value[:, s.methods.index("rule: largest deviation first")]
    got = []
    for i in R.firsts(s, np.arange(s.n)):
        other = np.flatnonzero(s.kind != s.kind[i])
        new, z = s.page == i, s.at_fault[s.page == i]
        lists = []
        for pages in (R.firsts(s, other), other):
            u, r = units(s, pages)
            lists.append((ours(u, s.fact[new], D.START), on(chances_fixed(v[r][u.cause], v[new]))))
        a, b = lists[0][0] | lists[1][0], lists[0][1] | lists[1][1]
        got.append((k, int(i), int(s.kind[i]), int(lists[0][0].sum()), int(lists[0][0][z].any()), int(a.sum()), int(a[z].any()), int(lists[0][1].sum()), int(lists[0][1][z].any()), int(b.sum()), int(b[z].any()), int(new.sum())))
    ours_first, loud_first = float(np.mean([g[3] for g in got])), float(np.mean([g[7] for g in got]))
    q = RATIO[k, "rule: largest deviation first"]
    assert abs(ours_first / loud_first - float(q["ratio"])) < 5e-4, (k, ours_first / loud_first, q["ratio"])
    if k in LAST:
        d = np.load(f"{SYSTEMS}/{k}.npz", allow_pickle=False)
        at = {m: j for j, m in enumerate(d["methods"].tolist())}
        for g in got:
            assert g[3] == d["kind_lines"][g[1], at["own points"], 1] and g[7] == d["kind_lines"][g[1], at["rule: largest deviation first"], 1], (k, g[1])
    rows += got
    print(k, len(got), "kinds: first list", round(ours_first, 3), "both", round(float(np.mean([g[5] for g in got])), 3), "rule", round(loud_first, 3), "rule both", round(float(np.mean([g[9] for g in got])), 3), round(time.time() - t0, 1), "s", flush=True)
with open(f"{OUT}/r8_union.csv", "w", newline="") as h:
    w = csv.writer(h)
    w.writerow(("system", "page", "kind", "ours_first", "ours_first_caught", "ours_both", "ours_both_caught", "loudest_first", "loudest_first_caught", "loudest_both", "loudest_both_caught", "offered"))
    w.writerows(rows)
print("done", flush=True)

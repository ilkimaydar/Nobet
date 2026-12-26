"""The divided record on the three systems of the last test (asked for by a last review inside the project, 2026-12-26). Counted afterwards, on opened data. Nothing is chosen here: the program, the learner, the rule for the
size of the parts (nine closed kinds set the cut below 39 closed ones, nineteen below 59, else twenty-nine), the 60 random orders and the five divisions of every growing record are those of plan R1
(plans/PLAN_R1.md, src/study/split_rival.py), which was fixed on 2026-12-24 for the seventeen systems seen before.
Facts of the first pages: first_new.npz. This file is not given out, because it holds facts of pages of AIOps 2026, a data set that names no licence, so this program stands here to be read. Before anything is written, our own list is made again from this
file on every first page of the three systems and has to equal the stored one.
Writes results/rows_split_last.csv, results/rows_split_growing_last.csv, results/split_last.json.     python3 -B src/study/split_last.py   (some minutes)"""
import csv, hashlib, json, os, sys, time
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "paper")
TOP = os.path.abspath(f"{H}/../..")
sys.path[:0] = [f"{TOP}/src/study"]
import split_rival as P                                                                       # noqa: E402   (sets one thread, brings the package and the report program)
import numpy as np                                                                           # noqa: E402
FACTS, LAST = "first_new.npz", ("net26", "rca100", "sock23")
t0, F, A, B, same = time.process_time(), np.load(FACTS, allow_pickle=False), [], [], {}
for k in LAST:
    s, d = P.System(F, k), P.R.load(f"{TOP}/results/systems", k)
    f = np.flatnonzero(d["first"])
    ours = {int(d["kind"][p]): (int(d["kind_lines"][p, d["at"][P.R.OWN], P.R.A]), bool(d["kind_caught"][p, d["at"][P.R.OWN], P.R.A])) for p in f}
    assert len(ours) == len(s.kinds) and F[f"{k}/kinds"].tolist() == d["kinds"].tolist() and all(len(s.fact[int(d["kind"][p])]) == d["lines"][p] for p in f), k
    again = {}
    for j in s.kinds.tolist():
        c = P.chances(s.units([q for q in s.kinds if q != j]), P.START, P.PULL, s.fact[j]) > P.ALPHA + P.TIE
        again[j] = (int(c.sum()), bool(c[s.cause[j]]))
    same[k] = [sum(again[j] == ours[j] for j in ours), len(ours)]
    print(k, "our list from this file equals the stored one on", same[k], round(time.process_time() - t0, 1), "s", flush=True)
    assert same[k][0] == same[k][1], k
    for name, g in P.part_a(s, P.ORDERS).items():
        A += [dict(key=k, group="last", form=name, for_the_cut=P.forms(len(s.kinds) - 1)[name], kind=str(d["kinds"][j]), lines=float(g[j, 0]), caught=float(g[j, 1]), ours=float(ours[j][0]), ours_caught=int(ours[j][1])) for j in s.kinds.tolist()]
    B += P.part_b(s, d)
    print(k, len(s.kinds), "kinds, processor seconds so far", round(time.process_time() - t0, 1), flush=True)
for name, rows in (("rows_split_last.csv", A), ("rows_split_growing_last.csv", B)):
    with open(f"{H}/{name}", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
json.dump(dict(plan="plans/PLAN_R1.md, applied afterwards to the last test", facts="facts of the first pages, not given out", facts_sha256=hashlib.sha256(open(FACTS, "rb").read()).hexdigest(), program_sha256=hashlib.sha256(open(P.__file__, "rb").read()).hexdigest(),
               orders=P.ORDERS, divisions=P.DIV, alpha=P.ALPHA, pull=P.PULL, same_as_stored=same, seconds=round(time.process_time() - t0, 1), ended=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(f"{H}/split_last.json", "w"), indent=1)

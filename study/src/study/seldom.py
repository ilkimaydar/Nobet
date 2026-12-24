"""One more count beside G1 (amendment G1, point 6): first pages of new kinds caught in the order of time, by the number of speaking incidents of their kind.  python3 seldom.py FOLDER[,FOLDER] SYSTEMS"""
import sys
import numpy as np
import report_final as R
tot = {}
for n in sys.argv[2].split(","):
    d = R.load(sys.argv[1], n)
    many, at = np.bincount(d["kind"])[d["kind"]], d["time_at"][:, 0]
    m = (d["time_more"][:, 2] == 0) & d["first"][at]
    hit, k = d["time_caught_A"][:, 0, R.A], many[at]
    for name, sel in (("one", k == 1), ("two", k == 2), ("three or four", (k > 2) & (k < 5)), ("five and more", k > 4), ("all", k > 0)):
        a, b = int(hit[m & sel].sum()), int((m & sel).sum())
        print(f"{n:14s} {name:14s} {a} of {b}")
        tot[name] = tuple(np.add(tot.get(name, (0, 0)), (a, b)).tolist())
print({k: f"{a} of {b} = {a / max(b, 1):.3f}" for k, (a, b) in tot.items()})

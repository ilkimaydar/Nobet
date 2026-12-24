"""Lists of the second program against the stored lists of the first one, page by page: every kind of incident once treated as new.
Usage: python3 -B compare_stored.py ["ops hs" ...]      default: Hotel Reservation (122 pages, some seconds); needs g++"""
import json
import os
import sys

import numpy as np

import fast_g                                                            # noqa: F401  (the C++ kernel takes the place of two functions)
import paths
import twin_g as g

STORED = os.path.join(paths.HERE, "..", "..", "results", "systems")
SAME = {"own points": "own points", "own points, 18 facts": "own points, 18 facts", "equal points": "equal points", "points from elsewhere": "points from elsewhere", "largest deviation first": "rule: largest deviation first",
        "asking source first": "rule: asking source first", **{f"{r}, {s} s, {h}": f"ranker: {r}, {s} s, {h}" for r in ("BARO", "N-Sigma", "CIE") for s in (60, 120) for h in ("value", "first K")}}


def main():
    systems, _ = g.load_systems(paths.A, paths.S)
    bad = 0
    for name in sys.argv[1:] or ["ops hs"]:
        d, z = systems[name], np.load(os.path.join(STORED, name.replace(" ", "_") + ".npz"), allow_pickle=False)
        fixed = g.fixed_values(d, np.array(json.load(open(paths.ELSEWHERE))[name]))
        rows = [g.every_kind_once_new(d, i, fixed) for i in range(d.n)]
        at, level = z["methods"].tolist(), z["alphas"].tolist().index(0.1)
        for mine, theirs in SAME.items():
            if mine in rows[0]:
                a = np.array([r[mine][:2] for r in rows]); m = at.index(theirs)
                same = (a[:, 0] == z["kind_lines"][:, m, level]) & (a[:, 1] == z["kind_caught"][:, m, level])
                bad += int((~same).sum())
                print(f"{name}: {mine:26s} {int(same.sum()):4d} of {len(same)} pages with the same number of lines and the same answer")
    print("PASS: every list equal" if not bad else f"FAIL: {bad} lists differ")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

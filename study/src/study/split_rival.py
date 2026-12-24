"""Plan R1: the plain way to use a short record. One part of the closed kinds teaches the weights, the other part sets the cut (split conformal prediction).
Same facts, same learner, same start and pull, same count of the support as in the article (package homelist3_pkg), first incident of every kind, miss rate 0.10. Only the seventeen opened systems.
Part A  every kind once new, all others closed. In one random order of the kinds, blocks of (cut + 1) kinds are formed, the last one filled up with the first kinds of the order; the weights come from the kinds outside
        of the block, and every kind of the block is once the new one, while the others of the block set the cut. So every new kind meets a random division of the other kinds.
Part B  growing records: the same records and the same new pages as the stored curves of run_final.py (seed [size, draw]); every record is divided DIV times at random.
python3 split_rival.py FACTS.npz STORED_FOLDERS OUT_FOLDER [--time]     --time: one order of one system, prints seconds only"""
from __future__ import annotations
import csv
import json
import os
import sys
import time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
L = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [L, os.path.join(L, "..")]
import report_final as R                                                                      # noqa: E402
from data import START                                                                        # noqa: E402
from homelist.facts import PULL                                                               # noqa: E402
from homelist.points import TIE, Units, learn, share                                          # noqa: E402
from homelist.reading import chances, chances_fixed                                           # noqa: E402

ALPHA, ORDERS, DIV, SIZES, NEW = 0.10, 60, 5, (9, 12, 14, 18, 20, 25, 30, 40, 50, 60, 80, 100), 40
FIVE = ("a25", "bank", "isp", "market1", "market2")
CHECK = ("re3_ob", "market1", "market2", "ops_hs", "ops_otel-demo")


def by_rule(n: int) -> int:
    """How many of n closed kinds set the cut: nine, nineteen or twenty-nine (the blind reader's rule)."""
    return 9 if n < 39 else 19 if n < 59 else 29


def forms(n: int) -> dict[str, int]:
    """Name of the form -> kinds for the cut, of n closed kinds"""
    out = {"two halves": n - n // 2, "size by rule": min(by_rule(n), n)}
    return out | {f"{c} for the cut": c for c in (9, 19, 29) if c <= n}


class System:
    def __init__(self, F, key: str) -> None:
        fact, page, cause, kind = F[f"{key}/fact"].astype(float), F[f"{key}/page"], F[f"{key}/cause"], F[f"{key}/kind"]
        rows = {int(kind[p]): np.flatnonzero(page == p) for p in np.unique(page)}
        self.key, self.kinds = key, np.array(sorted(rows))
        assert (self.kinds == np.arange(len(self.kinds))).all()
        self.fact, self.cause = [fact[rows[k]] for k in self.kinds], [int(np.flatnonzero(cause[rows[k]])[0]) for k in self.kinds]

    def units(self, ks) -> Units:
        size = [len(self.fact[k]) for k in ks]
        cause = np.zeros(sum(size), bool)
        cause[np.r_[0, np.cumsum(size)[:-1]].astype(int) + [self.cause[k] for k in ks]] = True
        return Units(np.concatenate([self.fact[k] for k in ks]), np.repeat(np.arange(len(ks)), size), cause)

    def shares(self, w, k) -> np.ndarray:
        x = self.fact[k] @ w
        return share(x, np.zeros(len(x), int), np.zeros(1, int))

    def judge(self, taught, cut, new) -> list[tuple[int, bool]]:
        """Weights from the kinds `taught`, cut from the kinds `cut`; for every new kind the lines read and whether the cause is among them. new may stand in cut: then the others of cut set it."""
        w = learn(self.units(taught), START, PULL) if len(taught) else START
        s = {int(k): self.shares(w, k) for k in {*map(int, cut), *map(int, new)}}
        out = []
        for k in new:
            c = chances_fixed(np.array([s[int(j)][self.cause[j]] for j in cut if j != k]), s[int(k)])
            on = c > ALPHA + TIE
            out.append((int(on.sum()), bool(on[self.cause[k]])))
        return out


def part_a(s: System, orders: int) -> dict[str, np.ndarray]:
    """form -> (kinds, 2): mean lines and share caught of every kind as the new one"""
    K, out = len(s.kinds), {}
    for f, cut in forms(K - 1).items():
        got, m = np.zeros((K, 2)), cut + 1
        for o in range(orders):
            order = np.random.default_rng([1, o]).permutation(K)
            for a in range(0, K, m):
                block = np.concatenate([order, order])[a:a + m]
                new = order[a:a + m]
                got[new] += s.judge(np.setdiff1d(order, block), block, new)
        out[f] = got / orders
    return out


def part_b(s: System, d: dict) -> list[dict]:
    rows, at = [], {tuple(x): i for i, x in enumerate(d["curve_at"].tolist())}
    for (size, draw), i in at.items():
        if size not in SIZES:
            continue
        order = np.random.default_rng([size, draw]).permutation(len(s.kinds))
        closed, new = order[:size], order[size:][:NEW]
        page = d["curve_page"][i]
        assert sorted(d["kind"][page[page >= 0]].tolist()) == sorted(new.tolist()), (s.key, size, draw)
        ours = d["curve_page_lines"][i][page >= 0][:, d["at"][R.OWN]].astype(float).mean()
        equal = d["curve_page_lines"][i][page >= 0][:, d["at"][R.EQUAL]].astype(float).mean()
        for f, cut in forms(size).items():
            if f not in ("two halves", "size by rule"):
                continue
            g = [s.judge(q[cut:], q[:cut], new) for q in (np.random.default_rng([2, size, draw, j]).permutation(closed) for j in range(DIV))]
            rows.append(dict(key=s.key, closed_kinds=size, record=draw, form=f, for_the_cut=cut, lines=float(np.mean([[a for a, _ in x] for x in g])), caught=float(np.mean([[b for _, b in x] for x in g])), ours=float(ours), nothing_learned=float(equal)))
    return rows


def main() -> None:
    facts, folders, out = sys.argv[1:4]
    F, t0 = np.load(facts, allow_pickle=False), time.process_time()
    keys = sorted({k.split("/")[0] for k in F.files})
    if "--time" in sys.argv:                                                                   # seconds only, no result is printed
        for k in ("a25", "ops_ts", "re2_ob"):
            s, t = System(F, k), time.process_time()
            part_a(s, 1)
            print(k, "one order:", round(time.process_time() - t, 2), "s")
        return
    stored = {k: R.load(folders, k) for k in keys}
    A, B, same = [], [], {}
    for k in keys:
        s, d = System(F, k), stored[k]
        f = np.flatnonzero(d["first"])
        assert d["kind"][f].tolist() == sorted(d["kind"][f].tolist()) or len(set(d["kind"][f].tolist())) == len(f)
        ours = dict(zip(d["kind"][f].tolist(), zip(d["kind_lines"][f, d["at"][R.OWN], R.A].tolist(), d["kind_caught"][f, d["at"][R.OWN], R.A].tolist())))
        assert len(ours) == len(s.kinds) and all(len(s.fact[int(d["kind"][p])]) == d["lines"][p] for p in f), k
        if k in CHECK:                                                                         # our list once more from the same facts: does the file of facts belong to the stored lists?
            again = []
            for j in s.kinds:
                c = chances(s.units([q for q in s.kinds if q != j]), START, PULL, s.fact[j]) > ALPHA + TIE
                again.append((int(c.sum()), bool(c[s.cause[j]])))
            same[k] = [sum(a[0] == ours[j][0] and a[1] == bool(ours[j][1]) for j, a in enumerate(again)), len(again)]
        for name, g in part_a(s, ORDERS).items():
            A += [dict(key=k, group="five" if k in FIVE else "dev", form=name, for_the_cut=forms(len(s.kinds) - 1)[name], kind=str(d["kinds"][j]), lines=float(g[j, 0]), caught=float(g[j, 1]), ours=float(ours[j][0]), ours_caught=int(ours[j][1])) for j in s.kinds]
        if "curve_at" in d:
            B += part_b(s, d)
        print(k, len(s.kinds), "kinds, processor seconds so far", round(time.process_time() - t0, 1), flush=True)
    os.makedirs(out, exist_ok=True)
    for name, rows in (("rows_all_closed.csv", A), ("rows_growing.csv", B)):
        with open(f"{out}/{name}", "w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    json.dump(dict(plan="PLAN_R1.md", orders=ORDERS, divisions=DIV, alpha=ALPHA, pull=PULL, same_as_stored=same, seconds=round(time.process_time() - t0, 1), ended=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(f"{out}/run.json", "w"), indent=1)
    print("equal to the stored lists (pages, of):", same, "| processor seconds", round(time.process_time() - t0, 1))


if __name__ == "__main__":
    main()

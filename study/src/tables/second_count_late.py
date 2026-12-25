"""Second count of the numbers that were added to the text on 2026-12-25 (keys last.full_*, last.rca, last.sock, last.wrong, curve.a25_learns_from, last.reader_incidents), by another way than the first:
the first page of a kind is found from the clock and not from the stored mark, ratios are taken from single rows, and the incidents that were opened before the last test are counted from the label lists.
Runs in the folder of the manuscript, where it writes results/second_count_late.txt, and, as src/tables/second_count_late.py, in the public archive, where it only prints. The label lists of the last test are not in the
archive, so that the last comparison is left out there.     python3 -B second_count_late.py   (3 s)"""
import collections, csv, glob, math, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
PUBLIC = os.path.isdir(f"{HERE}/../../results/systems")                                                     # the public archive has other folders than the manuscript
H = os.path.abspath(f"{HERE}/../../results/paper" if PUBLIC else f"{HERE}/../results")
LAST = os.path.abspath(f"{HERE}/../../results/systems" if PUBLIC else f"{H}/last")
J = os.path.abspath(f"{HERE}/../../..")                                                                     # in the folder of the manuscript: papers/DC
rows = lambda f: list(csv.DictReader(open(f, newline="", encoding="utf-8")))                              # noqa: E731
V = {r["key"]: (float(r["value"]), r["rounding"]) for r in rows(f"{H}/last_numbers.csv")}
import json                                                                                                # noqa: E402
if os.path.exists(f"{H}/printed_numbers.csv"):                                                              # the form of numbers.json in the public archive
    V |= {r["key"]: (float(r["printed"]), "int") for r in rows(f"{H}/printed_numbers.csv") if r["key"] in ("curve.a25_learns_from", "last.reader_incidents")}
for f in ("numbers.json", "results/numbers_not_printed.json"):
    if os.path.exists(f"{H}/../{f}"):
        d = json.load(open(f"{H}/../{f}"))
        d = d.get("numbers", d)
        V |= {k: (float(v["value"]), "int" if float(v["value"]) == int(v["value"]) else "pct0") for k, v in d.items() if k in ("curve.a25_learns_from", "last.reader_incidents")}
out, bad = [], 0


def say(key, v):
    global bad
    if key not in V:
        out.append(f"       {key}: no first count in this folder")
        return
    old, f = V[key]
    show = (lambda x: f"{100 * x:.0f}") if f == "pct0" else (lambda x: str(int(round(x))))
    ok = show(old) == show(v)
    bad += not ok
    out.append(f"{'equal ' if ok else 'DIFFER'} {key:24s} first {old:.4f}  second {v:.4f}  printed {show(old)} / {show(v)}")


# with all other kinds closed: which causes does the first list miss, and how many lines does it have? The first page of a kind is the earliest one by the clock
tot, per = collections.Counter(), {}
for k in ("net26", "rca100", "sock23"):
    z = np.load(f"{LAST}/{k}.npz", allow_pickle=True)
    m, a = [str(x) for x in z["methods"]], int(np.argmin(np.abs(z["alphas"] - 0.10)))
    o, r = m.index("own points"), m.index("rule: largest deviation first")
    early = {}
    for i, (kind, when) in enumerate(zip(z["kind"].tolist(), z["when"].tolist())):
        if kind not in early or when < early[kind][0]:
            early[kind] = (when, i)
    miss = {"ours": 0, "rule": 0}
    firsts = {i for _, i in early.values()}
    for i in range(len(z["kind"])):                                                                         # the later pages of the same kinds
        if i not in firsts:
            tot += collections.Counter(later=1, later_ours=int(not z["kind_caught"][i, o, a]), later_rule=int(not z["kind_caught"][i, r, a]))
    lines = {"ours": 0.0, "rule": 0.0}
    for _, i in early.values():
        for name, j in (("ours", o), ("rule", r)):
            miss[name] += 0 if z["kind_caught"][i, j, a] else 1
            lines[name] += float(z["kind_lines"][i, j, a])
    n = len(early)
    allowed = math.floor(0.10 * n + 1e-9)                                                                   # n examples, each once the new one: Theorem 1 without its last step
    out.append(f"       {k}: {n} kinds, allowed {allowed}, missed by ours {miss['ours']}, by the rule {miss['rule']}, lines {lines['ours'] / n:.2f} and {lines['rule'] / n:.2f}")
    bad += not miss["ours"] == miss["rule"] == allowed
    tot += collections.Counter(of=n, ours=miss["ours"], rule=miss["rule"])
    per[k] = lines["ours"] / lines["rule"]
say("last.full_missed", tot["ours"]), say("last.full_missed", tot["rule"]), say("last.full_of", tot["of"])
say("last.later_ours", tot["later_ours"]), say("last.later_rule", tot["later_rule"]), say("last.later_of", tot["later"])
say("last.main", per["net26"]), say("last.rca", per["rca100"]), say("last.sock", per["sock23"])
# the single draws with nine closed kinds on AIOps 2026, from the stored single pages of every draw
with np.load(f"{LAST}/net26.npz", allow_pickle=True) as z:
    m = [str(x) for x in z["methods"]]
    o, r, at = m.index("own points"), m.index("rule: largest deviation first"), np.flatnonzero(z["curve_at"][:, 0] == 9)
    P, Q = z["curve_page"], z["curve_page_lines"].astype(int)
    say("last.nine_draws", len(at)), say("last.nine_shorter", sum(int(Q[j][P[j] >= 0][:, o].sum() < Q[j][P[j] >= 0][:, r].sum()) for j in at))
# wrong entries: growth of the lists, geometric mean over the three systems
W = collections.defaultdict(list)
for r in rows(f"{H}/opened_wrong.csv"):
    if r["key"] in per:
        W[r["method"]].append(float(r["lines_wrong"]) / float(r["lines"]))
say("last.wrong", math.prod(W["ours"]) ** (1 / 3) - 1), say("last.wrong_rule", math.prod(W["rule"]) ** (1 / 3) - 1)
# AIOps 2025: the smallest number of closed kinds after which our lists are never again longer than those without learning
C = collections.defaultdict(dict)
for r in rows(f"{H}/rows_curve.csv"):
    if r["key"] == "a25":
        C[int(r["closed_kinds"])].setdefault(r["method"], []).append(float(r["lines"]))
mean = {K: {m: sum(v) / len(v) for m, v in q.items()} for K, q in C.items()}
longer = [K for K, q in mean.items() if q["own points"] >= q["equal points"]]
say("curve.a25_learns_from", min(K for K in mean if K > max(longer)))
# incidents of the last test that were opened before it: all labelled faults less those that the sealed extraction holds
if PUBLIC:
    out.append("       last.reader_incidents: not counted here, the label lists of the last test are not in the archive")
    print("\n".join(out), f"\n{sum(x[0] != ' ' for x in out)} comparisons, {bad} differ")
    raise SystemExit(bool(bad))
label = {"net26": len(rows(f"{J}/data/results/D09/aiops2026_labels.csv")), "rca100": len(rows(f"{J}/data/results/D09/rca100_labels.csv")), "sock23": sum(r["system"] == "sock23" for r in rows(f"{J}/data/results/D09/labels.csv"))}
used = {"net26": sum(len(rows(f)) for f in glob.glob(f"{J}/lead/study_final/sealed/*/out/incidents_net26p?_all.csv")), **{k: len(rows(f"{J}/lead/study_final/sealed/d/out/incidents_{k}_all.csv")) for k in ("rca100", "sock23")}}
out.append(f"       labelled {label}, extracted {used}")
say("last.reader_incidents", sum(label.values()) - sum(used.values()))
open(f"{H}/second_count_late.txt", "w").write("\n".join(out) + f"\n{sum(x[0] != ' ' for x in out)} comparisons, {bad} differ\n")
print("\n".join(out), f"\n{sum(x[0] != ' ' for x in out)} comparisons, {bad} differ")

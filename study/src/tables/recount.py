"""Counts the main numbers of our experiments again from the stored result files (results/systems/*.npz, one file per system), with code that shares nothing with the
programs that made them. One line per number: PASS if it equals the printed value to its last printed digit, otherwise FAIL.
Usage: python3 recount.py [--draws 2000]"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
DEV = ("re1_ob", "re1_ss", "re1_tt", "re2_ob", "re2_ss", "re2_tt", "re3_ob", "inesc_ob", "inesc_ss", "ops_hs", "ops_otel-demo", "ops_ts")
FIVE, LAST = ("a25", "bank", "isp", "market1", "market2"), ("net26", "rca100", "sock23")
OWN, OWN18, EQUAL, ELSE = "own points", "own points, 18 facts", "equal points", "points from elsewhere"
RULE, ASK = "rule: largest deviation first", "rule: asking source first"
RANKERS = {"BARO": "ranker: BARO, 300 s, value", "N-Sigma": "ranker: N-Sigma, 300 s, value", "CIE": "ranker: CIE, 300 s, value", "Fusion of the three": "ranker: fusion, 300 s, value"}
rows = []


def add(key, value, what, tol=0.0):
    rows.append((key, float(value), what, tol))


def load():
    D = {}
    for p in sorted(glob.glob(os.path.join(RES, "systems", "*.npz"))):
        z = np.load(p)
        D[os.path.basename(p)[:-4]] = {k: z[k] for k in z.files}
    return D


def first_lines(z, method):
    """lines read on the first page of every kind at miss rate 0.10, all other kinds closed"""
    j = z["methods"].tolist().index(method)
    a = int(np.argmin(np.abs(z["alphas"] - 0.10)))
    return z["kind_lines"][z["first"], j, a].astype(float)


def geometric(D, names, method, other):
    return float(np.exp(np.mean([np.log(first_lines(D[k], method).sum() / first_lines(D[k], other).sum()) for k in names])))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--draws", type=int, default=2000)
    a = a.parse_args()
    D, rng = load(), np.random.default_rng(11)                           # other draws than in the programs of our experiments
    five, dev, last = ([k for k in g if k in D] for g in (FIVE, DEV, LAST))
    opened = dev + five
    print(len(D), "systems:", ", ".join(D))
    # length: ratio of the lines of our list to those of the fixed rule
    ratio, high = {}, {}
    for k in opened:
        x, y = first_lines(D[k], OWN), first_lines(D[k], RULE)
        w = rng.integers(0, len(x), (a.draws, len(x)))
        ratio[k], high[k] = x.sum() / y.sum(), np.quantile(x[w].sum(1) / y[w].sum(1), 0.975)
    add("opened.systems", len(opened), "opened systems")
    add("opened.shorter", sum(v < 1 for v in ratio.values()), "opened systems on which our list is shorter than the fixed rule")
    add("opened.clearly", sum(v < 1 for v in high.values()), "of these with the whole 95 percent interval below one", 1)
    for g, names in (("five", five), ("dev", dev)):
        if names:
            add(f"opened.{g}_rule", 100 * geometric(D, names, OWN, RULE), f"our lines in percent of those of the fixed rule, {g}")
            if g == "five":                                              # in development only some recordings reach back far enough for a quiet phase
                forms = [m for m in D[names[0]]["methods"].tolist() if m.startswith("ranker")]
                r = [1 / geometric(D, names, OWN, m) for m in forms]
                add("opened.five_rankers_low", min(r), f"lines of the shortest of the {len(forms)} ranker forms divided by ours, five")
                add("opened.five_rankers_high", max(r), "the same, the longest, five")
            add(f"parts.start_{g}", 100 * (1 / geometric(D, names, OWN, EQUAL) - 1), f"percent more lines if nothing is learned, {g}")
            add(f"parts.rankers_{g}", 100 * (1 - geometric(D, names, OWN, OWN18)), f"percent of the lines that the scores of the rankers save, {g}")
    # the table of the lengths
    T = {r["method"]: r for r in csv.DictReader(open(os.path.join(RES, "paper", "opened_main.csv"), encoding="utf-8"))}
    show = {"Our list": OWN, "Without the scores of the rankers": OWN18, "Nothing learned": EQUAL, "Learned elsewhere": ELSE, "Largest deviation first": RULE, "Alerting service first": ASK, **RANKERS}
    col = dict(zip(LAST + FIVE, ("l1", "l2", "l3", "f1", "f2", "f3", "f4", "f5")))
    wrong = cells = 0
    for name, m in show.items():
        for k in [k for k in col if k in D]:
            if name in T and T[name][col[k]] not in ("open", ""):
                cells += 1
                far = abs(first_lines(D[k], m).mean() - float(T[name][col[k]])) > 6e-4
                wrong += far
                if far:
                    print("   differs:", name, k, first_lines(D[k], m).mean(), T[name][col[k]])
    print(f"{'PASS' if not wrong else 'FAIL':11s} table of the lines per page: {cells} cells, {wrong} differ")
    # miss rate in the order of time
    hit = {w: [0, 0] for w in ("new", "both", "first_all")}
    clocks = 0
    for k in opened:
        z = D[k]
        if "time_at" not in z:
            continue
        clocks += 1
        j, q = z["methods"].tolist().index(OWN), int(np.argmin(np.abs(z["alphas"] - 0.10)))
        new = z["first"][z["time_at"][:, 0]]                             # the first page of its kind by the clock
        for w, f, m in (("new", "A", new), ("both", "both", slice(None)), ("first_all", "A", slice(None))):
            c = z[f"time_caught_{f}"][m][:, j, q]
            hit[w][0] += int(c.sum())
            hit[w][1] += len(c)
    add("time.systems", clocks, "opened systems with a clock")
    add("time.new_of", hit["new"][1], "first incidents of a kind from the ninth closed kind on")
    add("time.new_exact", 100 * hit["new"][0] / hit["new"][1], "percent of them whose cause is on the first list")
    add("time.both_of", hit["both"][1], "all pages from the ninth closed kind on")
    add("time.both_exact", 100 * hit["both"][0] / hit["both"][1], "percent of them whose cause is on one of the two lists")
    add("time.first_all", 100 * hit["first_all"][0] / hit["first_all"][1], "percent of all pages caught by the first list alone")
    # the example of the text
    if "re1_tt" in D:
        add("main.re1tt_services", D["re1_tt"]["lines"][D["re1_tt"]["first"]].mean(), "services with alarms on a page, first recording of Train Ticket")
        add("main.re1tt_rule", first_lines(D["re1_tt"], RULE).mean(), "lines of the fixed rule there")
        add("main.re1tt_ours", first_lines(D["re1_tt"], OWN).mean(), "lines of our list there")
    # the last test, once it is open
    if len(last) == 3:
        x = np.zeros(a.draws)
        for k in last:
            u, v = first_lines(D[k], OWN), first_lines(D[k], RULE)
            w = rng.integers(0, len(u), (a.draws, len(u)))
            x += np.log(u[w].sum(1) / v[w].sum(1)) / 3
        add("last.rule", 100 * geometric(D, last, OWN, RULE), "last test, our lines in percent of those of the fixed rule")
        add("last.rule_low", 100 * np.exp(np.quantile(x, .025)), "lower end of the interval", 1)
        add("last.rule_high", 100 * np.exp(np.quantile(x, .975)), "upper end of the interval", 1)
        # the primary hypothesis: AIOps 2026, first page of every kind with all other kinds closed
        u, v = first_lines(D["net26"], OWN), first_lines(D["net26"], RULE)
        w = rng.integers(0, len(u), (a.draws, len(u)))
        q = u[w].sum(1) / v[w].sum(1)
        add("last.main", 100 * u.sum() / v.sum(), "AIOps 2026, our lines in percent of those of the fixed rule: the primary hypothesis")
        add("last.main_low", 100 * np.quantile(q, .025), "lower end of the interval", 1)
        add("last.main_high", 100 * np.quantile(q, .975), "upper end of the interval, below 100 is needed", 1)
        add("last.main_ours_lines", u.mean(), "lines of our list there")
        add("last.main_rule_lines", v.mean(), "lines of the fixed rule there")
        add("last.start", 100 * (1 / geometric(D, last, OWN, EQUAL) - 1), "percent more lines if nothing is learned, last test")
        add("last.scores", 100 * (1 - geometric(D, last, OWN, OWN18)), "percent of the lines that the scores of the rankers save, last test")
        r = [1 / geometric(D, last, OWN, m) for m in D["net26"]["methods"].tolist() if m.startswith("ranker")]
        add("last.rankers_low", min(r), f"lines of the shortest of the {len(r)} ranker forms divided by ours, last test")
        add("last.rankers_high", max(r), "the same, the longest")
        add("last.rca_ours_lines", first_lines(D["rca100"], OWN).mean(), "RCA100, lines of our list")
        add("last.rca_start_lines", first_lines(D["rca100"], EQUAL).mean(), "RCA100, lines if nothing is learned: fewer than ours")
        hit = {w: [0, 0] for w in ("A", "both")}
        for k in last:
            z = D[k]
            j, q = z["methods"].tolist().index(OWN), int(np.argmin(np.abs(z["alphas"] - 0.10)))
            for w, m in (("A", z["first"][z["time_at"][:, 0]]), ("both", slice(None))):
                c = z[f"time_caught_{w}"][m][:, j, q]
                hit[w][0] += int(c.sum())
                hit[w][1] += len(c)
        add("last.new_of", hit["A"][1], "last test: first incidents of a kind from the ninth closed kind on")
        add("last.new", 100 * hit["A"][0] / hit["A"][1], "percent of them whose cause is on the first list")
        add("last.both_of", hit["both"][1], "last test: all pages from the ninth closed kind on")
        add("last.both", 100 * hit["both"][0] / hit["both"][1], "percent of them whose cause is on one of the two lists")
        for k, name in (("net26", ""), ("rca100", "_rca100"), ("sock23", "_sock23")):
            add("last.short" + name, 100 * geometric(D, [k], OWN18, RULE), f"{k}: lines with the 18 facts of the alarms in percent of those of the fixed rule, history of 300 s")
        S = os.path.join(RES, "last_test", "history_1200_s")
        if os.path.isdir(S):
            H = {k: {x: z[x] for x in z.files} for k in last for z in [np.load(os.path.join(S, k + ".npz"))]}
            for k, name in (("net26", ""), ("rca100", "_rca100"), ("sock23", "_sock23")):
                add("last.long" + name, 100 * geometric(H, [k], OWN18, RULE), f"{k}: the same with a history of 1,200 s")
    P = {r["key"]: r for r in csv.DictReader(open(os.path.join(RES, "paper", "printed_numbers.csv"), encoding="utf-8"))}
    bad, left = int(wrong > 0), 0
    for key, v, what, tol in rows:
        if key not in P:
            left += 1
            print(f"{'not printed':11s} {key:26s} {v:10.3f}  {what}")
            continue
        p, digits = float(P[key]["printed"].replace(",", "")), int(P[key]["digits"])
        good = abs(v - p) <= 0.5000001 * 10 ** -digits + tol
        bad += not good
        print(f"{'PASS' if good else 'FAIL':11s} {key:26s} {v:10.3f}  printed {P[key]['printed']:>8s}  {what}")
    print(f"{len(rows) + 1 - bad - left} PASS, {bad} FAIL, {left} not printed in the paper")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

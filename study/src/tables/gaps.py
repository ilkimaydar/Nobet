"""Counts that a last review inside the project asked for (2026-12-26), all from stored results; no method runs again. Counted afterwards. This program stands here to be read: it opens the alarm file of AIOps 2026, a data set that names no licence, and imports two programs that only fill our text.
It wrote results/paper/table_gaps.csv (a service or a type of fault that is missing in the record, and wrong names, one row per system), results/paper/table_links.csv (kinds and pages whose fault lies on a
link between two services, incidents with several faults that were left out) and results/paper/gaps_numbers.csv."""
import contextlib, csv, io, math, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opened_run as O                                                                                                 # the design step's loader and the paths of the alarm files
with contextlib.redirect_stdout(io.StringIO()):
    import final_form as F
D, A, OWN, LDF, H = F.D, F.A, F.OWN, F.LDF, f"{F.H}/results"
rows = lambda f: list(csv.DictReader(open(f"{H}/{f}", newline="", encoding="utf-8")))                                  # noqa: E731
gm = lambda v: math.exp(sum(math.log(x) for x in v) / len(v))                                                          # noqa: E731
N = []
add = lambda key, v, rounding, unit, src: N.append((key, v, rounding, unit, f"results/{src}"))                         # noqa: E731

# ---------------------------------------------------------------- what is missing or wrong in the record: one row per system
T, W = [], {(r["key"], r["method"]): r for r in rows("opened_wrong.csv")}
for k in F.LAST + F.FIVE:
    d, j, r = D[k], D[k]["at"][OWN], D[k]["at"][LDF]
    row = dict(part="last" if k in F.LAST else "second", key=k, system=F.NAME[k], kinds=len(d["kinds"]))
    for w in ("service", "type"):
        for tag, name in ((w, ""), (f"{w} control", "_control")):
            m = d["left_at"][:, 1] == tag
            row |= {f"{w}_lines{name}": round(float(d["left_lines"][m, j, A].astype(float).mean()), 4) if m.any() else "", f"{w}_caught{name}": round(100 * float(d["left_caught"][m, j, A].mean()), 4) if m.any() else ""}
    i = d["noise_at"][:, 0]
    row |= dict(wrong_ours=round(float(d["noise_lines"][:, j, A].astype(float).mean()), 4), right_ours=round(float(d["kind_lines"][i, j, A].astype(float).mean()), 4),
                wrong_rule=round(float(d["noise_lines"][:, r, A].astype(float).mean()), 4), right_rule=round(float(d["kind_lines"][i, r, A].astype(float).mean()), 4),
                wrong_caught=round(100 * float(d["noise_caught"][:, j, A].mean()), 4), right_caught=round(100 * float(d["kind_caught"][i, j, A].mean()), 4))
    T.append(row)
F.write("table_gaps.csv", T)
for tag, part in (("last.wrong_share", "last"), ("wrong.share", "second")):                                            # our lines as a part of the rule's when one name in ten is wrong
    add(tag, gm([t["wrong_ours"] / t["wrong_rule"] for t in T if t["part"] == part]), "pct0", "fraction", "table_gaps.csv")

# ---------------------------------------------------------------- faults on a link, and incidents with several faults
L = {}
for group, (files, raw) in O.SETS.items():
    for f in files:                                                                                                    # left out only because more than one fault counts
        c = O.D.Alarms.load(f, O.sha(f)).cases
        if "n_required" in c:
            one, now = O.D.key_of(c.assign(n_required=1)), O.D.key_of(c)
            for k in one[(one != "") & (now == "")]:
                L.setdefault(k.replace(" ", "_"), dict(left_out=0))["left_out"] += 1
    for key, s in O.D.load({f: O.sha(f) for f in files}, raw).items():
        k = key.replace(" ", "_")
        two = np.array(["|" in x.rsplit("|", 1)[0] for x in s.kinds])
        ends = np.bincount(s.page[s.at_fault], minlength=s.n)                                                          # lines at fault on each page
        L[k] = dict(left_out=L.get(k, {}).get("left_out", 0), system=F.NAME[k], kinds=len(s.kinds), link_kinds=int(two.sum()), pages=s.n, link_pages=int(two[s.kind].sum()), both_ends=int((ends > 1).sum()))
F.write("table_links.csv", [dict(system=L[k]["system"], key=k, **{c: L[k][c] for c in ("kinds", "link_kinds", "pages", "link_pages", "both_ends", "left_out")}) for k in F.NAME if k in L and "kinds" in L[k]])
gone = {k: v["left_out"] for k, v in L.items() if v["left_out"]}
print("left out for several faults:", gone, "| systems that are not used:", [k for k in gone if "kinds" not in L[k]])
add("data.several", sum(gone.values()), "int", "incidents", "table_links.csv")
for key, k, c in (("net26_links", "net26", "link_kinds"), ("a25_links", "a25", "link_kinds"), ("telecom_links", "isp", "link_kinds"), ("hotel_several", "ops_hs", "left_out"), ("ticket_several", "ops_ts", "left_out")):
    add(f"data.{key}", L[k][c], "int", "kinds" if c == "link_kinds" else "incidents", "table_links.csv")

# ---------------------------------------------------------------- in the order of time: the price of the shorter list, silent causes for the rule, too, and how long nine kinds take
Q = {r["key"]: r for r in rows("read_in_time.csv")}
for key, k in (("read.with_silent_rule", "last"), ("read.rca_with_silent_rule", "rca100"), ("read.main_with_silent_rule", "net26")):
    late = int(Q[k]["silent_later"])
    add(key, (int(Q[k]["missed_rule"]) + late) / (int(Q[k]["pages"]) + late), "pct0", "fraction", "read_in_time.csv")
R = [r for r in rows("rows_read.csv") if r["key"] in F.LAST]
add("read.spared", int(sum(float(r["rule_both"]) - float(r["ours_both"]) for r in R)), ",d", "lines", "rows_read.csv")
add("read.spared_main", int(sum(float(r["rule_both"]) - float(r["ours_both"]) for r in R if r["key"] == "net26")), ",d", "lines", "rows_read.csv")
add("read.more_missed", sum(int(r["rule_caught"]) - int(r["ours_caught"]) for r in R), "word", "causes", "rows_read.csv")
add("read.more_missed_seen", int(Q["opened"]["missed"]) - int(Q["opened"]["missed_rule"]), "word", "causes", "read_in_time.csv")
for k in F.LAST:                                                                                                       # pages with a cause that has raised an alarm, before the record held nine kinds
    add(f"last.pages_to_nine_{k}", len(D[k]["kind"]) - len(D[k]["time_at"]), "int", "pages", "rows_read.csv")
NINE = [v for k, v, *_ in N if k.startswith("last.pages_to_nine_")]
add("last.pages_to_nine_low", min(NINE), "int", "pages", "rows_read.csv"), add("last.pages_to_nine_high", max(NINE), "int", "pages", "rows_read.csv")

# ---------------------------------------------------------------- nine closed kinds: the single draws on every system of the last test
C = {}
for r in rows("rows_curve.csv"):
    if r["key"] in F.LAST and r["closed_kinds"] == "9" and r["method"] in (OWN, LDF):
        C.setdefault(r["key"], {}).setdefault(int(r["record"]), {})[r["method"]] = float(r["lines"])
for k in F.LAST:
    v = np.array([(C[k][j][OWN], C[k][j][LDF]) for j in sorted(C[k])])
    b = v[np.random.default_rng(0).integers(0, len(v), (20000, len(v)))].sum(1)                                        # as last.nine_rec_low in scripts/last_numbers.py
    b = b[:, 0] / b[:, 1]
    if k != "net26":
        add(f"last.nine_shorter_{k}", int((v[:, 0] < v[:, 1]).sum()), "word", "draws", "rows_curve.csv")
        add(f"last.nine_rec_low_{k}", float(np.quantile(b, 0.025)), "pct0", "fraction", "rows_curve.csv"), add(f"last.nine_rec_high_{k}", float(np.quantile(b, 0.975)), "pct0", "fraction", "rows_curve.csv")
    if k == "rca100":
        add("last.nine_lines_rca100", float(v[:, 0].mean()), ".1f", "lines", "rows_curve.csv")
q = next(r for r in rows("last_rates.csv") if r["key"] == "net26" and abs(float(r["rate"]) - 0.05) < 1e-9)
add("last.rate_05_main", float(q["ours"]) / float(q["rule"]), "pct0", "fraction", "last_rates.csv")
with open(f"{H}/gaps_numbers.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(("key", "value", "rounding", "unit", "source"))
    w.writerows(N)
print(*[(k, round(v, 4) if isinstance(v, float) else v) for k, v, *_ in N], sep="\n")

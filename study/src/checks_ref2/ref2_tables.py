"""Tables and numbers of the checks of plans/PLAN_REF2.md, from the per-page files of runs A to D and stored results. No method runs here.
python3 -B ref2_tables.py [FOLDER]     FOLDER (default results/checks_ref2, the stored files) holds the per-page files of all three systems of the last test.
Writes ref2_*.csv to out/checks_ref2/tables, to be set against results/paper (src/tables/compare_checks.py)."""
import csv, math, os, sys
from collections import defaultdict
import numpy as np

STUDY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(STUDY, "results", "checks_ref2"))
TABLES = os.path.join(os.path.abspath(os.environ.get("NOBET_OUT", os.path.join(STUDY, "out", "checks_ref2"))), "tables")
os.makedirs(TABLES, exist_ok=True)
LAST, FIVE = ("net26", "rca100", "sock23"), ("a25", "bank", "isp", "market1", "market2")
NAME = {"net26": "AIOps 2026", "rca100": "RCA100", "sock23": "Sock Shop"}
def rd(f):
    """"results/..." is a stored table of the study (results/paper); a full path is a per-page file"""
    p = os.path.join(STUDY, "results", "paper", f[len("results/"):]) if f.startswith("results/") else f
    return list(csv.DictReader(open(p, newline="", encoding="utf-8")))


N = []


def add(key, value, rounding, unit, source):
    N.append((f"ref2.{key}", value, rounding, unit, source))


def write(name, rows):
    with open(f"{TABLES}/{name}.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def geo(pairs, draws=10_000):
    """geometric mean over systems of sum(x) / sum(y), one entry of x and y per kind; 95 percent interval over kinds drawn within every system"""
    rng = np.random.default_rng(0)
    v, d = 0.0, np.zeros(draws)
    for x, y in pairs:
        x, y = np.asarray(x, float), np.asarray(y, float)
        q = rng.integers(0, len(x), (draws, len(x)))
        v += np.log(x.sum() / y.sum()) / len(pairs)
        d += np.log(x[q].sum(1) / y[q].sum(1)) / len(pairs)
    return float(np.exp(v)), float(np.exp(np.quantile(d, 0.025))), float(np.exp(np.quantile(d, 0.975)))


def by(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def stored():
    """numbers that only read stored result files (no new run)"""
    cur = {(int(r["closed_kinds"]), r["method"]): float(r["lines"]) for r in rd("results/opened_curve.csv") if r["key"] == "net26"}
    share = {K: cur[K, "own points"] / cur[K, "rule: largest deviation first"] for K, m in cur if m == "own points"}
    early, late = [v for K, v in share.items() if 9 <= K <= 30], [v for K, v in share.items() if K >= 40]
    for key, v in (("net_early_low", min(early)), ("net_early_high", max(early)), ("net_late_low", min(late)), ("net_late_high", max(late))):
        add(key, v, "pct0", "fraction", "results/opened_curve.csv")
    add("net_early_floor", math.floor(100 * min(early)) / 100, "pct0", "fraction", "results/opened_curve.csv")      # printed as a lower bound: rounded down
    main = {r["method"]: r for r in rd("results/opened_main.csv")}
    add("split_five", float(main["A divided record"]["five"]) - 1, "pct0", "fraction", "results/opened_main.csv")
    add("split_dev", float(main["A divided record"]["dev"]) - 1, "pct0", "fraction", "results/opened_main.csv")
    add("hindsight", float(main["Best rule in hindsight"]["o_last"]), "pct0", "fraction", "results/opened_main.csv")
    plug = next(r for r in rd("results/upg_time_misses.csv") if r["variant"] == "Fixed weights (plug-in)")
    add("plugin_time", float(plug["last_lines"]), ".2f", "ratio", "results/upg_time_misses.csv")
    last = next(r for r in rd("results/last_numbers.csv") if r["key"] == "last.short"), next(r for r in rd("results/last_numbers.csv") if r["key"] == "last.long")
    add("gain_short", 1 - float(last[0]["value"]), "pct0", "fraction", "results/last_numbers.csv")
    add("gain_long", 1 - float(last[1]["value"]), "pct0", "fraction", "results/last_numbers.csv")


def nostart():
    """run A: the page without the beginning of the fault"""
    full, times = by(rd(f"{RUN}/r1_full.csv"), "rule", "system"), by(rd(f"{RUN}/r1_time.csv"), "rule", "system")
    false, counts = by(rd(f"{RUN}/r1_false.csv"), "rule", "system"), {(r["rule"], r["system"]): r for r in rd(f"{RUN}/r1_counts.csv")}
    label = {"article": "Known beginning", "quiet 300 s": "5 quiet minutes", "quiet 60 s": "1 quiet minute"}
    tag = {"article": "start", "quiet 300 s": "q300", "quiet 60 s": "q60"}
    rows, systems = [], []
    for rule in ("article", "quiet 300 s", "quiet 60 s"):
        t = tag[rule]
        inc, paged = sum(int(counts[rule, k]["incidents"]) for k in LAST), sum(int(counts[rule, k]["paged"]) for k in LAST)
        heard = sum(int(counts[rule, k]["pages"]) for k in LAST)
        ratio = geo([([int(r["ours"]) for r in full[rule, k]], [int(r["loudest"]) for r in full[rule, k]]) for k in LAST])
        caught = [sum(int(r[c]) for k in LAST for r in full[rule, k]) for c in ("ours_caught", "loudest_caught")]
        kinds = sum(len(full[rule, k]) for k in LAST)
        tr = float(np.exp(np.mean([np.log(np.mean([int(r["ours"]) for r in times[rule, k]]) / np.mean([int(r["loudest"]) for r in times[rule, k]])) for k in LAST])))
        tp = sum(len(times[rule, k]) for k in LAST)
        miss = sum(1 - int(r["ours_caught"]) for k in LAST for r in times[rule, k])
        miss_rule = sum(1 - int(r["loudest_caught"]) for k in LAST for r in times[rule, k])
        new = sum(int(r["new"]) for k in LAST for r in times[rule, k])
        miss_new = sum(1 - int(r["ours_A_caught"]) for k in LAST for r in times[rule, k] if r["new"] == "1")
        miss_new_rule = sum(1 - int(r["loudest_A_caught"]) for k in LAST for r in times[rule, k] if r["new"] == "1")
        fp = None if rule == "article" else sum(int(counts[rule, k]["false_pages"]) for k in LAST)
        hours = sum(float(counts[rule, k]["watched_quiet_s"]) for k in LAST) / 3600
        rate = {k: int(counts[rule, k]["false_pages"]) / (float(counts[rule, k]["watched_quiet_s"]) / 3600) for k in LAST}
        lines_f = {k: (float(np.mean([int(r["ours"]) for r in false[rule, k]])), float(np.mean([int(r["loudest"]) for r in false[rule, k]])),
                       float(np.mean([int(r["offered"]) for r in false[rule, k]]))) for k in LAST if false[rule, k]}
        rows.append(dict(rule=label[rule], incidents=inc, paged=paged, paged_pct=round(100 * paged / inc), pages=heard, ratio=round(ratio[0], 4), low=round(ratio[1], 4), high=round(ratio[2], 4),
                         caught=f"{caught[0]} of {kinds}", caught_rule=f"{caught[1]} of {kinds}", time_pages=tp, time_ratio=round(tr, 4), time_missed=miss, time_missed_rule=miss_rule,
                         new=new, new_missed=miss_new, new_missed_rule=miss_new_rule, false_pages="" if fp is None else fp,
                         false_an_hour="" if fp is None else round(fp / hours, 2), lines_ours_false="" if fp is None else round(float(np.mean([lines_f[k][0] for k in lines_f])), 2),
                         lines_rule_false="" if fp is None else round(float(np.mean([lines_f[k][1] for k in lines_f])), 2)))
        for k in LAST:
            c = counts[rule, k]
            f = full[rule, k]
            systems.append(dict(rule=label[rule], system=NAME[k], incidents=int(c["incidents"]), paged=int(c["paged"]), pages=int(c["pages"]), kinds=len(f), same_page=int(c["same_page_as_article"]),
                                ours=round(float(np.mean([int(r["ours"]) for r in f])), 2), loudest=round(float(np.mean([int(r["loudest"]) for r in f])), 2),
                                ratio=round(sum(int(r["ours"]) for r in f) / sum(int(r["loudest"]) for r in f), 4), caught=sum(int(r["ours_caught"]) for r in f),
                                caught_rule=sum(int(r["loudest_caught"]) for r in f), false_pages="" if rule == "article" else int(c["false_pages"]),
                                false_an_hour="" if rule == "article" else round(rate[k], 2), recordings_with_false=("" if rule == "article" else int(c["recordings_with_false_page"])),
                                lines_false="" if k not in lines_f else round(lines_f[k][0], 2), lines_rule_false="" if k not in lines_f else round(lines_f[k][1], 2),
                                offered_false="" if k not in lines_f else round(lines_f[k][2], 2)))
        if rule == "article":
            add("incidents", inc, ",d", "incidents", "results/ref2_pages.csv")
        for key, v, rounding, unit in (("paged", paged / inc, "pct0", "fraction"), ("ratio", ratio[0], "pct0", "fraction"), ("ratio_low", ratio[1], "pct0", "fraction"), ("ratio_high", ratio[2], "pct0", "fraction"),
                                       ("time_ratio", tr, "pct0", "fraction"), ("time_missed", miss, "int", "causes"), ("time_missed_rule", miss_rule, "int", "causes"), ("time_pages", tp, "int", "pages"),
                                       ("new_missed", miss_new, "int", "causes"), ("new", new, "int", "pages"), ("caught", caught[0], "int", "causes"), ("caught_rule", caught[1], "int", "causes"), ("kinds", kinds, "int", "kinds")):
            add(f"{t}_{key}", v, rounding, unit, "results/ref2_pages.csv")
        add(f"{t}_caught_pct", caught[0] / kinds, "pct0", "fraction", "results/ref2_pages.csv")
        add(f"{t}_caught_rule_pct", caught[1] / kinds, "pct0", "fraction", "results/ref2_pages.csv")
        if fp is not None:
            per = [v for v in rate.values()]
            for key, v, rounding, unit in (("false", fp, "int", "pages"), ("false_hour", fp / hours, ".1f", "pages an hour"), ("false_day", 24 * fp / hours, ".0f", "pages a day"),
                                           ("false_hour_low", min(per), ".1f", "pages an hour"), ("false_hour_high", max(per), ".1f", "pages an hour"),
                                           ("false_lines_low", min(v[0] for v in lines_f.values()), ".0f", "lines"), ("false_lines_high", max(v[0] for v in lines_f.values()), ".0f", "lines"),
                                           ("false_rule_low", min(v[1] for v in lines_f.values()), ".0f", "lines"), ("false_rule_high", max(v[1] for v in lines_f.values()), ".0f", "lines")):
                add(f"{t}_{key}", v, rounding, unit, "results/ref2_systems.csv")
    raw = [int(counts["article", k]["entry_alarms_quiet"]) / (float(counts["article", k]["quiet_s"]) / 3600) for k in LAST]     # every alarm of this size before a fault, no quiet stretch asked
    for key, v in (("raw_low", min(raw)), ("raw_high", max(raw))):
        add(key, v, ".1f" if v < 1 else ".0f", "pages an hour", "results/ref2_systems.csv")
    write("ref2_pages", rows)
    write("ref2_systems", systems)


def delays():
    """run B: later closing, 27 facts"""
    d = by(rd(f"{RUN}/r7_time.csv"), "delay_s", "system")
    keys = {k for _, k in d}
    seen = sorted(k for k in keys if k not in LAST)
    rows = []
    for delay, word in (("1200", "20 minutes"), ("14400", "4 hours"), ("86400", "1 day")):
        row = dict(closed=word)
        for group, ks in (("last", LAST), ("seen", seen)):
            ks = [k for k in ks if d.get((delay, k))]
            g = [r for k in ks for r in d[delay, k]]
            ratio = float(np.exp(np.mean([np.log(np.mean([int(r["ours"]) for r in d[delay, k]]) / np.mean([int(r["loudest"]) for r in d[delay, k]])) for k in ks])))
            new = [r for r in g if r["new"] == "1"]
            per_kind = []
            for k in ks:
                kinds = by(d[delay, k], "kind")
                per_kind.append(([sum(int(r["ours"]) for r in v) for v in kinds.values()], [sum(int(r["loudest"]) for r in v) for v in kinds.values()]))
            span = geo(per_kind)                                                                  # ratio of the sums of lines per system, 95 percent interval over kinds
            row |= {f"{group}_low": round(span[1], 4), f"{group}_high": round(span[2], 4)}
            row |= {f"{group}_systems": len(ks), f"{group}_pages": len(g), f"{group}_ratio": round(ratio, 4), f"{group}_missed": sum(1 - int(r["ours_caught"]) for r in g),
                    f"{group}_missed_rule": sum(1 - int(r["loudest_caught"]) for r in g), f"{group}_new": len(new), f"{group}_new_missed": sum(1 - int(r["ours_A_caught"]) for r in new),
                    f"{group}_lines": round(float(np.mean([int(r["ours"]) for r in g])), 2), f"{group}_closed_kinds": round(float(np.median([int(r["closed_kinds"]) for r in g])), 1)}
        t = {"1200": "d20m", "14400": "d4h", "86400": "d1d"}[delay]
        for group in ("last", "seen"):
            for key, rounding, unit in (("systems", "word", "systems"), ("pages", ",d", "pages"), ("ratio", "pct0", "fraction"), ("low", "pct0", "fraction"), ("high", "pct0", "fraction"), ("missed", "int", "causes"), ("missed_rule", "int", "causes"), ("new", "int", "pages"), ("new_missed", "int", "causes")):
                add(f"{t}_{group}_{key}", row[f"{group}_{key}"], rounding, unit, "results/ref2_delays.csv")
            add(f"{t}_{group}_missed_pct", row[f"{group}_missed"] / max(row[f"{group}_pages"], 1), "pct0", "fraction", "results/ref2_delays.csv")
        rows.append(row)
    write("ref2_delays", rows)


def union():
    """run C: both lists with the full record"""
    d = by(rd(f"{RUN}/r8_union.csv"), "system")
    rows = []
    shown = dict(net26=("last test", "AIOps 2026"), rca100=("last test", "RCA100"), sock23=("last test", "Sock Shop, 2023"), a25=("second test", "AIOps 2025"), bank=("second test", "Bank"), isp=("second test", "Telecom"),
                 market1=("second test", "Market 1"), market2=("second test", "Market 2"), re1_ob=("development", "Online Boutique, RE1"), re1_ss=("development", "Sock Shop, RE1"), re1_tt=("development", "Train Ticket, RE1"),
                 re2_ob=("development", "Online Boutique, RE2"), re2_ss=("development", "Sock Shop, RE2"), re2_tt=("development", "Train Ticket, RE2"), re3_ob=("development", "Online Boutique, RE3"),
                 inesc_ob=("development", "Online Boutique, INESC"), inesc_ss=("development", "Sock Shop, INESC"), ops_hs=("development", "Hotel Reservation"))
    shown |= {"ops_otel-demo": ("development", "OpenTelemetry shop"), "ops_ts": ("development", "Train Ticket, OpenRCA 2.0")}
    assert set(shown) == {k for (k,) in d}, "systems differ"
    for k, (part, label_) in shown.items():
        r = d[(k,)]
        rows.append(dict(part=part, system=label_, kinds=len(r), **{c: round(float(np.mean([int(x[c]) for x in r])), 4) for c in ("ours_first", "ours_both", "loudest_first", "loudest_both")},
                         **{c: sum(int(x[c]) for x in r) for c in ("ours_first_caught", "ours_both_caught", "loudest_first_caught", "loudest_both_caught")}))
    write("ref2_union", rows)
    last = {k: d[(k,)] for k in LAST}
    for key, a, b in (("union", "ours_both", "loudest_both"), ("union_first", "ours_first", "loudest_first"), ("union_rule_first", "ours_both", "loudest_first")):
        v = geo([([int(x[a]) for x in last[k]], [int(x[b]) for x in last[k]]) for k in LAST])
        add(key, v[0], "pct0", "fraction", "results/ref2_union.csv")
        add(f"{key}_low", v[1], "pct0", "fraction", "results/ref2_union.csv")
        add(f"{key}_high", v[2], "pct0", "fraction", "results/ref2_union.csv")
    net = next(r for r in rows if r["system"] == "AIOps 2026")
    add("union_net", net["ours_both"], ".1f", "lines", "results/ref2_union.csv")
    add("union_net_rule", net["loudest_both"], ".1f", "lines", "results/ref2_union.csv")


def two():
    """run D: a second fault laid over the page"""
    d = by(rd(f"{RUN}/r10_two.csv"), "system")
    rows = []
    for k in LAST:
        r = d[(k,)]
        n = len(r)
        rows.append(dict(system=NAME[k], pages=n, **{c: round(100 * sum(int(x[c]) for x in r) / n, 2) for c in ("ours_one_caught", "ours_two_caught", "loudest_one_caught", "loudest_two_caught")},
                         **{c: round(float(np.mean([int(x[c]) for x in r])), 2) for c in ("ours_one", "ours_two", "loudest_one", "loudest_two")}))
    write("ref2_two", rows)
    for key, col in (("two_ours", "ours_two_caught"), ("one_ours", "ours_one_caught"), ("two_rule", "loudest_two_caught"), ("one_rule", "loudest_one_caught")):
        add(key, float(np.mean([r[col] for r in rows])) / 100, "pct0", "fraction", "results/ref2_two.csv")
    add("two_low", min(r["ours_two_caught"] for r in rows) / 100, "pct0", "fraction", "results/ref2_two.csv")
    add("two_high", max(r["ours_two_caught"] for r in rows) / 100, "pct0", "fraction", "results/ref2_two.csv")


stored()
# counts printed as shares or differences
h = next(r for r in rd("results/last_history.csv") if r["key"] == "net26" and r["history"] == "1200")
s = next(r for r in rd("results/last_history.csv") if r["key"] == "net26" and r["history"] == "300")
add("long_silent_pct", int(h["silent"]) / int(h["pages"]), "pct0", "fraction", "results/last_history.csv")
add("short_silent_pct", int(s["silent"]) / int(s["pages"]), "pct0", "fraction", "results/last_history.csv")
last = {r["key"]: r["value"] for r in rd("results/last_numbers.csv")}
add("shops_fewer", round(float(last["last.shops_control"])) - int(last["last.shops_caught"]), "word", "causes", "results/last_numbers.csv")
for part, f in ((nostart, "r1_counts"), (delays, "r7_time"), (union, "r8_union"), (two, "r10_two")):
    if os.path.exists(f"{RUN}/{f}.csv"):
        part()
    else:
        print("not yet:", f)
with open(f"{TABLES}/ref2_numbers.csv", "w", newline="", encoding="utf-8") as h:
    w = csv.writer(h, lineterminator="\n")
    w.writerow(("key", "value", "rounding", "unit", "source"))
    w.writerows(N)
print(len(N), "numbers written")

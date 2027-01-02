"""Tables and numbers of the checks of plans/PLAN_UPG.md, from the per-page files that upg.py writes. No method runs here.
python3 -B upg_tables.py [FOLDER]     FOLDER (default out/checks_upg) holds main, ablate, sens, time and wait from upg.py; miss rates and times are read from there too if
stored.py and timing.py have written them, otherwise from results/checks_upg. Writes upg_*.csv to FOLDER/tables, to be set against results/paper (src/tables/compare_checks.py).
Without the files of AIOps 2026 (net26), the last test is left out of the tables made from those per-page files, and so is the table by type of fault;
miss rates and processor times of the last test still come from the stored files."""
import csv, os, sys
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest

STUDY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(STUDY, "out", "checks_upg"))
TABLES = os.path.join(RUN, "tables")
os.makedirs(TABLES, exist_ok=True)
LAST, FIVE = ("net26", "rca100", "sock23"), ("a25", "bank", "isp", "market1", "market2")
DRAWS = 10_000
def rd(f):
    """a file of the run folder; if it is not there, the stored copy (only files without names are stored)"""
    p = f"{RUN}/{f}"
    if not os.path.isfile(p):
        p = os.path.join(STUDY, "results", "checks_upg", f)
    return list(csv.DictReader(open(p, newline="", encoding="utf-8")))


N = []


def add(key, value, rounding, unit, source):
    N.append((f"upg.{key}", value, rounding, unit, source))


def write(name, rows):
    with open(f"{TABLES}/{name}.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def groups(systems):
    g = {"last": [k for k in LAST if k in systems], "five": [k for k in FIVE if k in systems], "dev": [k for k in systems if k not in LAST + FIVE]}
    if len(g["last"]) < 3:
        del g["last"]
    return g


def ratio(var, ref, col, systems, seed=0):
    """var, ref: {system: {kind: [lines...]}}; geometric mean over systems of sum(var)/sum(ref), interval over draws of whole kinds within every system (same draws for both)"""
    rng = np.random.default_rng(seed)
    point, boot = [], []
    for k in systems:
        kinds = sorted(ref[k])
        x = np.array([sum(var[k][c]) for c in kinds], float)
        y = np.array([sum(ref[k][c]) for c in kinds], float)
        q = rng.integers(0, len(kinds), (DRAWS, len(kinds)))
        point.append(np.log(x.sum() / y.sum()))
        boot.append(np.log(x[q].sum(1) / y[q].sum(1)))
    b = np.exp(np.mean(boot, 0))
    return float(np.exp(np.mean(point))), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def nest(rows, variant, field, keep=lambda r: True):
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["variant"] == variant and keep(r):
            out[r["system"]][r["kind"]].append(float(r[field]))
    return out


def lengths(rows, variants, ref_rows, ref_name, tag, src):
    """one table: lines of each variant divided by those of the reference, first page of every kind, all other kinds closed"""
    ref = nest(ref_rows, ref_name, "lines")
    g = groups(list(ref))
    assert len(g["five"]) == 5 and len(g["dev"]) == 12, g
    table = []
    for label, v in variants:
        var = nest(rows, v, "lines")
        t = dict(variant=label)
        for name, ks in g.items():
            r, lo, hi = ratio(var, ref, "lines", ks)
            shorter = sum(sum(map(sum, var[k].values())) < sum(map(sum, ref[k].values())) for k in ks)
            t |= {name: f"{r:.2f}", f"{name}_low": f"{lo:.2f}", f"{name}_high": f"{hi:.2f}", f"{name}_shorter": f"{shorter} of {len(ks)}"}
        table.append(t)
    return table


def missed(rows, variant, ks, field="caught"):
    r = [x for x in rows if x["variant"] == variant and x["system"] in ks]
    return sum(1 - int(x[field]) for x in r), len(r)


main, abl, sens, tim, wait = (rd(f"{f}.csv") for f in ("main", "ablate", "sens", "time", "wait"))
seen = tuple(sorted({r["system"] for r in main} - set(LAST)))
FULL = set(LAST) <= {r["system"] for r in main}
GRPS = ("last", "five", "dev") if FULL else ("five", "dev")
PAIRS = (("last", LAST), ("seen", seen)) if FULL else (("seen", seen),)

# A: other constructions
cons = [("In-sample ranks", "in-sample"), ("Fixed weights (plug-in)", "plug-in"), ("Leave-one-out cross-conformal", "cross-conformal")]
A = lengths(main, cons, main, "score share", "A", f"{RUN}/main.csv")
time_systems = sorted({r["system"] for r in tim})
calib = [("Every kind once new, as the article", "score share"), *cons]
T = []
for label, v in calib:
    row = dict(variant=label if v != "score share" else "The article's list")
    for grp, ks in PAIRS:
        r = [x for x in tim if x["variant"] == v and x["system"] in ks]
        new = [x for x in r if x["new"] == "1"]
        mn, mb = sum(1 - int(x["caught_A"]) for x in new), sum(1 - int(x["caught_both"]) for x in r)
        row |= {f"{grp}_new": f"{mn} of {len(new)}", f"{grp}_new_rate": f"{100 * mn / len(new):.0f}", f"{grp}_both": f"{mb} of {len(r)}", f"{grp}_both_rate": f"{100 * mb / len(r):.0f}"}
        p = binomtest(mn, len(new), 0.10, alternative="greater").pvalue
        row[f"{grp}_p"] = f"{p:.3f}"
        key = {"score share": "ours", "in-sample": "insample", "plug-in": "plugin", "cross-conformal": "cross"}[v]
        add(f"{key}.{grp}_new_missed", mn, "int", "pages", "results/upg_time_misses.csv")
        add(f"{key}.{grp}_new_pages", len(new), "int", "pages", "results/upg_time_misses.csv")
        add(f"{key}.{grp}_new_rate", mn / len(new), "pct0", "fraction", "results/upg_time_misses.csv")
        add(f"{key}.{grp}_both_rate", mb / len(r), "pct0", "fraction", "results/upg_time_misses.csv")
        add(f"{key}.{grp}_p", float(p), ".3f", "probability", "results/upg_time_misses.csv")
    for grp, ks in groups(sorted({r["system"] for r in main})).items():
        m, n = missed(main, v, ks)
        row[f"full_{grp}"] = f"{m} of {n}"
    T.append(row)
# lengths in the order of time, both lists
for row, (label, v) in zip(T, calib):
    for grp, ks in [(g_, [k for k in ks_ if k in time_systems]) for g_, ks_ in PAIRS]:
        var, ref = nest(tim, v, "lines_both"), nest(tim, "score share", "lines_both")
        r, lo, hi = ratio(var, ref, "lines_both", ks)
        row |= {f"{grp}_lines": f"{r:.2f}", f"{grp}_lines_low": f"{lo:.2f}", f"{grp}_lines_high": f"{hi:.2f}"}
write("upg_constructions", A)
write("upg_time_misses", T)
for t, (label, v) in zip(A, cons):
    key = {"in-sample": "insample", "plug-in": "plugin", "cross-conformal": "cross"}[v]
    for grp in GRPS:
        for c in ("", "_low", "_high"):
            add(f"{key}.{grp}_ratio{c}", float(t[f"{grp}{c}"]), ".2f", "ratio", "results/upg_constructions.csv")

# B: other conformity scores
scores = [("Rank of the cause", "score rank"), ("Shares up to the cause", "score cumulative"), ("Margin to the best other", "score margin"), ("Points without share", "score points")]
B = lengths(main, scores, main, "score share", "B", f"{RUN}/main.csv")
for t, (label, v) in zip(B, scores):
    for grp in GRPS:
        for c in ("", "_low", "_high"):
            add(f"score_{v.split()[1]}.{grp}{c}", float(t[f"{grp}{c}"]), ".2f", "ratio", "results/upg_scores.csv")
write("upg_scores", B)

# C: groups of facts
facts = [("Without strength", "no strength"), ("Without time", "no time"), ("Without count", "no count"), ("Without ranker scores", "no rankers"), ("Ranker scores only", "rankers only"), ("Strength only", "strength only")]
C = lengths(abl, facts, abl, "all", "C", f"{RUN}/ablate.csv")
for t, (label, v) in zip(C, facts):
    for grp in GRPS:
        for c in ("", "_low", "_high"):
            add(f"{v.replace(' ', '_')}.{grp}{c}", float(t[f"{grp}{c}"]), ".2f", "ratio", "results/upg_ablation.csv")
write("upg_ablation", C)

# D: pull, start, waiting time
sv = [("Pull 0.3", "pull 0.3"), ("Pull 1", "pull 1"), ("Pull 10", "pull 10"), ("Pull 30", "pull 30"), ("Start at zero", "start zero")]
D_ = lengths(sens, sv, main, "score share", "D", f"{RUN}/sens.csv")
for t, (label, v) in zip(D_, sv):
    for grp in GRPS:
        for c in ("", "_low", "_high"):
            add(f"{v.replace(' ', '_').replace('.', '')}.{grp}{c}", float(t[f"{grp}{c}"]), ".2f", "ratio", "results/upg_sensitivity.csv")
write("upg_sensitivity", D_)
W = []
every = set.intersection(*[{x["system"] for x in wait if x["variant"] == f"wait {w}"} for w in (0, 30, 60, 120)])      # a system with too few pages at one waiting time is left out at all
add("wait.seen_systems", len(every - set(LAST)), "word", "systems", "results/upg_wait.csv")
for w in (0, 30, 60, 120):
    ours, rule = nest(wait, f"wait {w}", "lines"), nest(wait, f"rule wait {w}", "lines")
    row = dict(wait=w)
    for grp, ks in [(g_, tuple(k for k in ks_ if k in every)) if g_ == "seen" else (g_, ks_) for g_, ks_ in PAIRS]:
        assert all(k in every for k in ks), (grp, ks)
        r, lo, hi = ratio(ours, rule, "lines", list(ks))
        a = [x for x in wait if x["variant"] == f"wait {w}" and x["system"] in ks]
        b = [x for x in wait if x["variant"] == f"rule wait {w}" and x["system"] in ks]
        lines = float(np.exp(np.mean([np.log(np.mean([float(x["lines"]) for x in a if x["system"] == k])) for k in ks])))
        row |= {f"{grp}_pages": len(a), f"{grp}_lines": f"{lines:.1f}", f"{grp}_ratio": f"{r:.2f}", f"{grp}_low": f"{lo:.2f}", f"{grp}_high": f"{hi:.2f}",
                f"{grp}_caught": f"{100 * np.mean([int(x['caught']) for x in a]):.0f}", f"{grp}_caught_rule": f"{100 * np.mean([int(x['caught']) for x in b]):.0f}"}
        for c in ("ratio", "low", "high"):
            add(f"wait{w}.{grp}_{c}", float(row[f"{grp}_{c}"]), ".2f", "ratio", "results/upg_wait.csv")
        add(f"wait{w}.{grp}_pages", len(a), "int", "pages", "results/upg_wait.csv")
    W.append(row)
write("upg_wait", W)

# E: miss rates at every alpha from the stored arrays; missed causes by type of fault
rates = rd("miss_rates.csv")
E = []
for alpha in ("0.05", "0.1", "0.15", "0.2", "0.3"):
    row = dict(alpha=alpha)
    for grp in ("last", "seen"):
        for m in ("ours", "loudest"):
            r = [x for x in rates if x["group"] == grp and x["method"] == m and abs(float(x["alpha"]) - float(alpha)) < 1e-9]
            mn, n1, mb, n2 = (sum(int(x[c]) for x in r) for c in ("new_missed", "new_pages", "both_missed", "pages"))
            row |= {f"{grp}_{m}_new": f"{100 * mn / n1:.1f}", f"{grp}_{m}_both": f"{100 * mb / n2:.1f}"}
            add(f"rate{alpha.replace('.', '')}.{grp}_{m}_new", mn / n1, "pct0", "fraction", "results/upg_miss_rates.csv")
            add(f"rate{alpha.replace('.', '')}.{grp}_{m}_both", mb / n2, "pct0", "fraction", "results/upg_miss_rates.csv")
            if m == "ours":
                row |= {f"{grp}_new_pages": n1, f"{grp}_pages": n2}
    E.append(row)
write("upg_miss_rates", E)
for alpha in ("0.2", "0.3"):
    for grp in ("last", "seen"):
        r = [x for x in rates if x["group"] == grp and x["method"] == "ours" and abs(float(x["alpha"]) - float(alpha)) < 1e-9]
        p = binomtest(sum(int(x["new_missed"]) for x in r), sum(int(x["new_pages"]) for x in r), float(alpha), alternative="greater").pvalue
        add(f"rate{alpha.replace('.', '')}.{grp}_p", float(p), ".2f", "probability", "results/upg_miss_rates.csv")
fr = rd("missed_by_fault.csv") if os.path.isfile(f"{RUN}/missed_by_fault.csv") else []
if not any(x["system"] == "net26" and not x["kind"].startswith("kind ") for x in fr):
    print("table by type of fault left out: it needs the types of AIOps 2026, which are numbers in the stored copy")
    fr = []
cnt = defaultdict(lambda: [0, 0, 0, 0.0, 0.0, 0])
for x in fr:
    if x["system"] == "net26":
        c = cnt[x["fault"]]
        if x["method"] == "ours":
            c[0] += 1
            c[1] += int(x["missed"])
            c[3] += int(x["lines"]) / int(x["offered"])
        else:
            c[2] += int(x["missed"])
            c[4] += int(x["lines"]) / int(x["offered"])
order = sorted(cnt, key=lambda f: (-cnt[f][1], -cnt[f][2], -cnt[f][0], f))
hit = [f for f in order if cnt[f][1] + cnt[f][2]]
F_ = [dict(fault=f, pages=cnt[f][0], ours=cnt[f][1], rule=cnt[f][2], ours_read=f"{100 * cnt[f][3] / cnt[f][0]:.0f}", rule_read=f"{100 * cnt[f][4] / cnt[f][0]:.0f}") for f in hit]
rest = [f for f in order if f not in hit]
n = sum(cnt[f][0] for f in rest)
if cnt:
    F_.append(dict(fault=f"The other {len(rest)} types", pages=n, ours=0, rule=0, ours_read=f"{100 * sum(cnt[f][3] for f in rest) / n:.0f}", rule_read=f"{100 * sum(cnt[f][4] for f in rest) / n:.0f}"))
if cnt:
    write("upg_faults", F_)
    add("fault.types", len(cnt), "int", "types", "results/upg_faults.csv")
    add("fault.missed_types", sum(cnt[f][1] > 0 for f in cnt), "int", "types", "results/upg_faults.csv")

# F: processor time
tp = rd("timing_pages.csv")
names = {"net26": "AIOps 2026", "rca100": "RCA100", "sock23": "Sock Shop"}
rows_ = []
for k in LAST:
    r = [x for x in tp if x["system"] == k]
    if not r:
        continue
    a, b = (np.array([float(x[c]) for x in r]) for c in ("seconds_first", "seconds_second"))
    rows_.append(dict(system=names[k], pages=len(r), lines=max(int(x["lines"]) for x in r), examples_first=max(int(x["examples_first"]) for x in r), examples_second=max(int(x["examples_second"]) for x in r),
                      first_median=f"{np.median(a):.2f}", first_max=f"{a.max():.2f}", second_median=f"{np.median(b):.2f}", second_max=f"{b.max():.2f}"))
    for c, v in (("first_median", np.median(a)), ("first_max", a.max()), ("second_median", np.median(b)), ("second_max", b.max())):
        add(f"time.{k}_{c}", float(v), ".2f", "seconds", "results/upg_cost.csv")
    add(f"time.{k}_examples_second", rows_[-1]["examples_second"], "int", "examples", "results/upg_cost.csv")
    add(f"time.{k}_lines", rows_[-1]["lines"], "int", "lines", "results/upg_cost.csv")
write("upg_cost", rows_)
sc = rd("timing_scale.csv")
S_ = [dict(lines=L) | {f"n{r['examples']}": f"{float(r['seconds']):.3f}" for r in sc if r["lines"] == L} for L in ("10", "25", "50", "100")]
write("upg_scaling", S_)
add("time.scale_max", max(float(r["seconds"]) for r in sc), ".1f", "seconds", "results/upg_scaling.csv")

with open(f"{TABLES}/upg_numbers.csv", "w", newline="", encoding="utf-8") as h:
    w = csv.writer(h, lineterminator="\n")
    w.writerow(("key", "value", "rounding", "unit", "source"))
    w.writerows(N)
for name, t in (("constructions", A), ("time", T), ("scores", B), ("ablation", C), ("sensitivity", D_), ("wait", W), ("rates", E), ("faults", F_), ("cost", rows_), ("scaling", S_)):
    if t:
        print("==", name)
    for r in t:
        print("  ", r)

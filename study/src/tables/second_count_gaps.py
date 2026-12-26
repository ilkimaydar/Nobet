"""Second count of what gaps.py says (2026-12-26). It stands here to be read, because it opens the alarm file of AIOps 2026, a data set that names no licence. It shares no code with them: it opens the stored arrays and the alarm files itself, with plain
loops, and imports nothing of the project. It wrote results/paper/second_count_gaps.txt."""
import csv, glob, io, json, lzma, math, os
import numpy
TOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..") + "/"
R = TOP + "results/paper/"
OURS, RULE = "own points", "rule: largest deviation first"
say, wrong = [], 0


def compare(name, mine, theirs, tolerance=6e-5):
    global wrong
    ok = (mine == theirs) if isinstance(mine, str) or isinstance(theirs, str) else abs(mine - theirs) <= tolerance
    wrong += not ok
    say.append(f"{'equal' if ok else 'DIFFERS'}  {name}: {mine if isinstance(mine, (str, int)) else round(mine, 4)} | {theirs}")


def table(name):
    with open(R + name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


printed = {r["key"]: float(r["value"]) for r in table("gaps_numbers.csv")}
gaps, links = {r["key"]: r for r in table("table_gaps.csv")}, {r["key"]: r for r in table("table_links.csv")}


def arrays(key):
    """every stored array of a system; the parts of one system may lie in several files"""
    out = {}
    for p in [f"{TOP}results/systems/{key}.npz"]:
        if os.path.exists(p):
            with numpy.load(p) as z:
                for a in z.files:
                    out.setdefault(a, z[a])
    return out


ratios = {"last": [], "second": []}
for key, row in gaps.items():
    z = arrays(key)
    names, rate = [str(x) for x in z["methods"]], [i for i, x in enumerate(z["alphas"]) if 0.099 < x < 0.101][0]
    o, r = names.index(OURS), names.index(RULE)
    for what in ("service", "type"):
        for tail in ("", " control"):
            sel = [i for i in range(len(z["left_at"])) if str(z["left_at"][i][1]) == what + tail]
            end = tail.replace(" ", "_")
            if not sel:
                compare(f"{key}, {what}{tail}, not run", row[f"{what}_lines{end}"], "")
                continue
            compare(f"{key}, {what}{tail}, lines", sum(int(z["left_lines"][i, o, rate]) for i in sel) / len(sel), float(row[f"{what}_lines{end}"]))
            compare(f"{key}, {what}{tail}, caught", 100 * sum(bool(z["left_caught"][i, o, rate]) for i in sel) / len(sel), float(row[f"{what}_caught{end}"]))
    pages = [int(a[0]) for a in z["noise_at"]]
    n = len(pages)
    for m, c in ((o, "ours"), (r, "rule")):
        compare(f"{key}, wrong names, {c}", sum(int(z["noise_lines"][i, m, rate]) for i in range(n)) / n, float(row[f"wrong_{c}"]))
        compare(f"{key}, right names, {c}", sum(int(z["kind_lines"][p, m, rate]) for p in pages) / n, float(row[f"right_{c}"]))
    compare(f"{key}, wrong names, caught", 100 * sum(bool(z["noise_caught"][i, o, rate]) for i in range(n)) / n, float(row["wrong_caught"]))
    compare(f"{key}, right names, caught", 100 * sum(bool(z["kind_caught"][p, o, rate]) for p in pages) / n, float(row["right_caught"]))
    ratios[row["part"]].append(sum(int(z["noise_lines"][i, o, rate]) for i in range(n)) / sum(int(z["noise_lines"][i, r, rate]) for i in range(n)))
for part, k in (("last", "last.wrong_share"), ("second", "wrong.share")):
    compare(f"wrong names, ours / rule, {part}", math.prod(ratios[part]) ** (1 / len(ratios[part])), printed[k])

# ---- the alarm files, read from scratch
ENTRY = {"rca100": ("frontend-proxy", "frontend"), "sock23": ("front-end",), "net26": tuple(f"{s}-traffic-vm" for s in ("beida", "chengdu", "guangzhou", "nanjing", "shanghai", "shenyang", "wuhan", "xian"))}
USED = ("cpu", "mem", "disk", "diskio", "socket", "net", "latency", "latency-50", "latency-90", "error", "workload", "load", "gone")
files = [f"{TOP}data/alarms/{x}.bin" for x in ("net26", "rca100", "sock23")]
opened = [f"{TOP}data/alarms/{x}.bin" for x in ("rcaeval", "openrca2_inesc_1", "openrca2_inesc_2")]
incidents = {k: [] for k in ENTRY}
for f in files:
    z = numpy.load(io.BytesIO(lzma.decompress(open(f, "rb").read())))
    cases = list(csv.DictReader(io.StringIO(bytes(z["cases"]).decode("utf-8"))))
    services, kinds = [str(x) for x in z["services"]], [str(x) for x in z["kinds"]]
    by = {}
    for c, s, k, a, b in zip(z["case"].tolist(), z["service"].tolist(), z["kind"].tolist(), z["s0"].tolist(), z["s1"].tolist()):
        if kinds[k] in USED and services[s] not in ("loadgenerator", "load-generator", "locust"):
            by.setdefault(c, []).append((services[s], kinds[k], a, b))
    for c, q in enumerate(cases):
        k = q["system"]
        if k not in ENTRY or float(q["first"]) > -660 or float(q["last"]) < 60:
            continue
        asks = [b for s, kind, a, b in by.get(c, []) if s in ENTRY[k] and kind.startswith(("latency", "error")) and 0 <= b <= 600]
        if not asks or min(asks) + 60 > float(q["last"]):
            continue
        t, roots = min(asks), q["root"].split("|")
        spoke = any(s in roots and 0 <= a <= t + 60 and a >= t - 600 for s, _, a, _ in by[c])
        incidents[k].append((float(q["start"]) + t, q["root"] + "|" + q["fault"], spoke, len(roots)))
total = {"missed": 0, "missed rule": 0, "pages": 0, "silent": 0, "spared": 0}
for k, v in incidents.items():
    z = arrays(k)
    names, rate = [str(x) for x in z["methods"]], [i for i, x in enumerate(z["alphas"]) if 0.099 < x < 0.101][0]
    enough = lambda t: len({kind for w, kind, spoke, _ in v if spoke and w + 1200 < t}) >= 9
    late = sum(1 for t, _, spoke, _ in v if not spoke and enough(t))
    counted, before, before_all = sum(1 for t, _, spoke, _ in v if spoke and enough(t)), sum(1 for t, _, spoke, _ in v if spoke and not enough(t)), sum(1 for t, *_ in v if not enough(t))
    compare(f"{k}, pages from the ninth closed kind on", counted, len(z["time_at"]))
    compare(f"{k}, pages with an alarm of the cause before the ninth kind was closed", before, int(printed[f"last.pages_to_nine_{k}"]))
    say.append(f"       {k}: {before_all} pages of any kind before the ninth kind was closed; {sum(1 for x in v if not x[2])} pages without an alarm of the cause, {late} of them later")
    o, r = names.index(OURS), names.index(RULE)
    miss = [sum(1 for i in range(counted) if not z["time_caught_both"][i, m, rate]) for m in (o, r)]
    total = {"missed": total["missed"] + miss[0], "missed rule": total["missed rule"] + miss[1], "pages": total["pages"] + counted, "silent": total["silent"] + late,
             "spared": total["spared"] + (here := sum(int(z["time_lines_both"][i, r, rate]) - int(z["time_lines_both"][i, o, rate]) for i in range(counted)))}
    if k != "sock23":
        compare(f"{k}, rule, share missed with silent causes", (miss[1] + late) / (counted + late), printed["read.rca_with_silent_rule" if k == "rca100" else "read.main_with_silent_rule"])
    if k == "net26":
        compare("net26, lines spared", here, int(printed["read.spared_main"]))
    kinds2 = {kind for _, kind, spoke, roots in v if spoke and roots > 1}
    compare(f"{k}, kinds on a link", len(kinds2), int(links[k]["link_kinds"]))
    nine = [i for i in range(len(z["curve_at"])) if int(z["curve_at"][i][0]) == 9]                                       # the single draws with nine closed kinds, from the arrays of the run
    a, b = [float(z["curve_lines"][i, o, rate]) for i in nine], [float(z["curve_lines"][i, r, rate]) for i in nine]
    if k != "net26":
        compare(f"{k}, draws with nine kinds in which ours are shorter, of {len(nine)}", sum(x < y for x, y in zip(a, b)), int(printed[f"last.nine_shorter_{k}"]))
        import random
        dice, got = random.Random(26), []
        for _ in range(40000):
            s = [dice.randrange(len(nine)) for _ in nine]
            got.append(sum(a[i] for i in s) / sum(b[i] for i in s))
        got.sort()
        for e, at in (("low", 1000), ("high", 39000)):
            compare(f"{k}, nine kinds, interval over the draws, {e} (other random samples)", got[at], printed[f"last.nine_rec_{e}_{k}"], 0.01)
    if k == "rca100":
        compare("rca100, lines with nine kinds", sum(a) / len(a), printed["last.nine_lines_rca100"])
compare("last test, rule, share missed with silent causes", (total["missed rule"] + total["silent"]) / (total["pages"] + total["silent"]), printed["read.with_silent_rule"])
compare("last test, ours, the same", (total["missed"] + total["silent"]) / (total["pages"] + total["silent"]), {r["key"]: float(r["value"]) for r in table("read_numbers.csv")}["read.with_silent"])
compare("last test, lines spared", total["spared"], int(printed["read.spared"]))
compare("last test, more causes missed", total["missed"] - total["missed rule"], int(printed["read.more_missed"]))
seen = [0, 0, 0]                                                                                                         # the ten seen systems with a clock, from the arrays of the runs
for k in links:
    if k not in ENTRY:
        z = arrays(k)
        if "time_caught_both" in z:
            names, rate = [str(x) for x in z["methods"]], [i for i, x in enumerate(z["alphas"]) if 0.099 < x < 0.101][0]
            v = z["time_caught_both"]
            seen = [seen[0] + len(v), seen[1] + sum(1 for q in v if not q[names.index(OURS), rate]), seen[2] + sum(1 for q in v if not q[names.index(RULE), rate])]
say.append(f"       seen systems with a clock: pages {seen[0]}, causes missed by ours {seen[1]}, by the rule {seen[2]}")
compare("seen systems, more causes missed", seen[1] - seen[2], int(printed["read.more_missed_seen"]))
several = {}
for f in opened:                                                                                                       # OpenRCA 2.0 is the only collection whose files say how many faults count
    z = numpy.load(io.BytesIO(lzma.decompress(open(f, "rb").read())))
    for q in csv.DictReader(io.StringIO(bytes(z["cases"]).decode("utf-8"))):
        if q.get("n_required", "1") not in ("1", "1.0", ""):
            several[q["suite"] + " " + q["system"].replace("-out", "")] = several.get(q["suite"] + " " + q["system"].replace("-out", ""), 0) + 1
say.append(f"       incidents with several faults: {several}")
compare("incidents with several faults", sum(several.values()), int(printed["data.several"]))
for k, r in links.items():                                                                                             # two places in the name of a kind
    z = arrays(k)
    two = [i for i, x in enumerate(z["kinds"]) if "|" in str(x)[:str(x).rindex("|")]]
    compare(f"{k}, kinds on a link, from the names", len(two), int(r["link_kinds"]))
    compare(f"{k}, pages with such a fault", sum(1 for x in z["kind"].tolist() if x in two), int(r["link_pages"]))
say.append(f"{sum(x.startswith(('equal', 'DIFFERS')) for x in say)} comparisons, {wrong} differ")
open(R + "second_count_gaps.txt", "w", encoding="utf-8").write("\n".join(say) + "\n")
print("\n".join(x for x in say if not x.startswith("equal")))

"""twin_g.py: the reading list of paper DC, the plan of the last test. Written by the second program from the text PLAN_G_method.md alone
(sha256 89e32b0985afcb071e15a96a61a7b71561c98fbc2bc81267bd84fe1c3b2044ad). Python and NumPy (SciPy for the Beta quantiles).
Not opened before the numbers were hashed: study_g, study_final (but elsewhere.json), homelist3_pkg, THEORY.md, baselines/plan_g,
a file of ours to DC-58. The numbers in brackets, such as [7.2], are the parts of that text.
(Gn) marks a choice that the text leaves open; see CHOICES_G.md.
"""
import csv
import io
import json
import lzma
import math

import numpy as np

STEPS = np.array([0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 300])                                     # [7.1] d0 ... d300
SIGNALS = ["processor", "memory", "disk", "sockets", "latency", "errors", "load up", "load down", "stopped"]
SIGNAL_OF = {"cpu": 0, "mem": 1, "disk": 2, "diskio": 2, "socket": 3, "net": 3, "latency": 4, "latency-50": 4,
             "latency-90": 4, "error": 5, "workload": 6, "load": 6, "gone": 8}                     # load: 6 up, 7 down
IGNORED = {"loadgenerator", "load-generator", "locust"}
TRAFFIC = [s + "-traffic-vm" for s in ("beida", "chengdu", "guangzhou", "nanjing", "shanghai", "shenyang", "wuhan", "xian")]
ASKING = {"ob": ["frontend", "frontend-external"], "ss": ["front-end"], "tt": ["ts-ui-dashboard", "ts-gateway-service"],
          "ts": ["ts-ui-dashboard", "ts-gateway-service"], "hs": ["frontend"], "otel-demo": ["frontend-proxy", "frontend"],
          "a25": ["frontend"], "market1": ["frontend"], "market2": ["frontend"], "bank": ["IG01", "IG02"],
          "isp": ["os_021", "os_022"], "net26": TRAFFIC, "rca100": ["frontend-proxy", "frontend"], "sock23": ["front-end"]}
RANKERS, QUIET = ("BARO", "N-Sigma", "CIE"), ("60", "120", "300")
SCALE = np.array([0.993, 0.394, 0.686, 1.416, 1.385, 0.790, 0.891, 0.490, 0.611,                   # [7.4]
                  0.344, 0.363, 0.295, 1.774, 0.382, 0.215, 0.204, 1.078, 0.564,
                  2.49, 1.87, 2.05, 2.63, 1.86, 2.10, 2.81, 2.06, 2.35])
W0 = np.where(np.arange(27) < 9, SCALE, 0.0)                                                       # [7.5]
W0[6] = 0.0
ALPHA, TINY = 0.10, 1e-9
PLAIN = ("a25", "bank", "isp", "market1", "market2")
NEW = ("net26", "rca100", "sock23")


# ------------------------------------------------------------------------------------------------ [7.1] files
def read_alarms(path):
    """All incidents of one alarm file, in the order of its table."""
    z = np.load(io.BytesIO(lzma.open(path).read()), allow_pickle=False)
    table = list(csv.DictReader(io.StringIO(z["cases"].tobytes().decode())))
    kinds, services = [str(k) for k in z["kinds"]], [str(s) for s in z["services"]]
    reached = np.stack([z["s%d" % j] for j in range(4)], 1).astype(float)
    reached[reached == 32767] = np.inf
    size = 4.0 * 2.0 ** (np.stack([z["d%d" % t] for t in STEPS], 1).astype(float) / 12.0)
    order = np.argsort(z["case"], kind="stable")
    begin = np.searchsorted(z["case"][order], np.arange(len(table) + 1))
    out = []
    for n, row in enumerate(table):
        at = order[begin[n]:begin[n + 1]]                                 # the rows of this incident in the order of the file
        out.append(dict(row=row, name=row["name"], root=row["root"], fault=row["fault"], start=seconds(row["start"]),
                        service=[services[k] for k in z["service"][at]], raw=[kinds[k] for k in z["kind"][at]],
                        rose=z["rose"][at].astype(int), reached=reached[at], size=size[at]))
    return out


def seconds(x):
    """A number of the table; an empty field (an incident without a record) is no number, and every comparison with it is false."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def system_of(inc):
    """Name of the system of an incident, or None if the incident is not used [7.1]."""
    row, plain = inc["row"], inc["row"]["system"]
    if plain in PLAIN:
        used = seconds(row["first"]) <= -660 and seconds(row["last"]) >= 660 and (plain != "a25" or row["source"] == "spans")
        return plain if used else None
    if plain in NEW:
        return plain if seconds(row["first"]) <= -660 and seconds(row["last"]) >= 60 else None
    if int(row.get("n_required") or 1) != 1:                              # (G2) RCAEval has no such column: all incidents
        return None
    return row["suite"] + " " + (plain[:-4] if plain.endswith("-out") else plain)


def read_scores(paths):
    """name of the incident -> "60", "120", "300" -> ranker -> source -> score."""
    out = {}
    for path in paths:
        for name, x in json.loads(lzma.open(path).read()).items():
            if "entry" in x:
                assert name not in out, name
                out[name] = {q: {r: {s: float(v) for s, v in x["entry"][q].get(r, {}).items() if s not in IGNORED and v is not None}
                                 for r in RANKERS} for q in QUIET if q in x["entry"]}
    return out


# ------------------------------------------------------------------------------------ [7.2] page, [7.3] lines, [7.4] facts
def page_of(inc, system, scores):
    """None if nobody asks. Otherwise the page: its lines in the order of their names, facts, fixed values, faults."""
    ask = ASKING[system.split(" ")[-1]]
    rows = [i for i, (s, k) in enumerate(zip(inc["service"], inc["raw"]))
            if s in ask and SIGNAL_OF.get(k) in (4, 5) and 0 <= inc["reached"][i, 1] <= 600]
    if not rows:
        return None
    i = min(rows, key=lambda i: (inc["reached"][i, 1], inc["reached"][i, 0], i))
    t, asker = float(inc["reached"][i, 1]), inc["service"][i]
    if system in NEW and t + 60 > seconds(inc["row"]["last"]):
        return None
    near = {}
    for i, (s, k) in enumerate(zip(inc["service"], inc["raw"])):
        begin = inc["reached"][i, 0]
        if s in IGNORED or k not in SIGNAL_OF or not t - 600 <= begin <= t + 60:
            continue
        signal = SIGNAL_OF[k]
        if signal == 6 and inc["rose"][i] == 0:
            signal = 7
        size = inc["size"][i, np.flatnonzero(STEPS <= t + 60 - begin)[-1]]
        near.setdefault(s, []).append((signal, float(size), t - float(begin), float(begin), inc["reached"][i], k, i))
    names = sorted(near)
    opened = {s: min(a[3] for a in near[s]) for s in names}               # second of the first alarm of the source
    order = sorted(names, key=lambda s: (opened[s], s))
    x, fault, top = np.zeros((len(names), 27)), np.zeros(len(names), bool), np.zeros((len(names), 2))
    for n, s in enumerate(names):
        alarms = near[s]
        for a in alarms:                                                  # 1 to 9
            x[n, a[0]] = max(x[n, a[0]], 1 + 3 * math.log(min(a[1], 100.0) / 4.0) / math.log(25.0))
        largest = max(a[1] for a in alarms)
        h = min(abs(a[2]) for a in alarms if a[1] == largest)
        g, f = min(abs(a[2]) for a in alarms), max(a[2] for a in alarms)
        x[n, 9:18] = (math.exp(-g / 60), math.exp(-h / 60), math.exp(-h / 240), f / 100, 1.0 if f > 120 else 0.0,
                      1.0 / (1 + order.index(s)), 1.0 if s == asker else 0.0, len({a[0] for a in alarms}), math.log(1 + len(alarms)))
        fault[n] = s in inc["root"].split("|") and any(a[3] >= 0 for a in alarms)
        top[n] = largest, h
    raw = np.full((len(names), 9), -np.inf)
    mine = scores.get(inc["name"], {})
    for q, w in enumerate(QUIET):
        for r, ranker in enumerate(RANKERS):
            table = mine.get(w, {}).get(ranker, {})
            for n, s in enumerate(names):
                if s in table:
                    raw[n, 3 * q + r] = table[s]
                    x[n, 18 + 3 * q + r] = round(math.log(1 + min(max(table[s], 0.0), 1e6)), 2)       # 19 to 27
    fusion = np.full((len(names), 3), -np.inf)                            # amendment G1, 7.7: a source without a score from any ranker has the value minus infinity
    for q, w in enumerate(QUIET):
        for ranker in RANKERS:
            table = mine.get(w, {}).get(ranker, {})                       # (G5) all sources with a score, on the page or not
            if len(set(table.values())) < 2:                              # a ranker whose scores are all equal is left out
                continue
            place = {s: p for p, s in enumerate(sorted(table, key=lambda s: (-table[s], s)), 1)}
            for n, s in enumerate(names):
                if s in place:
                    fusion[n, q] = max(fusion[n, q], 0.0) + 1.0 / (60 + place[s])
    strengths = x[:, [0, 1, 2, 3, 4, 5, 7, 8]].sum(1)
    cause = min(np.flatnonzero(fault), key=lambda n: (-strengths[n], names[n])) if fault.any() else -1
    deviation = 1e6 * np.log(top[:, 0]) - top[:, 1]
    asking = np.array([s == asker for s in names])
    return dict(name=inc["name"], t=t, asker=asker, names=names, x=x, fault=fault, cause=int(cause), kind=inc["root"] + "|" + inc["fault"],
                clock=inc["start"] + t, deviation=deviation, asking=deviation + 1e9 * asking, raw=raw, fusion=fusion, near=near,
                scored=inc["name"] in scores)


class System:
    """The speaking pages of one system in padded arrays: page, line, fact."""

    def __init__(self, name, pages, counts=None):
        self.name, self.pages, self.counts = name, pages, counts
        self.kind_names = sorted({p["kind"] for p in pages})                                        # [7.3] character codes
        number = {k: i for i, k in enumerate(self.kind_names)}
        self.kind = np.array([number[p["kind"]] for p in pages])
        self.n, self.n_kinds = len(pages), len(self.kind_names)
        self.length = np.array([len(p["names"]) for p in pages])
        width = int(self.length.max())
        self.mask = np.arange(width) < self.length[:, None]
        self.z = np.zeros((self.n, width, 27))
        self.fault = np.zeros((self.n, width), bool)
        for i, p in enumerate(pages):
            self.z[i, :self.length[i]] = p["x"] / SCALE
            self.fault[i, :self.length[i]] = p["fault"]
        self.cause = np.array([p["cause"] for p in pages])
        self.clock = np.array([p["clock"] for p in pages])
        self.first = first_pages(self, np.arange(self.n))

    def padded(self, key):
        """A value per line of every page, minus infinity behind the last line."""
        out = np.full(self.mask.shape, -np.inf)
        for i, p in enumerate(self.pages):
            out[i, :self.length[i]] = p[key] if isinstance(key, str) else key(p)
        return out


def first_pages(d, among):
    """[7.3] the first page of every kind among some pages: smallest clock, then earlier in the file."""
    best = {}
    for i in among:
        k = d.kind[i]
        if k not in best or d.clock[i] < d.clock[best[k]]:
            best[k] = i
    return np.array([best[k] for k in sorted(best)], int)


# -------------------------------------------------------------------------------------------------------- [7.5] learning
def shares(z, mask, w):
    """exp(w.z) over its sum over the lines of the page; z: pages, lines, facts."""
    s = np.where(mask, z @ w, -np.inf)
    s -= s.max(-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(-1, keepdims=True)


def terms(z, mask, cause, w):
    """For every unit: - ln(share of the cause), its gradient, its matrix of second derivatives."""
    s = np.where(mask, z @ w, -np.inf)
    top = s.max(-1, keepdims=True)
    e = np.exp(s - top)
    total = e.sum(-1, keepdims=True)
    p = e / total
    at = np.arange(len(z))
    loss = top[:, 0] + np.log(total[:, 0]) - s[at, cause]
    pz = p[:, :, None] * z
    mean = pz.sum(1)
    return loss, mean - z[at, cause], np.matmul(pz.transpose(0, 2, 1), z) - mean[:, :, None] * mean[:, None, :]


def learn(z, mask, cause, w0, start=None):
    """The minimum of F [7.5] by Newton's method, with the terms of the units at the minimum."""
    w, unit = (w0 if start is None else start).copy(), 3.0 * np.eye(len(w0))
    if not len(z):
        return w0.copy(), None
    loss, g, a = terms(z, mask, cause, w)
    value = loss.sum() + 1.5 * ((w - w0) ** 2).sum()
    for _ in range(100):
        step = -np.linalg.solve(a.sum(0) + unit, g.sum(0) + 3.0 * (w - w0))
        size = 1.0
        while True:
            new = w + size * step
            loss, g1, a1 = terms(z, mask, cause, new)
            value1 = loss.sum() + 1.5 * ((new - w0) ** 2).sum()
            if value1 <= value + 1e-10 * (1 + abs(value)) or size < 1e-8:
                break
            size /= 2
        w, value, g, a = new, value1, g1, a1
        if size == 1.0 and np.abs(step).max() < 1e-6:                     # the error after this step is of the order of its square
            return w, (g, a)
    raise RuntimeError("no convergence")


def without_own(z, mask, cause, w, g, a):
    """[7.6 (2), (3)] w_k = w + (A - A_k)^(-1) g_k for every unit, and the shares of all lines of its page under w_k."""
    left = a.sum(0) + 3.0 * np.eye(len(w)) - a
    wk = w + np.linalg.solve(left, g[:, :, None])[:, :, 0]
    s = np.where(mask, np.matmul(z, wk[:, :, None])[:, :, 0], -np.inf)
    s -= s.max(-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(-1, keepdims=True)


# --------------------------------------------------------------------------------------- [7.6] the list, [7.7] fixed values
def own_list(d, units, page, facts=27, detail=False):
    """Which lines of the new page are read, by the full conformal form; units: numbers of the closed units (pages)."""
    m, n = int(d.length[page]), len(units)
    if n == 0:
        return np.ones(m, bool)
    at = np.r_[units, page]
    width = int(d.length[at].max())
    z, mask, cause, w0 = d.z[at][:, :width, :facts], d.mask[at][:, :width], d.cause[at].copy(), W0[:facts]
    start, _ = learn(z[:-1], mask[:-1], cause[:-1], w0)
    c = np.zeros(m)
    for s in range(m):                                                    # the new page is added once for every line
        cause[-1] = s
        w, (g, a) = learn(z, mask, cause, w0, start)
        t = without_own(z, mask, cause, w, g, a)[np.arange(n + 1), cause]
        c[s] = (t <= t[-1] + TINY).sum() / (n + 1)
    return c if detail else c > ALPHA + TINY


def fixed_list(d, value, units, page):
    """[7.7] value: padded values of all lines; T_k = value of the cause of the closed unit k."""
    v = value[page, :d.length[page]]
    if not len(units):
        return np.ones(len(v), bool)
    t = value[units, d.cause[units]]
    c = (1 + (t[None, :] <= v[:, None] + TINY).sum(1)) / (len(units) + 1)
    return c > ALPHA + TINY


def fixed_values(d, elsewhere):
    """All rows of [7.7] with a fixed value, padded."""
    out = {"equal points": np.where(d.mask, shares(d.z, d.mask, W0), -np.inf),
           "points from elsewhere": np.where(d.mask, shares(d.z, d.mask, elsewhere), -np.inf) if elsewhere is not None else None,
           "largest deviation first": d.padded("deviation"), "asking source first": d.padded("asking")}
    for q, w in enumerate(QUIET):
        for r, ranker in enumerate(RANKERS):
            out["%s, %s s, value" % (ranker, w)] = d.padded(lambda p, j=3 * q + r: p["raw"][:, j])
        out["fusion, %s s, value" % w] = d.padded(lambda p, j=q: p["fusion"][:, j])
    for m in [m for m in out if m.endswith("value")]:
        out[m.replace("value", "first K")] = first_k(d, out[m])
    return {m: v for m, v in out.items() if v is not None}


def first_k(d, value):
    """[7.7] minus the number of lines of the page with a larger value."""
    out = np.full(value.shape, -np.inf)
    for i in range(d.n):
        v = value[i, :d.length[i]]
        out[i, :len(v)] = -(v[None, :] > v[:, None]).sum(1)
    return out


# -------------------------------------------------------------------------------------- [7.11] what the operator knows before
def beta_points(a, b, cache={}):
    if (a, b) not in cache:
        from scipy.stats import beta
        cache[a, b] = beta.ppf((np.arange(1, 401) - 0.5) / 400, a, b)
    return cache[a, b]


def expected_length(values, mask, cause, m):
    """values: of the lines of the n closed pages (each under the weights without its own page); m closed kinds to come."""
    n, per_page = len(values), float(mask.sum(1).mean())
    a = math.floor(ALPHA * (m + 1) + TINY)
    if a == 0 or n == 0:
        return per_page
    t = np.sort(values[np.arange(n), cause])
    every = np.sort(values[mask])
    l = (len(every) - np.searchsorted(every, t - TINY, side="left")) / n
    x = np.r_[0.0, np.arange(1, n + 1) / (n + 1), 1.0]
    return float(np.interp(beta_points(a, m + 1 - a), x, np.r_[per_page, l, l[-1]]).mean())


def hidden(values, mask, cause):
    """[7.11] is the cause of a page behind more than half of its innocent lines?"""
    out = []
    for v, k, c in zip(values, mask, cause):
        other = np.delete(v[k], c)
        out.append(bool((other > v[c] + TINY).sum() + 0.5 * (np.abs(other - v[c]) <= TINY).sum() > 0.5 * len(other)))
    return np.array(out)


def closed_view(d, units, facts=27):
    """One fit on the closed units and the shares of their lines without their own page."""
    z, mask, cause = d.z[units][:, :, :facts], d.mask[units], d.cause[units]
    w, (g, a) = learn(z, mask, cause, W0[:facts])
    return without_own(z, mask, cause, w, g, a), mask, cause


# ------------------------------------------------------------------------------------------------------- [7.8] histories
def score(d, page, read):
    """[7.9] number of lines read; is a line at fault among them?"""
    return int(read.sum()), bool((read & d.fault[page, :len(read)]).any())


def every_kind_once_new(d, page, fixed, own=(27, 18)):
    """Closed units = first pages of all other kinds."""
    units = d.first[d.kind[d.first] != d.kind[page]]
    out = {}
    for facts in own:
        out["own points" if facts == 27 else "own points, 18 facts"] = score(d, page, own_list(d, units, page, facts))
    for m, v in fixed.items():
        out[m] = score(d, page, fixed_list(d, v, units, page))
    return out


def order_of_time(d, page, fixed, wait=1200.0, need=9, facts=27):
    """None if fewer than nine kinds are closed."""
    closed = np.flatnonzero(d.clock + wait < d.clock[page])
    if len(np.unique(d.kind[closed])) < need:
        return None
    a_units = first_pages(d, closed)
    out = {"closed": (len(a_units), len(closed), bool(d.kind[page] in d.kind[closed]))}
    a, b = own_list(d, a_units, page, facts), own_list(d, closed, page, facts)
    out |= {"own points, A": score(d, page, a), "own points, B": score(d, page, b), "own points, both": score(d, page, a | b)}
    for m, v in fixed.items():
        a, b = fixed_list(d, v, a_units, page), fixed_list(d, v, closed, page)
        out |= {m + ", A": score(d, page, a), m + ", B": score(d, page, b), m + ", both": score(d, page, a | b)}
    return out


def random_history(d, k, draw, fixed, facts=27, new=40):
    """K closed kinds and the first pages of the next 40 kinds of the order."""
    order = np.random.default_rng([k, draw]).permutation(d.n_kinds)
    first = {int(d.kind[i]): i for i in d.first}
    units, pages = np.array([first[j] for j in order[:k]], int), [first[j] for j in order[k:k + new]]
    if not pages:                                                         # (G9) no kind is left to be new
        return None
    values, mask, cause = closed_view(d, units, facts)
    out = {"pages": [int(p) for p in pages], "expected": expected_length(values, mask, cause, k)}
    out["own points"] = [score(d, p, own_list(d, units, p, facts)) for p in pages]
    for m, v in fixed.items():
        out[m] = [score(d, p, fixed_list(d, v, units, p)) for p in pages]
    return out


# -------------------------------------------------------------------------------------------------- systems, weights elsewhere
APPLICATION = {"ob": "ob", "a25": "ob", "market1": "ob", "market2": "ob", "ss": "ss", "sock23": "ss", "tt": "train ticket",
               "ts": "train ticket", "hs": "hs", "otel-demo": "otel-demo", "rca100": "otel-demo", "bank": "bank", "isp": "isp",
               "net26": "net26"}


def load_systems(alarm_files, score_files):
    """All systems with their speaking pages, and per system the numbers of incidents used, asked, speaking."""
    scores, pages, counts = read_scores(score_files), {}, {}
    for path in alarm_files:
        for inc in read_alarms(path):
            system = system_of(inc)
            if system is None:
                continue
            c = counts.setdefault(system, dict(used=0, asked=0, speaking=0, scored=0))
            c["used"] += 1
            p = page_of(inc, system, scores)
            if p is None:
                continue
            c["asked"] += 1
            if p["fault"].any():
                c["speaking"] += 1
                c["scored"] += p["scored"]
                pages.setdefault(system, []).append(p)
    return {s: System(s, p, counts[s]) for s, p in pages.items()}, counts


def learn_from_pages(sets):
    """[7.5] on some pages of several systems; sets: (System, numbers of pages)."""
    width = max(d.mask.shape[1] for d, _ in sets)
    z = np.concatenate([np.pad(d.z[u], ((0, 0), (0, width - d.z.shape[1]), (0, 0))) for d, u in sets])
    mask = np.concatenate([np.pad(d.mask[u], ((0, 0), (0, width - d.z.shape[1]))) for d, u in sets])
    return learn(z, mask, np.concatenate([d.cause[u] for d, u in sets]), W0)[0]


def points_from_elsewhere(systems, name):
    """[7.7] learned on the first pages of all kinds of the opened systems that run another application."""
    app = APPLICATION[name.split(" ")[-1]]
    return learn_from_pages([(d, d.first) for s, d in systems.items() if s not in NEW and APPLICATION[s.split(" ")[-1]] != app])

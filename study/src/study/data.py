"""Alarm files and scores of published rankers -> one System per deployment: the lines of every page whose faulty source had spoken when the agent read."""
from __future__ import annotations
from dataclasses import dataclass
import io
import json
import lzma
import numpy as np
import pandas as pd
from homelist.facts import START as START18, lines
from homelist.points import louder
from homelist.recordings import CLIENTS, Alarms, Questions, first_alarm, near
from homelist.rivals import rules
from homelist.table import pairs

GATE = ("ts-ui-dashboard", "ts-gateway-service")
SITES = ("beida", "chengdu", "guangzhou", "nanjing", "shanghai", "shenyang", "wuhan", "xian")
ENTRY = {"ob": ("frontend", "frontend-external"), "ss": ("front-end",), "tt": GATE, "ts": GATE, "hs": ("frontend",), "otel-demo": ("frontend-proxy", "frontend"),
         "a25": ("frontend",), "bank": ("IG01", "IG02"), "isp": ("os_021", "os_022"), "market1": ("frontend",), "market2": ("frontend",),
         "net26": tuple(f"{s}-traffic-vm" for s in SITES), "sock23": ("front-end",), "rca100": ("frontend-proxy", "frontend")}
RECORD, SHORT = 660, ("net26", "sock23", "rca100")                                             # seconds of record needed before and after the fault; of the SHORT ones after it: until the page is read
FRESH = ("a25", "bank", "isp", "market1", "market2", *SHORT)
SPANS, RANKERS = ("60", "120", "300"), ("BARO", "N-Sigma", "CIE")                               # the quiet part of a ranker ends so many seconds before the page
SCORE_SCALE = np.array([2.49, 1.87, 2.05, 2.63, 1.86, 2.10, 2.81, 2.06, 2.35])                 # spread of ln(1 + score) over the lines of the twelve development systems
START = np.r_[START18, np.zeros(9)]                                                           # 18 facts of the alarms, 9 of the rankers


@dataclass(frozen=True)
class System:
    name: str
    fact: np.ndarray           # (lines, 27), scaled
    page: np.ndarray           # 0 .. n-1, sorted
    at_fault: np.ndarray       # line of a faulty source that has spoken
    cause: np.ndarray          # the unit's cause: the louder one if the fault lies at two places
    source: np.ndarray
    value: np.ndarray          # (lines, fixed methods)
    methods: tuple             # their names
    kind: np.ndarray           # per page: number of its kind
    kinds: np.ndarray          # "source|type of fault"
    when: np.ndarray           # per page: clock time of the asking alarm, seconds
    case: np.ndarray
    counts: dict               # incidents, asked, spoke

    @property
    def n(self) -> int:
        return len(self.kind)


def key_of(cases: pd.DataFrame) -> np.ndarray:
    """re1 ob, inesc ss, ops ts, ... for the development sets, the plain name for the others; "" for incidents that are not used"""
    system, suite = cases.system.astype(str).str.replace("-out", "", regex=False), cases.suite.astype(str)
    plain = system.isin(FRESH).to_numpy()
    key = np.where(plain, system, suite + " " + system)
    if "n_required" in cases:
        key = np.where(pd.to_numeric(cases.n_required, errors="coerce") == 1, key, "")
    if plain.any():
        first, last = pd.to_numeric(cases["first"], errors="coerce"), pd.to_numeric(cases["last"], errors="coerce")
        key = np.where(plain & ~((first <= -RECORD) & (last >= np.where(system.isin(SHORT), 60, RECORD))), "", key)
        if "source" in cases:
            key = np.where((system == "a25") & (cases.source.astype(str) != "spans"), "", key)
    return key


def places(value: np.ndarray, page: np.ndarray) -> np.ndarray:
    """minus the number of lines of the page with a larger value"""
    out = np.empty(len(value))
    for a, b in _runs(page):
        v = value[a:b]
        out[a:b] = -(v[None, :] > v[:, None]).sum(1)
    return out


def _runs(page: np.ndarray):
    first = np.flatnonzero(np.r_[True, page[1:] != page[:-1]])
    return zip(first, np.r_[first[1:], len(page)])


def fused(x: dict[str, dict[str, float]]) -> dict[str, float]:
    """Reciprocal ranks of the three rankers, 1 / (60 + place), as in Veyltrace; a ranker without two different scores abstains; programs that play the users get no place."""
    out: dict[str, float] = {}
    for m in RANKERS:
        s = {n: v for n, v in x[m].items() if n not in CLIENTS}
        if len(set(s.values())) >= 2:
            for place, n in enumerate(sorted(s, key=lambda n: (-s[n], n)), 1):
                out[n] = out.get(n, 0.0) + 1.0 / (60 + place)
    return out


def scores(raw: dict, case: np.ndarray, page: np.ndarray, source: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Nine facts, ln(1 + score) in hundredths, and the rankers as fixed methods: by value and by place on the page."""
    fact, fixed, none = np.zeros((len(page), 9)), {}, {w: {m: {} for m in RANKERS} for w in SPANS}                 # a page whose scores could not be computed: facts 0, no place
    for i, w in enumerate(SPANS):
        x = [raw.get(c, {}).get("entry", none)[w] for c in case]
        for m in (*RANKERS, "fusion"):
            f = [y[m] if m in y else fused(y) for y in x]                                        # a trimmed file brings the fusion with it, because it ranks all services
            v = np.array([f[p].get(s, -np.inf) for p, s in zip(page, source)])
            fixed[f"{m}, {w} s, value"], fixed[f"{m}, {w} s, first K"] = v, places(v, page)
            if m != "fusion":
                fact[:, 3 * i + RANKERS.index(m)] = np.round(100 * np.log1p(np.clip(v, 0, 1e6))) / 100 / SCORE_SCALE[3 * i + RANKERS.index(m)]
    return fact, fixed


def one_file(a: Alarms, key: str, raw: dict, wait: int) -> dict:
    ids = np.flatnonzero(key_of(a.cases) == key)
    q = first_alarm(a, ids, ENTRY[key.split()[-1]])
    if key in SHORT:
        read = q.time + wait <= pd.to_numeric(a.cases["last"]).to_numpy(float)[q.case]
        q = Questions(q.case[read], q.time[read], q.asked_by[read])
    asked, spoke = len(q.case), near(a, q, wait).spoke()
    if not spoke.any():
        return dict(n=0, incidents=len(ids), asked=asked)
    q = Questions(q.case[spoke], q.time[spoke], q.asked_by[spoke])
    t = near(a, q, wait)
    x, c, of_row = lines(t), a.cases.iloc[q.case], pairs(t)[0]
    value = {}
    for name, v in rules(t).items():
        if name != "everything":
            value[f"rule: {name}"] = np.full(len(x.question), -np.inf)
            np.maximum.at(value[f"rule: {name}"], of_row, v)
    value["rule: asking source first"] = 1e9 * (x.fact[:, 15] > 0) + value["rule: largest deviation first"]
    source, case = a.names[x.source].astype(str), (c["name"].astype(str) if "name" in c else c.index.astype(str)).to_numpy().astype(str)
    more, ranked = scores(raw, case, x.question, source)
    value |= {f"ranker: {k}": v for k, v in ranked.items()}
    return dict(fact=np.c_[x.fact, more], page=x.question, at_fault=x.cause, cause=louder(x.fact @ START18, x.question, x.cause), source=source, value=np.stack(list(value.values()), 1), methods=tuple(value),
                kind=(c.root.astype(str) + "|" + c.fault.astype(str)).to_numpy().astype(str), when=pd.to_numeric(c.start, errors="coerce").to_numpy(float) + q.time, case=case, n=len(q.case), incidents=len(ids), asked=asked, unscored=sum("entry" not in raw.get(c, {}) for c in case))


def load(files: dict[str, str], raw_files: list[str], wait: int = 60, least: int = 10) -> dict[str, System]:
    """files: alarm file -> sha256; raw_files: scores of the rankers at the second of the page. A system may lie in several files. least: kinds needed."""
    raw: dict = {}
    for f in raw_files:
        raw |= json.load(io.BytesIO(lzma.decompress(open(f, "rb").read())))
    parts: dict[str, list] = {}
    quiet: dict[str, list] = {}                                                               # files in which no cause speaks: only counted
    for path, sha in files.items():
        a = Alarms.load(path, sha)
        for key in sorted(set(key_of(a.cases)) - {""}):
            if key.split()[-1] in ENTRY:
                x = one_file(a, key, raw, wait)
                (parts if x["n"] else quiet).setdefault(key, []).append(x)
    out = {}
    for key, p in parts.items():
        off = np.cumsum([0] + [x["n"] for x in p])
        cat = lambda f: np.concatenate([x[f] for x in p])                                                                    # noqa: E731
        kinds, kind = np.unique(cat("kind"), return_inverse=True)
        if len(kinds) >= least:
            out[key] = System(key, cat("fact"), np.concatenate([x["page"] + o for x, o in zip(p, off)]), cat("at_fault"), cat("cause"), cat("source"), cat("value"), p[0]["methods"], kind, kinds, cat("when"), cat("case"),
                              dict(incidents=sum(x["incidents"] for x in p + quiet.get(key, [])), asked=sum(x["asked"] for x in p + quiet.get(key, [])), spoke=int(off[-1]), unscored=sum(x["unscored"] for x in p)))
    return out

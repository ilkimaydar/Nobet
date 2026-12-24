"""Alarm files -> one System per deployment: the lines near every question whose faulty service had spoken when the agent read."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from homelist.facts import lines
from homelist.home import Closed
from homelist.recordings import Alarms, Questions, first_alarm, near
from homelist.rivals import rules
from homelist.table import pairs

GATE = ("ts-ui-dashboard", "ts-gateway-service")
ENTRY = {"ob": ("frontend", "frontend-external"), "ss": ("front-end",), "tt": GATE, "ts": GATE, "hs": ("frontend",), "otel-demo": ("frontend-proxy", "frontend"),
         "a25": ("frontend",), "bank": ("IG01", "IG02"), "isp": ("os_021", "os_022"), "telecom": ("osb_001",), "market1": ("frontend",), "market2": ("frontend",)}
APPLICATION = {"ts": "tt", "a25": "ob", "market1": "ob", "market2": "ob"}                    # the same program recorded by other people
FRESH = ("a25", "bank", "isp", "telecom", "market1", "market2")
RECORD = 660                                                                                 # fresh systems: seconds of record needed before and after the fault
SPANS_ONLY = True                                                                            # a25: leave out the faults in hours without a file of spans


@dataclass(frozen=True)
class System:
    name: str
    fact: np.ndarray           # (lines, 18), scaled
    question: np.ndarray       # 0 .. n-1, sorted
    cause: np.ndarray
    source: np.ndarray         # name of the line's source
    rule: np.ndarray           # (lines, rules): value of the line under every fixed rule
    unit: np.ndarray           # per question: number of its kind, kinds sorted by name
    kinds: np.ndarray          # names, "service|type of fault"
    when: np.ndarray           # per question: clock time of the asking alarm, seconds
    case: np.ndarray           # name of the incident
    counts: dict               # incidents, asked, spoke, services seen
    rules: tuple               # names of the columns of `rule`

    @property
    def n(self) -> int:
        return len(self.unit)

    def closed(self, keep: np.ndarray, unit: np.ndarray | None = None) -> Closed:
        c = Closed(self.fact, self.question, self.cause, self.unit if unit is None else unit)
        return c.part(keep)


def key_of(cases: pd.DataFrame) -> np.ndarray:
    """re1 ob, inesc ss, ops ts, ... for the development sets, the plain name for the fresh ones; "" for incidents that are not used"""
    system, suite = cases.system.astype(str).str.replace("-out", "", regex=False), cases.suite.astype(str)
    fresh = system.isin(FRESH).to_numpy()
    key = np.where(fresh, system, suite + " " + system)
    if "n_required" in cases:
        key = np.where(pd.to_numeric(cases.n_required, errors="coerce") == 1, key, "")
    if fresh.any():
        first, last = pd.to_numeric(cases["first"], errors="coerce"), pd.to_numeric(cases["last"], errors="coerce")
        key = np.where(fresh & ~((first <= -RECORD) & (last >= RECORD)), "", key)
        if SPANS_ONLY and "source" in cases:
            key = np.where((system == "a25") & (cases.source.astype(str) != "spans"), "", key)
    return key


def one_file(a: Alarms, key: str, wait: int) -> dict:
    ids = np.flatnonzero(key_of(a.cases) == key)
    q = first_alarm(a, ids, ENTRY[key.split()[-1]])
    asked, spoke = len(q.case), near(a, q, wait).spoke()
    q = Questions(q.case[spoke], q.time[spoke], q.asked_by[spoke])
    t = near(a, q, wait)
    x, c, of_row = lines(t), a.cases.iloc[q.case], pairs(t)[0]
    value = np.full((len(x.question), len(rules(t))), -np.inf)
    for i, v in enumerate(rules(t).values()):
        np.maximum.at(value[:, i], of_row, v)
    name = c["name"].astype(str) if "name" in c else c.index.astype(str)
    return dict(fact=x.fact, question=x.question, cause=x.cause, source=a.names[x.source], rule=value, names=tuple(rules(t)), kind=(c.root.astype(str) + "|" + c.fault.astype(str)).to_numpy(),
                when=pd.to_numeric(c.start, errors="coerce").to_numpy(float) + q.time, case=np.asarray(name), n=len(q.case), incidents=len(ids), asked=asked)


def load(files: dict[str, str], wait: int = 60, least: int = 15) -> dict[str, System]:
    """files: path -> sha256. A system may lie in several files (halves). wait: seconds from the question to the reading."""
    parts: dict[str, list] = {}
    for path, sha in files.items():
        a = Alarms.load(path, sha)
        for key in sorted(set(key_of(a.cases)) - {""}):
            if key.split()[-1] in ENTRY:
                parts.setdefault(key, []).append(one_file(a, key, wait))
    out = {}
    for key, p in parts.items():
        if sum(x["asked"] for x in p) < least:
            continue
        off = np.cumsum([0] + [x["n"] for x in p])
        cat = lambda f: np.concatenate([x[f] for x in p])                                                                    # noqa: E731
        kinds, unit = np.unique(cat("kind"), return_inverse=True)
        out[key] = System(key, cat("fact"), np.concatenate([x["question"] + o for x, o in zip(p, off)]), cat("cause"), cat("source").astype(str), cat("rule"), unit, kinds, cat("when"), cat("case").astype(str),
                          dict(incidents=sum(x["incidents"] for x in p), asked=sum(x["asked"] for x in p), spoke=int(off[-1]), services=len(set(cat("source")))), p[0]["names"])
    return out



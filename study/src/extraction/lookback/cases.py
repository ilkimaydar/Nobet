"""From recorded incidents to questions: which alarm wakes the agent, and which alarms lie near it."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import io
import json
import lzma
import numpy as np
import pandas as pd
from .events import AFTER, NEVER
from .table import Table

KIND = {"cpu": 0, "mem": 1, "disk": 2, "diskio": 2, "socket": 3, "net": 3, "latency": 4, "latency-50": 4, "latency-90": 4, "error": 5, "workload": 6, "load": 6}
USER_FACING = (4, 5)                                                     # latency and errors
CLIENTS = ("loadgenerator", "load-generator", "locust")                  # programs that play the users are no services
ENTRY = {"ob": ("frontend", "frontend-external"), "ss": ("front-end",), "tt": ("ts-ui-dashboard", "ts-gateway-service"),
         "hs": ("frontend",), "otel-demo": ("frontend-proxy", "frontend"), "ts": ("ts-ui-dashboard", "ts-gateway-service")}


@dataclass(frozen=True)
class Alarms:
    """All alarms of all incidents, sorted by incident and time. Times are seconds after the fault began."""
    case: np.ndarray
    service: np.ndarray
    kind: np.ndarray
    at: np.ndarray            # (alarms, 4): second at which severity 0..3 was reached
    size: np.ndarray          # (alarms, len(AFTER)): largest deviation seen up to AFTER seconds later
    cases: pd.DataFrame       # one row per incident: system, root, fault, ...
    names: np.ndarray

    @classmethod
    def load(cls, path: str, sha256: str) -> "Alarms":
        b = open(path, "rb").read()
        if hashlib.sha256(b).hexdigest() != sha256:
            raise ValueError(f"{path} is not the file that the plan names")
        z = np.load(io.BytesIO(lzma.decompress(b)))
        cases, names, kinds = pd.read_csv(io.BytesIO(bytes(z["cases"])), keep_default_na=False), z["services"].astype(str), z["kinds"].astype(str)
        code = np.array([KIND.get(k, -1) for k in kinds])
        at = np.stack([z[f"s{i}"].astype(np.int64) for i in range(4)], 1)
        at = np.where(at == 32767, NEVER, at)
        size = np.stack([4.0 * 2.0 ** (z[f"d{a}"].astype(float) / 12) for a in AFTER], 1)
        case, service, kind = z["case"].astype(np.int64), z["service"].astype(np.int64), code[z["kind"]]
        keep = np.flatnonzero((kind >= 0) & ~np.isin(names[service], CLIENTS))
        keep = keep[np.lexsort((at[keep, 0], case[keep]))]
        return cls(case[keep], service[keep], kind[keep], at[keep], size[keep], cases, names)


@dataclass(frozen=True)
class Questions:
    case: np.ndarray          # incident of each question
    time: np.ndarray          # second after the fault at which the asking alarm was raised
    asked_by: np.ndarray      # service that raised it


def first_alarm(a: Alarms, cases: np.ndarray, entry: tuple[str, ...] | None, severity: int, until: int = 600) -> Questions:
    """For every incident the first latency or error alarm of the given severity after the fault began: of any service,
    or of the services where users enter. Incidents without such an alarm wake nobody."""
    t = a.at[:, severity]
    ask = np.isin(a.case, cases) & np.isin(a.kind, USER_FACING) & (t >= 0) & (t <= until)
    if entry is not None:
        ask &= np.isin(a.names[a.service], entry)
    r = np.flatnonzero(ask)
    r = r[np.lexsort((t[r], a.case[r]))]
    r = r[np.r_[True, a.case[r][1:] != a.case[r][:-1]]] if len(r) else r
    return Questions(a.case[r], t[r], a.service[r])


def near(a: Alarms, q: Questions, wait: int = 60, back: int = 600, mate: np.ndarray | None = None, shift: int = 0) -> Table:
    """The alarms raised from `back` seconds before to `wait` seconds after each question, as known when the agent reads,
    `wait` seconds after the question. mate: a second incident of the same system is laid on top, its alarms after its own
    fault, which begins `shift` seconds after the first one."""
    root = a.cases["root"].to_numpy().astype(str)
    rows, owner, second = [], [], []
    for i, (c, t) in enumerate(zip(q.case, q.time)):
        for j, (d, s) in enumerate(((c, 0),) if mate is None else ((c, 0), (mate[i], shift))):
            k = np.arange(*np.searchsorted(a.case, [d, d + 1]))
            on = a.at[k, 0]
            k = k[(on + s <= t + wait) & (on + s >= t - back) & ((j == 0) | (on >= 0))]
            rows.append(k); owner.append(np.full(len(k), i)); second.append(np.full(len(k), j))
    k, o, j = np.concatenate(rows), np.concatenate(owner), np.concatenate(second)
    at = np.where(a.at[k] == NEVER, NEVER, a.at[k] + np.where(j == 1, shift, 0)[:, None])
    now = q.time[o] + wait
    size = a.size[k, np.searchsorted(AFTER, now - at[:, 0], side="right") - 1]
    bad = np.array([n in r.split("|") for n, r in zip(a.names[a.service[k]], root[q.case[o]])], dtype=bool)
    return Table(o, a.kind[k], (at <= now[:, None]).sum(1) - 1, (q.time[o] - at[:, 0]).astype(float), a.service[k], size, bad & (at[:, 0] >= 0) & (j == 0), q.asked_by)


def info(path: str) -> dict:
    return json.load(open(path))

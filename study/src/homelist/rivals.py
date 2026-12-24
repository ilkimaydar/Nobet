"""Rules in use today and simple rivals. Each gives every alarm a score; the bar is then set in the same way as ours."""
from __future__ import annotations
import numpy as np
from .table import Table, order_in

FAR = 1e6


def rules(t: Table) -> dict[str, np.ndarray]:
    """Nothing is learned but the bar."""
    past, gap, sev, size = np.maximum(t.age, 0.0), np.abs(t.age), t.severity.astype(float), np.log(np.maximum(t.size, 1e-9))
    out = {"look-back window": -past, "window around the question": -gap, "most severe first": sev * FAR - gap, "largest deviation first": size * FAR - gap,
           "largest deviation first, capped at 100": np.minimum(size, np.log(100.0)) * FAR - gap, "everything": np.zeros(len(t))}
    out |= {f"severity {s} or more, look-back": np.where(sev >= s, -past, -FAR - past) for s in (1, 2, 3)}
    out |= {f"importance x recency, half-life {h} s": (1.0 + sev) * 0.5 ** (gap / h) for h in (15, 30, 60, 120, 300)}
    return out | {f"first K services by {k}": v for k, v in first_k(t).items()}


def first_k(t: Table) -> dict[str, np.ndarray]:
    """Rank the services, hand over the first K, K set on closed incidents: score = minus the rank of the service."""
    key = t.question.astype(np.int64) * (int(t.source.max(initial=0)) + 1) + t.source
    pair, inv = np.unique(key, return_inverse=True)
    q, m = pair // (int(t.source.max(initial=0)) + 1), len(pair)
    top, near, first = np.full(m, -np.inf), np.full(m, np.inf), np.full(m, -np.inf)
    np.maximum.at(top, inv, t.size); np.minimum.at(near, inv, np.abs(t.age))
    np.maximum.at(first, inv, np.where(t.severity >= 2, t.age, -np.inf))
    many = np.bincount(inv, minlength=m).astype(float)
    ranks = {"largest deviation": order_in(q, near, -top), "number of alarms": order_in(q, -top, -many), "earliest severe alarm": order_in(q, -top, -first)}
    return {k: -(v[inv] + 1.0) - 1e-7 * np.abs(t.age) for k, v in ranks.items()}


def percentile(t: Table, unit: np.ndarray, by_severity: bool = False) -> np.ndarray:
    """A look-back period per kind of alarm: the q-th percentile of the delays at which the faulty service raised this kind,
    one common q for all kinds, set by the bar. Score = minus the share of these delays that are shorter. Delays of the
    row's own unit are left out. Alarms that came after the question are always inside, kinds never seen as cause never."""
    cls = t.kind * 4 + t.severity if by_severity else t.kind
    rows = np.flatnonzero(t.cause)
    best = rows[order_in(t.question[rows], np.abs(t.age[rows]), -t.severity[rows]) == 0]         # strongest alarm of the faulty service
    u, out = unit[t.question], np.full(len(t), -2.0)
    for c in np.unique(cls):
        r, b = np.flatnonzero(cls == c), best[cls[best] == c]
        if not len(b):
            continue
        shorter = (t.age[b][None, :] < t.age[r][:, None]) & (u[b][None, :] != u[r][:, None])
        n = (u[b][None, :] != u[r][:, None]).sum(1)
        out[r] = np.where(n > 0, -shorter.sum(1) / np.maximum(n, 1), -2.0)
        out[r] = np.where((t.age[r] <= 0) & (n > 0), 0.0, out[r])
    return out - 1e-7 * np.abs(t.age)

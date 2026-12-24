"""What is known about a source (service or machine) without reading a text: the facts of its line on the reading list."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .recordings import SIGNALS
from .table import Table, one_per_service, order_in, pairs

CAP = 100.0                                                                            # deviations above 100 standard deviations count alike
# name: (spread over all lines of the twelve development systems, value of one unit before anything is learned)
FACTS = {"processor": (0.993, 1.0), "memory": (0.394, 1.0), "disk": (0.686, 1.0), "sockets": (1.416, 1.0), "latency": (1.385, 1.0), "errors": (0.790, 1.0),
         "load up": (0.891, 0.0), "load down": (0.490, 1.0), "stopped": (0.611, 1.0),
         "nearest alarm": (0.344, 0.0), "strongest alarm, 60 s": (0.363, 0.0), "strongest alarm, 240 s": (0.295, 0.0), "age of the first alarm": (1.774, 0.0),
         "first alarm older than 120 s": (0.382, 0.0), "order of the first alarm": (0.215, 0.0), "asked": (0.204, 0.0), "signals": (1.078, 0.0), "number of alarms": (0.564, 0.0)}
SCALE = np.array([v[0] for v in FACTS.values()])
START = np.array([v[0] * v[1] for v in FACTS.values()])                                 # the points start as the sum of the strengths, load up aside
PULL = 3.0


@dataclass(frozen=True)
class Lines:
    """One row per question and source: the line that the source would put on the list, and its facts."""
    question: np.ndarray
    source: np.ndarray
    row: np.ndarray            # row of the table: the strongest alarm of the source (largest deviation, then nearest)
    fact: np.ndarray           # (rows, len(FACTS)), divided by SCALE
    cause: np.ndarray          # is it the faulty source, with an alarm raised after the fault?
    n: int


def lines(t: Table) -> Lines:
    of_row, q, s = pairs(t)
    m, k, gap = len(q), len(SIGNALS), np.abs(t.age)
    size = np.minimum(t.size, CAP)
    strength = np.zeros((m, k))                                                        # 1 at 4 standard deviations, 4 at 100 and more, 0 without an alarm
    np.maximum.at(strength, (of_row, t.kind), 1.0 + 3.0 * np.log(size / 4.0) / np.log(CAP / 4.0))
    row = one_per_service(t, t.size)
    nearest, first = np.full(m, np.inf), np.full(m, -np.inf)
    np.minimum.at(nearest, of_row, gap)
    np.maximum.at(first, of_row, t.age)
    best = gap[row]
    rest = [np.exp(-nearest / 60), np.exp(-best / 60), np.exp(-best / 240), np.clip(first, -60, 600) / 100, first > 120, 1.0 / (order_in(q, -first) + 1),
            s == t.asked_by[q], (strength > 0).sum(1), np.log1p(np.bincount(of_row, minlength=m))]
    cause = np.zeros(m, dtype=bool)
    np.logical_or.at(cause, of_row, t.cause.astype(bool))
    return Lines(q, s, row, np.concatenate([strength, np.stack(rest, 1).astype(float)], 1) / SCALE, cause, t.n)

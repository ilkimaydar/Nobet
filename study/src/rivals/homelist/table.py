"""The alarms near each question, one row per (question, alarm). Everything here is known without reading an alarm's text,
except `cause`, which is filled in when the incident is closed."""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np

ROWS = ("question", "kind", "severity", "age", "source", "size", "cause")


@dataclass(frozen=True)
class Table:
    """question  0 .. n-1, sorted
    kind      kind of signal, 0 .. n_kinds-1
    severity  0 .. 3, as reached when the agent reads
    age       time of the question minus time of the alarm, in seconds; negative if raised after the question
    source    service that raised the alarm
    size      deviation as known when the agent reads
    cause     True for the alarms of the faulty service
    asked_by  service whose alarm is the question, one per question
    """
    question: np.ndarray
    kind: np.ndarray
    severity: np.ndarray
    age: np.ndarray
    source: np.ndarray
    size: np.ndarray
    cause: np.ndarray
    asked_by: np.ndarray
    n_kinds: int = 7

    def __post_init__(self) -> None:
        m = len(self.question)
        for f in ROWS:
            if len(getattr(self, f)) != m:
                raise ValueError(f"column {f} has {len(getattr(self, f))} rows, expected {m}")
        if m and (np.any(np.diff(self.question) < 0) or self.question[0] < 0 or self.question[-1] >= self.n):
            raise ValueError("question must be sorted and lie in 0 .. n-1")

    @property
    def n(self) -> int:
        return len(self.asked_by)

    def __len__(self) -> int:
        return len(self.question)

    def rows(self, keep: np.ndarray) -> "Table":
        """Some rows, all questions."""
        return replace(self, **{f: getattr(self, f)[keep] for f in ROWS})

    def take(self, questions: np.ndarray) -> "Table":
        """The rows of the given questions, renumbered in the given order."""
        questions = np.asarray(questions, dtype=np.int64)
        lo, hi = np.searchsorted(self.question, questions), np.searchsorted(self.question, questions, side="right")
        r = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if len(questions) else np.zeros(0, dtype=np.int64)
        cols = {f: getattr(self, f)[r] for f in ROWS} | {"question": np.repeat(np.arange(len(questions)), hi - lo)}
        return replace(self, asked_by=self.asked_by[questions], **cols)

    def spoke(self) -> np.ndarray:
        """For every question: had the faulty service raised any alarm when the agent read?"""
        out = np.zeros(self.n, dtype=bool)
        out[self.question[self.cause.astype(bool)]] = True
        return out


def order_in(group: np.ndarray, *keys: np.ndarray) -> np.ndarray:
    """0 for the best row of its group, 1 for the next, ...; keys from the least to the most important, small is good."""
    o = np.lexsort((*keys, group))
    g = group[o]
    start = np.r_[True, g[1:] != g[:-1]] if len(g) else np.zeros(0, dtype=bool)
    out = np.empty(len(o), dtype=np.int64)
    out[o] = np.arange(len(o)) - np.maximum.accumulate(np.where(start, np.arange(len(o)), 0))
    return out


def pairs(t: Table) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every (question, service) that has an alarm: number of the pair for each row; question and service of each pair."""
    m = int(t.source.max(initial=0)) + 1
    key, of_row = np.unique(t.question.astype(np.int64) * m + t.source, return_inverse=True)
    return of_row, key // m, key % m


def one_per_service(t: Table, score: np.ndarray) -> np.ndarray:
    """Rows that are left if every service hands in only its best alarm (equal score: the nearer one), in the order of pairs()."""
    of_row, _, _ = pairs(t)
    r = np.flatnonzero(order_in(of_row, np.abs(t.age), -score) == 0)
    return r[np.argsort(of_row[r])]

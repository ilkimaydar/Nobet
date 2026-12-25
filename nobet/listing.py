"""The reading list for people who have alarms and no tables: a page is a set of alarms, an incident is a page with a known cause."""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from .alarms import LEVELS
from .facts import FACTS, PULL, START, lines
from .points import Units
from .reading import chances, expected_length, known_values, least, on_list
from .recordings import SIGNALS
from .table import Table


@dataclass(frozen=True)
class Alarm:
    service: str
    signal: str                          # one of SIGNALS: processor, memory, disk, sockets, latency, errors, load up, load down, stopped
    age: float                           # seconds between the alarm and the page; negative if it was raised after the page
    size: float                          # largest deviation seen so far, in robust standard deviations (4 or more)

    def __post_init__(self):
        if self.signal not in SIGNALS:
            raise ValueError(f"unknown signal {self.signal!r}; choose one of: {', '.join(SIGNALS)}")
        if not (np.isfinite(self.size) and self.size > 0):
            raise ValueError(f"size = {self.size}: a positive number of robust standard deviations is needed")
        if not np.isfinite(self.age):
            raise ValueError(f"age = {self.age}: the seconds between the alarm and the page are needed")


@dataclass(frozen=True)
class Page:
    """What lies on the table when the agent begins to read: who raised the page, and all alarms near it. extra: further numbers per service, for example
    ln(1 + score) of a root-cause ranker; every page must have the same number of them."""
    asked_by: str
    alarms: Sequence[Alarm]
    extra: Mapping[str, Sequence[float]] = field(default_factory=dict)

    def lines(self) -> tuple[list[str], np.ndarray]:
        """services with an alarm, and the facts of each (18 of the alarms, then the extra ones)"""
        names = sorted({a.service for a in self.alarms} | {self.asked_by})
        at = {n: i for i, n in enumerate(names)}
        size = np.array([a.size for a in self.alarms], float)
        t = Table(np.zeros(len(self.alarms), np.int64), np.array([SIGNALS.index(a.signal) for a in self.alarms], np.int64), np.searchsorted(np.array(LEVELS), size, side="right") - 1, np.array([a.age for a in self.alarms], float),
                  np.array([at[a.service] for a in self.alarms], np.int64), size, np.zeros(len(self.alarms), bool), np.array([at[self.asked_by]]), len(SIGNALS))
        x = lines(t)
        who = [names[i] for i in x.source]
        n = max((len(v) for v in self.extra.values()), default=0)
        more = np.array([list(self.extra.get(w, [0.0] * n)) for w in who], float).reshape(len(who), n)
        return who, np.concatenate([x.fact, more], 1)


@dataclass(frozen=True)
class Incident:
    page: Page
    cause: str                           # the faulty service
    kind: str = ""                       # what broke, for example "cpu"; service and kind together are the kind of incident


@dataclass(frozen=True)
class Line:
    service: str
    chance: float                        # up to which miss rate this service is read
    read: bool


class ReadingList:
    """alpha: miss rate that you accept for a new kind of incident. The faulty service of the next kind is left off the list with at most this probability, if the kinds
    could as well have come in another order and the service has raised an alarm. pull: how strongly the weights are held at their start (3 in our experiments)."""

    def __init__(self, alpha: float = 0.1, pull: float = PULL):
        if not 0 < alpha < 1:
            raise ValueError(f"alpha = {alpha}: the share of new kinds that may be missed, a number between 0 and 1; write 10 percent as 0.10")
        self.alpha, self.pull = alpha, pull
        self.closed: dict[tuple[str, str], tuple[list[str], np.ndarray, int]] = {}

    def close(self, incident: Incident) -> bool:
        """Adds a closed incident. The first one of every kind counts; False if the kind is known or its cause raised no alarm."""
        if not isinstance(incident, Incident):
            raise TypeError("close takes an Incident(page, cause, kind)")
        if not incident.page.alarms:
            return False
        who, fact = incident.page.lines()
        key = (incident.cause, incident.kind)
        if key in self.closed or incident.cause not in who:
            return False
        self.closed[key] = (who, fact, who.index(incident.cause))
        return True

    @property
    def needed(self) -> int:
        """closed kinds before anything can be left off"""
        return least(self.alpha)

    def units(self) -> Units:
        size = [len(w) for w, _, _ in self.closed.values()]
        d = next(iter(self.closed.values()))[1].shape[1] if size else len(FACTS)
        return Units(np.concatenate([f for _, f, _ in self.closed.values()]) if size else np.zeros((0, d)), np.repeat(np.arange(len(size)), size), np.concatenate([np.arange(len(w)) == c for w, _, c in self.closed.values()]) if size else np.zeros(0, bool))

    def read(self, page: Page) -> list[Line]:
        """All services of the page, the likeliest cause first; those with read=True are on the list"""
        if not isinstance(page, Page):
            raise TypeError("read takes a Page(asked_by, alarms)")
        if not page.alarms:
            raise ValueError("the page holds no alarm, so there is nothing to rank")
        who, fact = page.lines()
        start = np.r_[START, np.zeros(fact.shape[1] - len(START))]
        c = chances(self.units(), start, self.pull, fact)
        on = on_list(c, self.alpha)
        return [Line(who[i], float(c[i]), bool(on[i])) for i in np.argsort(-c, kind="stable")]

    def outlook(self, kinds: int | Sequence[int]) -> np.ndarray:
        """lines per page to expect with so many closed kinds, judged from the closed pages alone"""
        u = self.units()
        start = np.r_[START, np.zeros(u.fact.shape[1] - len(START))]
        return expected_length(known_values(u, start, self.pull), u, self.alpha, kinds)


def example() -> list[Incident]:
    """86 pages of the shop Online Boutique with injected faults, from the public data set RCAEval (RE1, MIT licence); alarms made by the rule in alarms.py"""
    pages: dict[str, tuple[str, str, str, list[Alarm]]] = {}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "online_boutique.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            pages.setdefault(r["page"], (r["asked_by"], r["cause"], r["kind"], []))[3].append(Alarm(r["service"], r["signal"], float(r["age"]), float(r["size"])))
    return [Incident(Page(a, al), c, k) for a, c, k, al in pages.values()]

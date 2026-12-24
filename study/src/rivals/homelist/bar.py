"""The bar: the lowest score that still gets on the list. It is set on closed incidents. The same rule serves every method."""
from __future__ import annotations
from typing import Sequence
import numpy as np

TIE = 1e-9                                                       # equal scores must be read; sums of floats differ in the last digits


def bar(score: np.ndarray, unit: np.ndarray, alpha: float) -> float:
    """Highest bar at which the next unit loses, on average, at most the share alpha.

    score: score that the faulty service reached in each closed incident, -inf if it had raised no alarm. unit: incidents
    with the same number count together as one (all incidents of one kind), each with weight 1 / (their number). With one
    incident per unit this is the k-th smallest score, k = floor(alpha (n + 1)). A history that is too short for the promise,
    or silent too often, gives -inf: read all."""
    score = np.asarray(score, dtype=float)
    _, u, m = np.unique(np.asarray(unit), return_inverse=True, return_counts=True)
    n = len(m)
    if n == 0:
        return -np.inf
    o = np.argsort(score, kind="stable")
    s, below = score[o], np.r_[0.0, np.cumsum(1.0 / m[u][o])]
    v = np.unique(s)
    ok = below[np.searchsorted(s, v)] + 1.0 <= alpha * (n + 1) + 1e-9
    return float(v[ok].max()) if ok.any() else -np.inf


def on_list(score: np.ndarray, cut: np.ndarray | float) -> np.ndarray:
    return score >= cut - TIE


def bars_left_out(score: np.ndarray, unit: np.ndarray, alpha: float) -> np.ndarray:
    """For every incident the bar that the other units give."""
    score, unit = np.asarray(score, dtype=float), np.asarray(unit)
    out = np.empty(len(score))
    for u in np.unique(unit):
        out[unit == u] = bar(score[unit != u], unit[unit != u], alpha)
    return out


class LateBar:
    """Long-run control without any assumption on the incidents, with causes that become known late.

    The working level moves by step * (alpha - missed) whenever an incident is closed. At a level of 0 or less everything is
    read, at 1 or more nothing; in between the bar comes from the recent scores."""

    def __init__(self, scores: Sequence[float], alpha: float, step: float = 0.02, memory: int = 300):
        self.recent = [float(x) for x in scores][-memory:]
        self.alpha, self.step, self.memory, self.level = alpha, step, memory, alpha

    def now(self) -> float:
        if self.level <= 0:
            return -np.inf
        if self.level >= 1:
            return np.inf
        return bar(np.array(self.recent), np.arange(len(self.recent)), self.level)

    def close(self, score: float, missed: bool) -> None:
        self.level += self.step * (self.alpha - float(missed))
        self.recent = (self.recent + [float(score)])[-self.memory:]

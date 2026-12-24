"""How many lines are read at a given promise, and how often the faulty service is among them."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .price import bar, bars_left_out
from .table import Table, one_per_service


def reached(t: Table, score: np.ndarray) -> np.ndarray:
    """Best score of the faulty service for every question, -inf where it is silent."""
    out = np.full(t.n, -np.inf)
    r = t.cause.astype(bool)
    np.maximum.at(out, t.question[r], score[r])
    return out


def read(t: Table, score: np.ndarray, cut: np.ndarray) -> pd.DataFrame:
    """Every question answered with its own bar: lines (one per service at most), alarms without that limit, caught or not."""
    r = one_per_service(t, score)
    lines = np.bincount(t.question[r], weights=score[r] >= cut[t.question[r]], minlength=t.n)
    alarms = np.bincount(t.question, weights=score >= cut[t.question], minlength=t.n)
    best = reached(t, score)
    ahead = np.bincount(t.question[r], weights=score[r] > best[t.question[r]], minlength=t.n)
    ties = np.bincount(t.question[r], weights=score[r] == best[t.question[r]], minlength=t.n)
    return pd.DataFrame(dict(question=np.arange(t.n), spoke=t.spoke(), caught=best >= cut, lines=lines, alarms=alarms, rank=ahead + (ties + 1) / 2, bar=cut))


def left_out(t: Table, score: np.ndarray, unit: np.ndarray, alpha: float) -> pd.DataFrame:
    """Every unit is once the new one, the bar comes from the others. Shows the length of the lists at equal promise.
    It cannot show that the promise holds: with this protocol it holds for any numbers."""
    s, best = t.spoke(), reached(t, score)
    cut = np.full(t.n, np.nan)
    cut[s] = bars_left_out(best[s], unit[s], alpha)
    return read(t, score, cut)[s].reset_index(drop=True)


def in_time(t: Table, score: np.ndarray, when: np.ndarray, unit: np.ndarray, alpha: float, closed_after: float = 0.0) -> pd.DataFrame:
    """Every question is answered with the bar of the incidents that were closed before it was asked."""
    s, best, cut = t.spoke(), reached(t, score), np.full(t.n, np.nan)
    for i in np.flatnonzero(s):
        old = s & (when + closed_after < when[i])
        cut[i] = bar(best[old], unit[old], alpha)
    return read(t, score, cut)[s].reset_index(drop=True)


def groups_out(t: Table, score: np.ndarray, group: np.ndarray, unit: np.ndarray, alpha: float) -> pd.DataFrame:
    """The bar for a question comes only from incidents of other groups (another type of fault, another service)."""
    s, best, cut = t.spoke(), reached(t, score), np.full(t.n, np.nan)
    for g in np.unique(group[s]):
        old = s & (group != g)
        cut[s & (group == g)] = bar(best[old], unit[old], alpha)
    return read(t, score, cut)[s].reset_index(drop=True)


def interval(values: np.ndarray, cluster: np.ndarray, against: np.ndarray | None = None, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 percent bootstrap interval of a mean, or of the ratio of two means, drawing whole clusters."""
    ids, inv = np.unique(cluster, return_inverse=True)
    n = np.bincount(inv).astype(float)
    a = np.bincount(inv, weights=values)
    b = n if against is None else np.bincount(inv, weights=against)
    pick = np.random.default_rng(seed).integers(0, len(ids), size=(draws, len(ids)))
    v = a[pick].sum(1) / b[pick].sum(1)
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))

"""Points of a line: the weighted sum of its facts. Among the lines of a page the cause has the share exp(points) / sum of exp(points)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

TIE = 1e-9                                                       # equal shares must count as equal; sums of floats differ in the last digits


@dataclass(frozen=True)
class Units:
    """Pages with a known cause, one unit each: lines sorted by page, exactly one line of every page is the cause."""
    fact: np.ndarray           # (lines, facts), in units of the fixed scales
    page: np.ndarray           # 0 .. n-1, sorted
    cause: np.ndarray          # bool, one per page

    def __post_init__(self) -> None:
        if len(self.page) and (np.any(np.diff(self.page) < 0) or np.any(np.bincount(self.page[self.cause], minlength=self.n) != 1)):
            raise ValueError("pages must be sorted, and every page needs exactly one cause")

    @property
    def n(self) -> int:
        return int(self.page[-1]) + 1 if len(self.page) else 0

    def take(self, pages: np.ndarray) -> "Units":
        r = np.isin(self.page, pages)
        return Units(self.fact[r], np.searchsorted(np.sort(pages), self.page[r]), self.cause[r])

    def plus(self, fact: np.ndarray, s: int) -> "Units":
        """One more unit: a page of which line s is supposed to be the cause."""
        return Units(np.r_[self.fact, fact], np.r_[self.page, np.full(len(fact), self.n)], np.r_[self.cause, np.arange(len(fact)) == s])


def louder(points_at_start: np.ndarray, page: np.ndarray, cause: np.ndarray) -> np.ndarray:
    """If a fault lies at two places, the unit's cause is the one with more points before anything is learned; equal ones: the first line."""
    order = np.lexsort((np.arange(len(page)), -np.where(cause, points_at_start, -np.inf), page))
    out = np.zeros(len(page), dtype=bool)
    out[order[np.r_[True, page[order][1:] != page[order][:-1]]]] = True
    return out & cause


def share(points: np.ndarray, page: np.ndarray, first: np.ndarray) -> np.ndarray:
    e = np.exp(points - np.maximum.reduceat(points, first)[page])
    return e / np.add.reduceat(e, first)[page]


def learn(u: Units, start: np.ndarray, pull: float, guess: np.ndarray | None = None) -> np.ndarray:
    """Weights that minimise  - sum over the pages of log(share of the cause) + pull / 2 * |weights - start|^2. One minimum, found by Newton's method."""
    first, x, page = np.flatnonzero(np.r_[True, u.page[1:] != u.page[:-1]]), u.fact, u.page
    target = x[u.cause].sum(0)

    def loss(v: np.ndarray) -> float:
        p = x @ v
        top = np.maximum.reduceat(p, first)
        return float((np.log(np.add.reduceat(np.exp(p - top[page]), first)) + top).sum() - target @ v + 0.5 * pull * ((v - start) ** 2).sum())

    v = (start if guess is None else guess).copy()
    now = loss(v)
    for _ in range(50):
        p = share(x @ v, page, first)
        px = p[:, None] * x
        mean = np.add.reduceat(px, first)
        slope = mean.sum(0) - target + pull * (v - start)
        step, size = np.linalg.solve(px.T @ x - mean.T @ mean + pull * np.eye(len(v)), slope), 1.0
        while loss(v - size * step) > now + 1e-10 and size > 1e-3:
            size /= 2
        v = v - size * step
        now = loss(v)
        if slope @ step < 1e-10:
            break
    return v


def without_itself(u: Units, v: np.ndarray, pull: float) -> np.ndarray:
    """Share of every line under the weights that do not know its own page: one Newton step from v, the weights of all pages. The step is the same for every page."""
    first, x, page = np.flatnonzero(np.r_[True, u.page[1:] != u.page[:-1]]), u.fact, u.page
    p = share(x @ v, page, first)
    mean = np.add.reduceat(p[:, None] * x, first)
    slope = mean - x[u.cause]
    r, stop = np.sqrt(p)[:, None] * x, np.r_[first[1:], len(page)]
    bend = np.stack([r[a:b].T @ r[a:b] - np.outer(m, m) for a, b, m in zip(first, stop, mean)])
    w = v + np.linalg.solve(bend.sum(0) + pull * np.eye(len(v)) - bend, slope[:, :, None])[:, :, 0]
    return share(np.einsum("ij,ij->i", x, w[page]), page, first)

"""The reading list of a new page, from few closed incidents, with a promise.

Suppose that line s of the new page is the cause. Then the closed kinds, each with its first incident, and the new page are n + 1 units that nobody can tell
apart. The points are learned once from all of them, and every unit is judged by weights that do not know it. The line is read if
    (number of the n + 1 units whose cause has no larger share than s, the new page counted) / (n + 1)  >  alpha.
For the true cause this number is equally likely to be the lowest, the second lowest, ... of n + 1 numbers, so the cause of the next page is left off the list
with probability at most alpha, whatever the facts are worth."""
from __future__ import annotations
from typing import Iterable
import numpy as np
from .points import TIE, Units, learn, without_itself


def chances(u: Units, start: np.ndarray, pull: float, fact: np.ndarray) -> np.ndarray:
    """Up to which alpha every line of a new page is read; fact: the lines of the page. No closed kind: everything is read.
    The same numbers as `chances_slow`, computed for all lines of the page at once."""
    if u.n == 0:
        return np.ones(len(fact))
    n, m, d = u.n, len(fact), fact.shape[1]
    size = np.r_[np.bincount(u.page), m]
    x, there = np.zeros((n + 1, size.max(), d)), np.arange(size.max()) < size[:, None]        # (units, lines, facts), short pages filled up
    x[there] = np.r_[u.fact, fact]
    target, guess = u.fact[u.cause], learn(u, start, pull)

    def shares(points: np.ndarray) -> np.ndarray:
        points = np.where(there[:, :, None], points, -np.inf)
        e = np.exp(points - points.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def bends(p: np.ndarray, mean: np.ndarray) -> np.ndarray:
        """second derivatives of every unit's term; p: (units, lines), mean: (units, facts)"""
        r = x * np.sqrt(p)[:, :, None]
        return r.transpose(0, 2, 1) @ r - mean[:, :, None] * mean[:, None, :]

    # one common fit per supposed cause: Newton steps with the bend at the guess, which only the new page's own cause moves away from
    v, xt = np.repeat(guess[None], m, 0), x.transpose(0, 2, 1)
    p0 = shares((x @ guess)[:, :, None])
    bend = np.linalg.inv(bends(p0[:, :, 0], (xt @ p0)[:, :, 0]).sum(0) + pull * np.eye(d))
    for _ in range(60):
        slope = (xt @ shares(x @ v.T)).sum(0).T - target.sum(0) - fact + pull * (v - start)
        step = slope @ bend
        v = v - step
        if np.abs((slope * step).sum(1)).max() < 1e-20:
            break
    else:
        v = np.array([learn(u.plus(fact, s), start, pull, guess) for s in range(m)])
    p, out = shares(x @ v.T), np.empty(m)
    means, slope = (xt @ p).transpose(2, 0, 1), np.empty((n + 1, d))
    cause = np.concatenate([target, np.zeros((1, d))])
    at = np.r_[np.flatnonzero(u.cause) - np.r_[0, np.cumsum(size[:-1])[:-1]], 0]
    for s in range(m):
        cause[-1], at[-1] = fact[s], s
        b = bends(p[:, :, s], means[s])
        slope[:] = means[s] - cause
        w = v[s] + np.linalg.solve(b.sum(0) + pull * np.eye(d) - b, slope[:, :, None])[:, :, 0]
        reached = shares(np.einsum("kld,kd->kl", x, w)[:, :, None])[np.arange(n + 1), at, 0]
        out[s] = (reached <= reached[-1] + TIE).sum() / (n + 1)
    return out


def chances_slow(u: Units, start: np.ndarray, pull: float, fact: np.ndarray) -> np.ndarray:
    """The rule word for word."""
    guess, out = learn(u, start, pull) if u.n else start, np.empty(len(fact))
    for s in range(len(fact)):
        a = u.plus(fact, s)
        reached = without_itself(a, learn(a, start, pull, guess), pull)[a.cause]
        out[s] = (reached <= reached[-1] + TIE).sum() / (u.n + 1)
    return out


def chances_fixed(reached: np.ndarray, value: np.ndarray) -> np.ndarray:
    """The same for a rule whose values are fixed beforehand. reached: value of the cause of every closed unit; value: of the lines of the new page."""
    return (1.0 + (np.asarray(reached)[None, :] <= np.asarray(value)[:, None] + TIE).sum(1)) / (len(reached) + 1)


def on_list(chance: np.ndarray, alpha: float) -> np.ndarray:
    return chance > alpha + TIE


def least(alpha: float) -> int:
    """Smallest number of closed kinds with which anything can be left off."""
    return int(np.ceil(1 / alpha - 1 - 1e-9))


def known_values(u: Units, start: np.ndarray, pull: float) -> np.ndarray:
    """Share of every closed line under the weights that do not know its page: what the operator can look at before he uses a list."""
    return without_itself(u, learn(u, start, pull), pull)


def expected_length(value: np.ndarray, u: Units, alpha: float, kinds: int | Iterable[int]) -> np.ndarray:
    """Mean number of lines per page to expect with so many closed kinds. The bar is the a-th smallest value of the causes, a = floor(alpha (kinds + 1)); its place among
    all causes has the Beta(a, kinds + 1 - a) distribution. The length at the place r / (n + 1) is read off the closed pages, r = 1 .. n; below the first one the whole page counts."""
    from scipy.stats import beta
    n, grid = u.n, (np.arange(400) + 0.5) / 400
    reached = np.sort(value[u.cause])
    length = np.array([(value >= t - TIE).sum() / n for t in reached])
    place, lines, out = np.r_[0.0, np.arange(1, n + 1) / (n + 1), 1.0], np.r_[len(value) / n, length, length[-1]], []
    for k in np.atleast_1d(kinds):
        a = int(np.floor(alpha * (k + 1) + TIE))
        out.append(np.interp(beta.ppf(grid, a, k + 1 - a), place, lines).mean() if a >= 1 else len(value) / n)
    return np.array(out)


def hidden(value: np.ndarray, u: Units) -> np.ndarray:
    """For every closed unit: do more than half of the innocent lines of its page have a larger value than the cause (equal ones count half)?"""
    top = value[u.cause][u.page]
    above = np.where(np.isclose(value, top, rtol=0, atol=TIE), 0.5, (value > top).astype(float)) * ~u.cause
    return np.bincount(u.page, weights=above) / np.maximum(np.bincount(u.page, weights=~u.cause), 1) > 0.5

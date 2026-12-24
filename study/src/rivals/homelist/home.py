"""Learning at home: points and list from the same few closed incidents, with a promise.

The points are the weighted sum of a line's facts. Among the lines near one question the faulty service's line is chosen with the
chance exp(points) / sum of exp(points), its share. The weights start at fixed values and are pulled back to them; closed
incidents move them, every kind of incident with the same say.

The list. For every closed kind j the weights are learned once without kind j. The incidents of kind j get the shares that their
faulty services reach under these weights. A line of a new question is compared with them by the largest share that any of the
learned weights gives it, and it is read if
    1 + sum over the closed kinds of (part of the kind's incidents with a share not larger)  >  alpha (closed kinds + 1).
If the closed kinds and the next one are exchangeable, the faulty service of the next incident is left out with probability at
most alpha, whatever the facts are worth and however the weights are learned, as long as they are learned in the same way for every j."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

TIE = 1e-9                                                       # equal shares must count as equal; sums of floats differ in the last digits


@dataclass(frozen=True)
class Closed:
    """Lines near the questions of closed incidents. Every question holds the line of its faulty service, or of both if the
    fault lies between two services."""
    fact: np.ndarray           # (lines, facts), in units of the fixed scales
    question: np.ndarray       # 0 .. n-1, sorted
    cause: np.ndarray          # is it a line of the faulty service? at least one per question
    unit: np.ndarray           # per question: the kind of incident

    def __post_init__(self) -> None:
        if np.any(np.bincount(self.question[self.cause], minlength=len(self.unit)) < 1):
            raise ValueError("every closed question needs the line of its faulty service")

    def part(self, keep: np.ndarray) -> "Closed":
        r, number = keep[self.question], np.cumsum(keep) - 1
        return Closed(self.fact[r], number[self.question[r]], self.cause[r], self.unit[keep])


def _begin(question: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First line of every question, and for every line the running number of its question."""
    new = np.r_[True, question[1:] != question[:-1]]
    return np.flatnonzero(new), np.cumsum(new) - 1


def share(points: np.ndarray, question: np.ndarray) -> np.ndarray:
    """exp(points) / sum of exp(points) over the question, for every column of points."""
    first, g = _begin(question)
    e = np.exp(points - np.maximum.reduceat(points, first, axis=0)[g])
    return e / np.add.reduceat(e, first, axis=0)[g]


def best_of_cause(value: np.ndarray, c: Closed) -> np.ndarray:
    """Per question the largest value among the lines of the faulty service, or of both."""
    out = np.full(len(c.unit), -np.inf)
    np.maximum.at(out, c.question[c.cause], value[c.cause])
    return out


def place(value: np.ndarray, c: Closed) -> np.ndarray:
    """Where the faulty service stands on the page of every closed incident: part of the innocent lines with a larger value, equal ones count half."""
    best, innocent = best_of_cause(value, c)[c.question], ~c.cause
    above = np.where(np.isclose(value, best, rtol=0, atol=TIE), 0.5, (value > best).astype(float)) * innocent
    n = len(c.unit)
    return np.bincount(c.question, weights=above, minlength=n) / np.maximum(np.bincount(c.question, weights=innocent, minlength=n), 1)


def affordable(places: np.ndarray, unit: np.ndarray) -> float:
    """The smallest miss rate for which a short list exists. A cause is hidden if more than half of the innocent lines rank above it. A list with
    miss rate alpha may lose alpha (kinds + 1) - 1 kinds; if more are hidden, the bar lies at or below a hidden cause."""
    return float((1.0 + (say(unit) * (places > 0.5)).sum()) / (len(np.unique(unit)) + 1))


def say(unit: np.ndarray) -> np.ndarray:
    """Weight of every incident: one divided by the number of incidents of its kind."""
    _, u, m = np.unique(unit, return_inverse=True, return_counts=True)
    return 1.0 / m[u]


def learn(c: Closed, start: np.ndarray, pull: float, first_guess: np.ndarray | None = None) -> np.ndarray:
    """Weights that minimise  - sum of say * log(share of the faulty service) + pull / 2 * |weights - start|^2; with two faulty
    services the mean of their two logarithms. The function is convex and has one minimum; Newton's method finds it."""
    if len(c.unit) == 0:
        return start.copy()
    first, g = _begin(c.question)
    w, at_fault = say(c.unit), c.question[c.cause]
    target = c.fact[c.cause].T @ (w / np.bincount(at_fault))[at_fault]

    def loss(v: np.ndarray) -> float:
        p = c.fact @ v
        top = np.maximum.reduceat(p, first)
        return float(w @ (np.log(np.add.reduceat(np.exp(p - top[g]), first)) + top) - target @ v + 0.5 * pull * ((v - start) ** 2).sum())

    v = (start if first_guess is None else first_guess).copy()
    now = loss(v)
    for _ in range(50):
        p = share(c.fact @ v, c.question)
        mean = np.add.reduceat(p[:, None] * c.fact, first)
        slope = w @ mean - target + pull * (v - start)
        bend = c.fact.T @ ((w[g] * p)[:, None] * c.fact) - mean.T @ (w[:, None] * mean) + pull * np.eye(len(v))
        step, size = np.linalg.solve(bend, slope), 1.0
        while loss(v - size * step) > now + 1e-10 and size > 1e-3:
            size /= 2
        v = v - size * step
        now = loss(v)
        if slope @ step < 1e-10:
            break
    return v


def chance(value: np.ndarray, reached: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """For lines with these values: up to which alpha they are read. reached: value of the faulty service of every closed incident,
    unit: its kind. (1 + sum over the kinds of the part of their incidents that reached no more) / (kinds + 1)."""
    o = np.argsort(reached)
    below = np.r_[0.0, np.cumsum(say(unit)[o])]
    return (1.0 + below[np.searchsorted(reached[o], value + TIE, side="right")]) / (len(np.unique(unit)) + 1)


def on_list(chances: np.ndarray, alpha: float) -> np.ndarray:
    return chances > alpha + TIE


@dataclass(frozen=True)
class Home:
    """What the closed incidents of one company teach."""
    weights: np.ndarray        # (kinds, facts): row j is learned without kind j
    all: np.ndarray            # learned from all closed incidents; not used by the list, only to show the points and for the plain way
    reached: np.ndarray        # share of the faulty service of every closed incident under the weights without its own kind
    unit: np.ndarray
    place: np.ndarray          # where it stands on its page under these weights

    @classmethod
    def of(cls, c: Closed, start: np.ndarray, pull: float) -> "Home":
        kinds, k = np.unique(c.unit, return_inverse=True)
        every = learn(c, start, pull)
        if len(kinds) == 0:
            return cls(start[None, :], every, np.zeros(0), np.zeros(0, dtype=int), np.zeros(0))
        weights = np.array([learn(c.part(k != j), start, pull, every) for j in range(len(kinds))])
        shares = share(np.einsum("ij,ij->i", c.fact, weights[k][c.question]), c.question)
        return cls(weights, every, best_of_cause(shares, c), c.unit, place(shares, c))

    def chance(self, fact: np.ndarray, question: np.ndarray) -> np.ndarray:
        """Up to which alpha every line of new questions is read."""
        return chance(share(fact @ self.weights.T, question).max(axis=1), self.reached, self.unit)

    def plain(self, fact: np.ndarray, question: np.ndarray) -> np.ndarray:
        """The same with the weights of all closed incidents for the new lines: shorter lists, no promise."""
        return chance(share((fact @ self.all)[:, None], question)[:, 0], self.reached, self.unit)

    def affordable(self) -> float:
        return affordable(self.place, self.unit)

    def read(self, fact: np.ndarray, question: np.ndarray, alpha: float) -> np.ndarray:
        return on_list(self.chance(fact, question), alpha)


def reading_list(c: Closed, incident: np.ndarray, start: np.ndarray, pull: float, fact: np.ndarray, question: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """The two lists of a new question: with the kinds as units (promise for a kind that was never closed) and with the single
    incidents as units (promise for the next incident, whatever its kind). The agent reads both."""
    by_kind = Home.of(c, start, pull).read(fact, question, alpha)
    by_incident = Home.of(Closed(c.fact, c.question, c.cause, incident), start, pull).read(fact, question, alpha)
    return by_kind, by_incident

"""Points: what one alarm near a question is worth, from facts that need no reading.

An alarm gets points for its kind, its severity, its place among the alarms of its kind, and its distance in time from
the question. The points are the logarithm of how much more often the faulty service raises such an alarm than another
service does. They are learned once, on closed incidents with a known faulty service, and then stay fixed.
For a given bar the points turn into look-back windows: one per kind, severity and place."""
from __future__ import annotations
from dataclasses import dataclass
import json
import numpy as np
from scipy.optimize import minimize
from .table import Table, place

KINDS = ("processor", "memory", "disk", "sockets", "latency", "errors", "load")
FACTS = ([f"{k}" for k in KINDS] + [f"{k}: severity" for k in KINDS] + [f"{k}: 1/place" for k in KINDS]
         + ["near 15 s", "near 60 s", "near 240 s", "after the question", "raised by the asking service"]
         + [f"{k}: near 60 s" for k in KINDS] + [f"severity {s}: near 60 s" for s in (1, 2, 3)])


def facts(kind: np.ndarray, severity: np.ndarray, place_: np.ndarray, age: np.ndarray, same: np.ndarray) -> np.ndarray:
    """One row per alarm, one column per entry of FACTS. near h s = exp(-|distance| / h)."""
    k, a = np.eye(len(KINDS))[kind], np.abs(age)
    n15, n60, n240 = (np.exp(-a / h) for h in (15.0, 60.0, 240.0))
    return np.concatenate([k, k * severity[:, None], k / place_[:, None], np.stack([n15, n60, n240, age < 0, same], 1), k * n60[:, None],
                           np.eye(4)[severity][:, 1:] * n60[:, None]], 1).astype(float)


def facts_of(t: Table) -> np.ndarray:
    return facts(t.kind, t.severity, place(t), t.age, t.source == t.asked_by[t.question])


def log_share(question: np.ndarray, n: int, u: np.ndarray) -> np.ndarray:
    """Logarithm of exp(u) divided by its sum over the question."""
    top = np.full(n, -np.inf)
    np.maximum.at(top, question, u)
    total = np.bincount(question, weights=np.exp(u - top[question]), minlength=n)
    return u - top[question] - np.log(total[question])


@dataclass(frozen=True)
class Points:
    weight: np.ndarray

    def of(self, t: Table) -> np.ndarray:
        return facts_of(t) @ self.weight

    def at(self, kind: int, severity: int, place_: int, age: np.ndarray, same: bool = False) -> np.ndarray:
        one = np.ones(len(age), dtype=np.int64)
        return facts(kind * one, severity * one, place_ * one, np.asarray(age, dtype=float), same * one) @ self.weight

    def windows(self, bar: float, places=(1, 2, 5), back: int = 600, ahead: int = 60) -> list[dict]:
        """The look-back windows of a bar: for each kind, severity and place the seconds in which an alarm is read."""
        age, out = np.arange(-ahead, back + 1), []
        for k in range(len(KINDS)):
            for s in range(4):
                for p in places:
                    hit = np.flatnonzero(self.at(k, s, p, age) >= bar)
                    for run in np.split(hit, np.flatnonzero(np.diff(hit) > 1) + 1) if len(hit) else []:
                        out.append(dict(kind=KINDS[k], severity=s, place=p, first=int(age[run[0]]), last=int(age[run[-1]])))
        return out

    def dump(self) -> str:
        return json.dumps(dict(zip(FACTS, [round(float(w), 6) for w in self.weight])), indent=1)

    @classmethod
    def load(cls, text: str) -> "Points":
        d = json.loads(text)
        return cls(np.array([d[f] for f in FACTS]))


def learn(tables: list[Table], ridge: float = 3.0) -> Points:
    """Conditional logit (McFadden): given all alarms near a question, the chance that an alarm belongs to the faulty service
    is exp(points) / sum of exp(points). Only questions near which the faulty service had raised an alarm can teach."""
    X, y, q, n = [], [], [], 0
    for t in tables:
        keep = t.spoke()[t.question]
        X.append(facts_of(t)[keep]); y.append(t.cause[keep].astype(bool)); q.append(t.question[keep] + n)
        n += t.n
    X, y, q = np.concatenate(X), np.concatenate(y), np.concatenate(q)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = np.inf                                                    # a fact that never varies gets no weight
    Z = (X - mu) / sd
    start = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    g = np.cumsum(np.r_[True, q[1:] != q[:-1]]) - 1

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        u = Z @ w
        e = np.exp(u - np.maximum.reduceat(u, start)[g])
        total, good = np.add.reduceat(e, start), np.maximum(np.add.reduceat(e * y, start), 1e-300)
        return float(np.log(total).sum() - np.log(good).sum() + 0.5 * ridge * w @ w), Z.T @ (e / total[g] - e * y / good[g]) + ridge * w

    w = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=500)).x
    return Points(w / sd)

"""The second learner: a random forest on the same 18 facts, with the same exact list. One fixed setting, nothing tuned at home."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .home import Closed, best_of_cause, chance

TREES, LEAST, SEED = 100, 2, 0
FLOOR = 0.002                                                    # votes of no tree and of all trees count as 0.002 and 0.998


def grow(c: Closed, order: np.ndarray):
    """order: an order of the lines that does not depend on time; the trees draw rows by their place."""
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(TREES, min_samples_leaf=LEAST, class_weight="balanced_subsample", random_state=SEED, n_jobs=1).fit(c.fact[order], c.cause[order])


def vote(model, fact: np.ndarray) -> np.ndarray:
    """Logarithm of the odds that a line is at fault; equal votes: the line whose strengths sum to more first."""
    p = np.clip(model.predict_proba(fact)[:, list(model.classes_).index(True)], FLOOR, 1 - FLOOR)
    return np.log(p / (1 - p)) + 1e-6 * fact[:, :9].sum(axis=1)


@dataclass(frozen=True)
class HomeForest:
    models: list
    all: object
    reached: np.ndarray
    unit: np.ndarray

    @classmethod
    def of(cls, c: Closed, rank: np.ndarray) -> "HomeForest":
        """rank: place of every line in the order that does not depend on time"""
        models, reached = [], np.empty(len(c.unit))
        for u in np.unique(c.unit):
            old = c.unit != u
            r = old[c.question]
            m = grow(c.part(old), np.argsort(rank[r], kind="stable"))
            own = c.part(~old)
            reached[~old] = best_of_cause(vote(m, own.fact), own)
            models.append(m)
        return cls(models, grow(c, np.argsort(rank, kind="stable")), reached, c.unit)

    def chance(self, fact: np.ndarray) -> np.ndarray:
        return chance(np.max([vote(m, fact) for m in self.models], axis=0), self.reached, self.unit)

    def plain(self, fact: np.ndarray) -> np.ndarray:
        return chance(vote(self.all, fact), self.reached, self.unit)

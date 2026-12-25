"""python -m nobet.selftest: the alarm rule, the fast and the slow form of the list, the promise on random pages, and a public system. A few seconds."""
import sys

import numpy as np

from . import Alarm, Page, ReadingList, __version__, alarms, example, least, robust_z
from .alarms import NEVER
from .points import Units
from .reading import chances, chances_slow


def refused(call):
    try:
        call()
    except (ValueError, TypeError) as e:
        return len(str(e)) > 20
    return False


def main():
    ok = []

    def check(name, good):
        ok.append(bool(good))
        print(f"{'PASS' if good else 'FAIL'}  {name}", flush=True)
    rng = np.random.default_rng(1)
    x = 100 + rng.normal(0, 1, 900)
    x[600:] += 140
    a = [e for e in alarms(robust_z(x)) if e["at"][3] != NEVER]
    check("alarm rule: one alarm, at the third sample of the jump", len(a) == 1 and a[0]["at"][0] == 602)
    check("closed kinds before a line can be left off: 9 at 0.10, 19 at 0.05", least(0.1) == 9 and least(0.05) == 19)
    far = 0.0
    for _ in range(20):
        size = rng.integers(2, 7, 11)
        fact, page = rng.normal(size=(size.sum(), 3)), np.repeat(np.arange(11), size)
        cause = np.zeros(len(page), bool)
        cause[np.r_[0, np.cumsum(size)[:-1]] + rng.integers(0, size)] = True
        u, new, w = Units(fact, page, cause), rng.normal(size=(5, 3)), np.ones(3)
        far = max(far, np.abs(chances(u, w, 3.0, new) - chances_slow(u, w, 3.0, new)).max())
    check(f"fast form equals the rule word for word on 20 random pages (largest difference {far:.0e})", far < 1e-9)
    I = example()
    kinds = {}
    for i in I:
        kinds.setdefault((i.cause, i.kind), i)
    n, caught, lines, all_ = 0, 0, 0, 0
    for k, i in list(kinds.items())[::4]:                                # every fourth kind once as the new one
        L = ReadingList(0.1)
        for other in kinds.values():
            if other is not i:
                L.close(other)
        r = L.read(i.page)
        n, caught, lines, all_ = n + 1, caught + any(x.read and x.service == i.cause for x in r), lines + sum(x.read for x in r), all_ + len(r)
    check(f"public example, {len(I)} pages of {len(kinds)} kinds: on {n} new kinds the list holds {lines / n:.1f} of {all_ / n:.1f} services and the faulty one {caught} times", caught >= n - 1 and lines < all_ / 2)
    wrong = (lambda: ReadingList(10), lambda: ReadingList(0), lambda: Alarm("cart", "cpu", 5, 6), lambda: Alarm("cart", "latency", 5, float("nan")), lambda: ReadingList(0.1).read(Page("cart", [])), lambda: ReadingList(0.1).close(I[0].page))
    check("percent in place of a share, an unknown signal, a size that is no number, a page without alarms and a page in place of an incident are refused in words", all(map(refused, wrong)))
    print(f"nobet {__version__}: {sum(ok)} of {len(ok)} checks passed")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())

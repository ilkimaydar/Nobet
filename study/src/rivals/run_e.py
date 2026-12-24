"""Lists learned from closed incidents, every method with the same promise. One row per question and method.

Parts  kind     every kind once new, all others closed
       place    where the faulty service stands on its page under every method
       time     every question with the incidents closed before it (from the ninth closed kind on); --delay seconds until a cause is known
       curve    K random kinds closed, the others new
       left     whole services and whole types of fault left out, against histories of the same size
       noise    a tenth or a fifth of the closed incidents name a wrong service
       orders   the order of the incidents shuffled (band for `time`)
python3 run_e.py --files a.bin,b.bin --shas <sha>,<sha> --parts kind,time --jobs 8 --out out"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
import os
import time
from multiprocessing import get_context
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
import pandas as pd
import data as D
from homelist.facts import FACTS, PULL, SCALE, START
from homelist.home import TIE, Closed, Home, affordable, best_of_cause, chance, learn, on_list, place, say, share

ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
MAIN = 0.10
CURVE = (9, 10, 12, 14, 16, 18, 19, 20, 25, 30, 40, 50, 60, 80, 100)
FIVE = ("home, kinds", "home, plain", "nothing learned", "points from elsewhere", "rule: largest deviation first")
S: dict[str, D.System] = {}
ELSEWHERE: dict[str, np.ndarray] = {}


def elsewhere(key: str) -> np.ndarray:
    """Points learned on the development systems that run another application; for the fresh systems on all of them (file foreign_points.json)."""
    app = key.split()[-1]
    if app in ELSEWHERE:
        return ELSEWHERE[app]
    if len(key.split()) == 1:
        table = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "foreign_points.json")))
        ELSEWHERE[app] = np.array([table[f] for f in FACTS]) * SCALE
    else:
        mine = D.APPLICATION.get(app, app)
        others = [s for k, s in S.items() if len(k.split()) == 2 and D.APPLICATION.get(k.split()[-1], k.split()[-1]) != mine]
        q, u = np.cumsum([0] + [s.n for s in others]), np.cumsum([0] + [len(s.kinds) for s in others])
        ELSEWHERE[app] = learn(Closed(np.concatenate([s.fact for s in others]), np.concatenate([s.question + o for s, o in zip(others, q)]), np.concatenate([s.cause for s in others]),
                                      np.concatenate([s.unit + o for s, o in zip(others, u)])), START, PULL)
    return ELSEWHERE[app]


def fixed_values(s: D.System) -> dict[str, np.ndarray]:
    """Value of every line under the methods that learn nothing at home."""
    one = lambda w: share((s.fact @ w)[:, None], s.question)[:, 0]                                                           # noqa: E731
    return {"nothing learned": one(START), "points from elsewhere": one(elsewhere(s.name)), **{f"rule: {r}": s.rule[:, i] for i, r in enumerate(s.rules)}}


def before(value: np.ndarray, c: Closed, alpha: float = MAIN) -> tuple[float, float]:
    """What an operator can compute from his closed incidents before he trusts the list: the smallest miss rate for which a short list exists,
    and the length to expect (every closed kind once new against the others, the plain way, kinds weigh one). value: of every closed line,
    from a version that has not seen its kind."""
    reached, lines = best_of_cause(value, c), np.zeros(len(c.unit))
    for u in np.unique(c.unit):
        own = c.unit == u
        r = own[c.question]
        lines += np.bincount(c.question[r], weights=on_list(chance(value[r], reached[~own], c.unit[~own]), alpha), minlength=len(lines))
    w = say(c.unit)
    return affordable(place(value, c), c.unit), float((w * lines).sum() / w.sum())


def chances(s: D.System, old: np.ndarray, new: np.ndarray, both: bool, rules: bool = True, ahead: dict | None = None) -> dict[str, np.ndarray]:
    """Up to which alpha every line of the new questions is read, for every method. old, new: masks over the questions.
    ahead: filled with what can be known before (see `before`) for every method."""
    c, r, out = s.closed(old), new[s.question], {}
    fact, question = s.fact[r], s.question[r]
    h = Home.of(c, START, PULL)
    if ahead is not None:
        own = np.searchsorted(np.unique(c.unit), c.unit)[c.question]
        ahead["home, kinds"] = ahead["home, plain"] = before(share(np.einsum("ij,ij->i", c.fact, h.weights[own]), c.question), c)
    out["home, kinds"], out["home, plain"] = h.chance(fact, question), h.plain(fact, question)
    if both:
        out["home, incidents"] = Home.of(s.closed(old, np.arange(s.n)), START, PULL).chance(fact, question)
        out["home"] = np.maximum(out["home, kinds"], out["home, incidents"])
    if rules:
        for name, v in FIXED[s.name].items():
            reached = np.full(s.n, -np.inf)
            np.maximum.at(reached, s.question[s.cause], v[s.cause])
            out[name] = chance(v[r], reached[old], s.unit[old])
            if ahead is not None:
                ahead[name] = before(v[old[s.question]], c)
    return out


FIXED: dict[str, dict[str, np.ndarray]] = {}


def rows(s: D.System, new: np.ndarray, out: dict[str, np.ndarray], alphas=ALPHAS, **more) -> list[dict]:
    r, ids = new[s.question], np.flatnonzero(new)
    q, cause = np.searchsorted(ids, s.question[r]), s.cause[r]
    offered, rec = np.bincount(q, minlength=len(ids)), []
    for name, p in out.items():
        for a in alphas:
            on = on_list(p, a)
            n, hit = np.bincount(q[on], minlength=len(ids)), np.bincount(q[on & cause], minlength=len(ids)) > 0
            rec += [dict(system=s.name, question=int(i), kind=int(s.unit[i]), method=name, alpha=a, offered=int(o), lines=int(x), caught=bool(h), **more) for i, o, x, h in zip(ids, offered, n, hit)]
    return rec


def part_kind(a) -> list[dict]:
    key, u = a
    s = S[key]
    new = s.unit == u
    ahead: dict = {}
    r = rows(s, new, chances(s, ~new, new, False, ahead=ahead), closed_kinds=len(s.kinds) - 1)
    return [x | dict(zip(("affordable", "expected"), ahead[x["method"]])) for x in r]


def part_place(a) -> list[dict]:
    """Where the faulty service stands on the page: part of the other lines that have a larger value (equal ones count half), without its kind in the history."""
    key, u = a
    s = S[key]
    new = s.unit == u
    r, rec = new[s.question], []
    values = {"home, plain": share((s.fact @ learn(s.closed(~new), START, PULL))[:, None], s.question)[:, 0], **FIXED[key]}
    for name, v in values.items():
        for i in np.flatnonzero(new):
            q = np.flatnonzero(r & (s.question == i))
            top, others = v[q[s.cause[q]]].max(), v[q[~s.cause[q]]]
            place = ((others > top + TIE).sum() + 0.5 * (np.abs(others - top) <= TIE).sum()) / max(len(others), 1)
            rec.append(dict(system=key, question=int(i), kind=int(u), method=name, place=round(float(place), 5)))
    return rec


def part_time(a) -> list[dict]:
    key, i, delay = a
    s = S[key]
    old = s.when + delay < s.when[i]
    kinds = len(np.unique(s.unit[old]))
    if kinds < 9:
        return []
    new, ahead = np.arange(s.n) == i, {}
    r = rows(s, new, chances(s, old, new, True, ahead=ahead), (0.05, MAIN, 0.20), delay=delay, closed_kinds=kinds, closed=int(old.sum()), known=bool(s.unit[i] in s.unit[old]), times_closed=int((s.unit[old] == s.unit[i]).sum()))
    return [x | dict(zip(("affordable", "expected"), ahead.get(x["method"], ahead["home, kinds"]))) for x in r]


def part_curve(a) -> list[dict]:
    """One row per new kind for the five main methods, one row per history (kind = -1, every new kind weighs one) for all."""
    key, K, j = a
    s = S[key]
    pick = np.random.default_rng([K, j]).permutation(len(s.kinds))[:K]
    old = np.isin(s.unit, pick)
    ahead: dict = {}
    d = pd.DataFrame(rows(s, ~old, chances(s, old, ~old, False, ahead=ahead), (MAIN,)))
    g = d.groupby(["method", "kind"])[["lines", "caught", "offered"]].mean().reset_index()
    m = g.groupby("method")[["lines", "caught", "offered"]].mean().reset_index().assign(kind=-1)
    m["affordable"], m["expected"] = [ahead[x][0] for x in m.method], [ahead[x][1] for x in m.method]
    return pd.concat([m, g[g.method.isin(FIVE)]]).assign(system=key, closed_kinds=K, draw=j).round(5).to_dict("records")


def part_left(a) -> list[dict]:
    key, u, what, draw = a
    s = S[key]
    part = np.array([k.rsplit("|", 1)[0 if what.startswith("service") else 1] for k in s.kinds])
    if what.startswith("service"):
        gone = np.array([bool(set(p.split("|")) & set(part[u].split("|"))) for p in part])                                     # a fault between two services belongs to both
    else:
        gone = part == part[u]
    if what.endswith("control"):
        rng, m, free = np.random.default_rng([u, draw]), gone.sum() - 1, np.flatnonzero(~gone)
        gone = np.zeros(len(part), dtype=bool)
        gone[u] = True
        gone[rng.permutation(free)[:m]] = True
    new = s.unit == u
    return rows(s, new, chances(s, ~gone[s.unit], new, False), (MAIN,), history=what, draw=draw, closed_kinds=int((~gone).sum()))


def part_noise(a) -> list[dict]:
    """Wrong causes in the history: the cause moves to another service that had an alarm; the kind takes its name."""
    key, u, p, draw = a
    s, rng = S[key], np.random.default_rng([u, draw, int(100 * p)])
    new, cause = s.unit == u, s.cause.copy()
    wrong = np.flatnonzero(~new & (rng.random(s.n) < p))
    kind = s.kinds[s.unit].astype(object)
    for i in wrong:
        r = np.flatnonzero(s.question == i)
        other = r[~s.cause[r]]
        if len(other):
            cause[r] = False
            x = rng.choice(other)
            cause[x] = True
            kind[i] = s.source[x] + "|" + s.kinds[s.unit[i]].rsplit("|", 1)[1]
    t = replace(s, cause=cause, unit=np.unique(kind.astype(str), return_inverse=True)[1])
    return [r | {"kind": u} for r in rows(t, new, chances(t, ~new, new, False), (MAIN,), wrong=p, draw=draw, closed_kinds=len(np.unique(t.unit[~new])))]


def part_orders(a) -> list[dict]:
    key, draw = a
    s, out = S[key], []
    place = np.random.default_rng([7, draw]).permutation(s.n)
    for i in range(s.n):
        old = place < place[i]
        if len(np.unique(s.unit[old])) >= 9:
            new = np.arange(s.n) == i
            p, r = chances(s, old, new, False, rules=False), new[s.question]
            on = on_list(p["home, kinds"], MAIN)
            out.append((int(on.sum()), bool(on[s.cause[r]].any()), bool(s.unit[i] in s.unit[old])))
    d = pd.DataFrame(out, columns=["lines", "caught", "known"])
    return [dict(system=key, draw=draw, questions=len(d), lines=d.lines.mean(), caught=d.caught.mean(), caught_new=d[~d.known].caught.mean(), caught_known=d[d.known].caught.mean())]


def work(a):
    return globals()["part_" + a[0]](a[1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--files"); p.add_argument("--shas"); p.add_argument("--out", default="out"); p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--parts", default="kind,place,time,curve,left"); p.add_argument("--systems", default=""); p.add_argument("--draws", type=int, default=50); p.add_argument("--delays", default="1200,86400"); p.add_argument("--orders", type=int, default=40); p.add_argument("--wait", type=int, default=60); p.add_argument("--minutes-too", action="store_true", help="a25: keep the faults in hours without a file of spans")
    a = p.parse_args()
    t0, D.SPANS_ONLY = time.time(), not a.minutes_too
    os.makedirs(a.out, exist_ok=True)
    S.update(D.load(dict(zip(a.files.split(","), a.shas.split(","))), a.wait))
    keys = [k for k, s in S.items() if len(s.kinds) >= 10 and (not a.systems or k in a.systems.split(","))]
    for k in keys:
        FIXED[k] = fixed_values(S[k])
    pd.DataFrame([dict(system=k, **s.counts, kinds=len(s.kinds), services_at_fault=len({x for n in s.kinds for x in n.split("|")[:-1]}), types=len({n.rsplit("|", 1)[1] for n in s.kinds}), lines=len(s.question) / s.n) for k, s in S.items()]).to_csv(f"{a.out}/systems.csv", index=False)
    pd.DataFrame([dict(system=k, question=i, incident=s.case[i], kind=int(s.unit[i]), name=s.kinds[s.unit[i]], when=s.when[i]) for k, s in S.items() for i in range(s.n)]).to_csv(f"{a.out}/questions.csv", index=False)
    clock = [k for k in keys if not k.startswith("re")]                                                                      # the recordings of RCAEval have no common clock
    todo = {p: [(k, u) for k in keys for u in range(len(S[k].kinds))] for p in ("kind", "place")} | {
            "time": [(k, i, int(d)) for k in clock for i in range(S[k].n) for d in a.delays.split(",")],
            "curve": [(k, K, j) for k in keys for K in CURVE if K <= len(S[k].kinds) - 3 for j in range(a.draws)],
            "left": [(k, u, w, d) for k in keys for u in range(len(S[k].kinds)) for w in ("service", "service control", "type", "type control") for d in range(6 if w.endswith("control") else 1)],
            "noise": [(k, u, p, d) for k in keys for u in range(len(S[k].kinds)) for p in (0.1, 0.2) for d in range(3)],
            "orders": [(k, d) for k in clock for d in range(a.orders)]}
    with get_context("fork").Pool(a.jobs) as pool:
        for part in a.parts.split(","):
            jobs = [(part, todo[part][i]) for i in np.random.default_rng(0).permutation(len(todo[part]))]
            r = pd.DataFrame([x for y in pool.imap_unordered(work, jobs, chunksize=max(1, min(8, len(jobs) // (8 * a.jobs)))) for x in y])
            r.sort_values([c for c in ("system", "closed_kinds", "draw", "question", "wrong", "method", "alpha") if c in r], ignore_index=True).to_csv(f"{a.out}/{part}.csv.xz", index=False)
            print(part, len(jobs), "jobs", len(r), "rows", round(time.time() - t0), "s", flush=True)
    json.dump(dict(seconds=round(time.time() - t0), parts=a.parts, wait=a.wait, files=dict(zip(a.files.split(","), a.shas.split(",")))), open(f"{a.out}/result.json", "w"), indent=1)


if __name__ == "__main__":
    main()

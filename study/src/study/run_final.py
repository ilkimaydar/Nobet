"""Reading lists from closed incidents: every method with the same units and the same promise.

Units. List A: every closed kind of incident with its first closed incident. List B: every closed incident. From nine units on a list can leave lines out.
Methods. "own points": 27 facts, 18 of the alarms and 9 scores of published rankers, learned from the closed units (homelist.reading.chances). "own points, 18 facts".
"equal points": the start, nothing learned. "points from elsewhere": learned on the opened systems that run another application (elsewhere.json). "rule: ..." and
"ranker: ...": fixed values (homelist.reading.chances_fixed).
Parts  kind   every kind once new, all others closed; one row per page (the promise is about the first page of a kind)
       time   every page with the incidents closed 1,200 s before it; lists A, B and both, from the ninth closed kind on
       curve  K random kinds closed, the first pages of up to 40 other kinds new; and the length that the closed units let expect
       left   all kinds of the service, or of the type of fault, left out, against histories of the same size
       noise  a tenth of the closed units name a wrong line as the cause
python3 run_final.py --files a.bin,b.bin --shas s,s --raw raw.bin,raw2.bin --parts kind,time,curve,left,noise --jobs 8 --out out"""
from __future__ import annotations
import argparse
import json
import os
import time
from multiprocessing import get_context
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
import data as D
from homelist.facts import PULL
from homelist.points import TIE, Units
from homelist.reading import chances, chances_fixed, expected_length, hidden, known_values

ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.30)
SIZES = (9, 12, 14, 18, 19, 20, 25, 29, 30, 40, 50, 60, 80, 100, 125, 150, 175, 200)
DELAY, LEAST, NEW, SOME = 1200, 9, 40, 21
S: dict[str, D.System] = {}
FIXED: dict[str, np.ndarray] = {}                                                             # (lines, fixed methods)
FIRST: dict[str, np.ndarray] = {}                                                             # is it the first page of its kind?
NAMES: list[str] = []


def firsts(s: D.System, pages: np.ndarray) -> np.ndarray:
    """The first page of every kind among these pages."""
    o = pages[np.argsort(s.when[pages], kind="stable")]
    return np.sort(o[np.unique(s.kind[o], return_index=True)[1]])


def units(s: D.System, pages: np.ndarray, cause: np.ndarray | None = None) -> tuple[Units, np.ndarray]:
    r = np.isin(s.page, pages)
    return Units(s.fact[r], np.searchsorted(pages, s.page[r]), (s.cause if cause is None else cause)[r]), r


def chance(key: str, pages: np.ndarray, i: int, cause: np.ndarray | None = None) -> np.ndarray:
    """(lines of page i, methods), closed units: these pages"""
    s, (u, r), new = S[key], units(S[key], pages, cause), S[key].page == i
    own = chances(u, D.START, PULL, s.fact[new])
    few = chances(Units(u.fact[:, :18], u.page, u.cause), D.START[:18], PULL, s.fact[new][:, :18])
    v, w = FIXED[key][r][u.cause], FIXED[key][new]
    return np.column_stack([own, few] + [chances_fixed(v[:, j], w[:, j]) for j in range(v.shape[1])])


def read(key: str, i: int, *lists: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(methods, alphas): lines on any of the lists; is a line at fault among them?"""
    on = np.any([p[:, :, None] > np.array(ALPHAS) + TIE for p in lists], axis=0)
    s = S[key]
    return on.sum(0).astype(np.uint8), on[s.at_fault[s.page == i]].any(0)


def part_kind(key, i):
    s, t = S[key], time.process_time()
    u, _ = units(s, firsts(s, np.flatnonzero(s.kind != s.kind[i])))
    chances(u, D.START, PULL, s.fact[s.page == i])
    t = time.process_time() - t                                                               # processor seconds for the list of this page, learning included
    return (*read(key, i, chance(key, firsts(s, np.flatnonzero(s.kind != s.kind[i])), i)), t)


def part_time(key, i):
    s = S[key]
    old = np.flatnonzero(s.when + DELAY < s.when[i])
    if not len(old) or len(np.unique(s.kind[old])) < LEAST:
        return None
    a, b = chance(key, firsts(s, old), i), chance(key, old, i)
    more = (len(np.unique(s.kind[old])), len(old), int(np.any(s.kind[old] == s.kind[i])))
    return (*read(key, i, a), *read(key, i, b), *read(key, i, a, b), more)


def part_curve(key, size, draw):
    s = S[key]
    order, first = np.random.default_rng([size, draw]).permutation(len(s.kinds)), np.flatnonzero(FIRST[key])
    pages, new = first[np.isin(s.kind[first], order[:size])], first[np.isin(s.kind[first], order[size:][:NEW])]
    got = [read(key, i, chance(key, pages, i)) for i in new]
    u, r = units(s, pages)
    values = [known_values(u, D.START, PULL)] + [FIXED[key][r][:, j] for j in range(FIXED[key].shape[1])]
    ahead = [expected_length(v, u, 0.10, SIZES) for v in values]
    page, lines = np.full(NEW, -1, np.int16), np.zeros((NEW, SOME), np.uint8)                   # single pages of the first methods, for intervals over kinds
    page[:len(new)], lines[:len(new)] = new, [g[0][:SOME, ALPHAS.index(0.10)] for g in got]
    return (np.mean([g[0] for g in got], 0), np.mean([g[1] for g in got], 0), np.array(ahead), np.array([hidden(v, u).mean() for v in values]), float(np.mean([(s.page == i).sum() for i in new])), page, lines)


def part_left(key, i, what, draw):
    s = S[key]
    part = np.array([k.rsplit("|", 1)[0 if what.startswith("service") else 1] for k in s.kinds])
    gone = np.array([bool(set(p.split("|")) & set(part[s.kind[i]].split("|"))) for p in part]) if what.startswith("service") else part == part[s.kind[i]]
    if what.endswith("control"):
        many, free = gone.sum() - 1, np.flatnonzero(np.arange(len(part)) != s.kind[i])
        gone = np.arange(len(part)) == s.kind[i]
        gone[np.random.default_rng([i, draw]).permutation(free)[:many]] = True
    pages = np.flatnonzero(FIRST[key] & ~gone[s.kind])
    return (*read(key, i, chance(key, pages, i)), len(pages)) if len(pages) >= LEAST else None


def part_noise(key, i, draw):
    s, rng = S[key], np.random.default_rng([i, draw, 10])
    pages, cause = firsts(s, np.flatnonzero(s.kind != s.kind[i])), s.cause.copy()
    for p in pages[rng.random(len(pages)) < 0.10]:
        r = np.flatnonzero(s.page == p)
        other = r[~s.at_fault[r]]
        if len(other):
            cause[r] = False
            cause[rng.choice(other)] = True
    return read(key, i, chance(key, pages, i, cause))


def work(a):
    return a, globals()["part_" + a[0]](*a[1:])


def begin(q) -> None:
    os.sched_setaffinity(0, {q.get() % os.cpu_count()})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--files", required=True), p.add_argument("--shas", required=True), p.add_argument("--raw", required=True), p.add_argument("--out", default="out"), p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--parts", default="kind,time,curve,left,noise"), p.add_argument("--systems", default=""), p.add_argument("--draws", type=int, default=20)
    a = p.parse_args()
    t0, todo, elsewhere = time.time(), [], json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "elsewhere.json")))
    S.update(D.load(dict(zip(a.files.split(","), a.shas.split(","))), a.raw.split(",")))
    for k in list(S):
        if a.systems and k not in a.systems.split(","):
            del S[k]
    for k, s in S.items():
        FIXED[k] = np.column_stack([s.fact @ D.START, s.fact @ np.array(elsewhere[k]), s.value])
        page_top = np.maximum.reduceat(FIXED[k][:, :2], np.flatnonzero(np.r_[True, s.page[1:] != s.page[:-1]]))[s.page]
        e = np.exp(FIXED[k][:, :2] - page_top)                                                # points are read as shares of the page
        FIXED[k][:, :2] = e / np.add.reduceat(e, np.flatnonzero(np.r_[True, s.page[1:] != s.page[:-1]]))[s.page]
        FIRST[k] = np.isin(np.arange(s.n), firsts(s, np.arange(s.n)))
        NAMES[:] = ["own points", "own points, 18 facts", "equal points", "points from elsewhere", *s.methods]
        size, new = np.bincount(s.page), np.flatnonzero(FIRST[k])
        jobs = {"kind": [(len(s.kinds) * size[i], (k, i)) for i in range(s.n)], "time": [(2 * i * size[i], (k, i)) for i in range(s.n)] if not k.startswith("re") else [],
                "curve": [(K * NEW * 20, (k, K, j)) for K in SIZES if K <= len(s.kinds) - 3 for j in range(a.draws)],
                "left": [(len(s.kinds) * size[i], (k, i, w, d)) for i in new for w in ("service", "service control", "type", "type control") for d in range(3 if w.endswith("control") else 1)],
                "noise": [(len(s.kinds) * size[i], (k, i, d)) for i in new for d in range(2)]}
        todo += [(cost, (part, *x)) for part in a.parts.split(",") for cost, x in jobs[part]]
    todo = [t for _, t in sorted(todo, key=lambda x: -x[0])]
    ctx, got = get_context("fork"), {}
    q = ctx.Queue()
    for i in range(a.jobs):
        q.put(i)
    with ctx.Pool(a.jobs, begin, (q,)) as pool:
        for n, (t, r) in enumerate(pool.imap_unordered(work, todo, chunksize=1)):
            got[t] = r
            if n % 500 == 0:
                print(n, "of", len(todo), round(time.time() - t0), "s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    for k, s in S.items():
        d = dict(methods=np.array(NAMES), alphas=np.array(ALPHAS), sizes=np.array(SIZES), kind=s.kind.astype(np.int16), kinds=s.kinds.astype(str), when=s.when, first=FIRST[k], lines=np.bincount(s.page).astype(np.int16), case=s.case.astype(str),
                 counts=np.array([s.counts[c] for c in ("incidents", "asked", "spoke")]))
        for part in a.parts.split(","):
            r = {t[2:]: v for t, v in got.items() if t[0] == part and t[1] == k and v is not None}
            if not r:
                continue
            at = sorted(r, key=str if part == "left" else None)
            d[f"{part}_at"] = np.array(at).astype(str) if part == "left" else np.array(at, dtype=np.int32)
            for j, name in enumerate({"kind": ("lines", "caught", "seconds"), "noise": ("lines", "caught"), "left": ("lines", "caught", "units"), "curve": ("lines", "caught", "ahead", "hidden", "offered", "page", "page_lines"),
                                      "time": ("lines_A", "caught_A", "lines_B", "caught_B", "lines_both", "caught_both", "more")}[part]):
                v = np.array([r[x][j] for x in at])
                d[f"{part}_{name}"] = v.astype(np.float32) if v.dtype == np.float64 else v
        np.savez_compressed(f"{a.out}/{k.replace(' ', '_')}.npz", **d)
    json.dump(dict(seconds=round(time.time() - t0), parts=a.parts, draws=a.draws, delay=DELAY, files=dict(zip(a.files.split(","), a.shas.split(","))), raw=a.raw, systems={k: dict(s.counts, kinds=len(s.kinds)) for k, s in S.items()}), open(f"{a.out}/result.json", "w"), indent=1)
    print("done", round(time.time() - t0), "s", sum(os.path.getsize(f"{a.out}/{f}") for f in os.listdir(a.out)), "bytes")


if __name__ == "__main__":
    main()

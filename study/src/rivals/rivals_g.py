"""Rivals in the full form of the list (the design step's study_g/full.py): any learner, the same promise, exact.

A closed kind is represented by its first incident. For every line s of a new page: suppose s is the cause and add the page to the closed units, so that
n + 1 units lie on the table. Every unit falls into one of F folds by the hash of its incident's name, the new one like the others. For every fold one
model learns from all units outside it, and every unit is judged by the model that has not seen its fold: value of its cause. s is read if
    (1 + number of closed units whose cause has a value not larger than that of s) / (n + 1)  >  alpha.
If s is the true cause, nothing in this looks at which unit is the new one; so at most alpha (n + 1) of the n + 1 units can be missed, for every learner.
The design step's points use the same idea with one unit per fold and one Newton step instead of a fit; trees have no such step, hence folds.
For a forest the folds are not needed: every tree draws units with replacement, and a unit is judged by the trees that have not drawn it.
Scores that are fixed beforehand need no learning: (1 + closed units whose cause has a value not larger) / (n + 1). A fault at two places counts as the
louder one (the design step's rule: more points before anything is learned); it is caught if one of the two is read.

python3 rivals_g.py --files a.bin,b.bin --shas s,s [--raw raw.bin | scores.npz.xz] --rivals "a;b" [--systems a25] [--folds 5] [--pages 60] --jobs 8 --out out"""
from __future__ import annotations
import argparse, hashlib, io, itertools, json, lzma, os, sys, time
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
HERE = Path(__file__).resolve().parent
for x in (HERE.parent / "plan_e", HERE.parents[1] / "lead" / "study_e", HERE.parents[1] / "lead" / "homelist_pkg"):
    if x.exists(): sys.path.append(str(x))
import numpy as np, pandas as pd
import data as D, rivals_e as R
from homelist.facts import SCALE, START
from homelist.home import TIE, share

LOGS, ALL, SCORES = list(range(9, 17)), list(range(21)), list(range(21, 30))
FACTS = {"18": [], "39": ALL, "18 + scores": SCORES, "39 + scores": ALL + SCORES, "18 + logs": LOGS, "35": LOGS + SCORES, "27": SCORES, "48": ALL + SCORES}                              # 27 = 18 + 9 raw scores (rule of the design step for the plan of the last test), 35 = 27 + 8 logarithms, 48 = 39 + 9


def table(P: R.Pages, r: np.ndarray, facts: str) -> np.ndarray: return P.s.fact[r] if facts == "18" else np.c_[P.s.fact[r], P.more[r][:, FACTS[facts]]]


R.table = table                                                                             # the learners of the plan of the second test take their facts from here
def together(H, f):
    """mean of the shares of LambdaMART (small trees) and of the points"""
    a, b, q = R.lambdamart(H, f, 200, 4, 5), R.points(H, f), H.P.s.question; one = lambda v, r: share(np.asarray(v, dtype=float)[:, None], q[r])[:, 0]                             # noqa: E731
    return lambda r: 0.5 * one(a(r), r) + 0.5 * one(b(r), r)


LEARN = {"points": (R.points, "share"), "logistic regression": (R.logistic, "share"), "LambdaMART": (lambda H, f: R.lambdamart(H, f, 200, 4, 5), "share"), "LambdaMART and points": (together, "raw"),
         "boosted trees": (R.boosting, "share"), "nearest past services": (R.nearest_services, "share"), "forest": ("bag", "share")}
P: dict[str, R.Pages] = {}
FIRST: dict[str, np.ndarray] = {}
TRUE: dict[str, np.ndarray] = {}                                                            # per line: at fault (one or two places); P holds the louder one only
FIXED: dict[str, dict[str, np.ndarray]] = {}                                                # values of the rankers on the raw recording
ALPHA = 0.10


def louder(s: D.System) -> np.ndarray:
    """one line at fault per page: more points before anything is learned, then the earlier name"""
    v, out = s.fact @ START, np.zeros(len(s.question), bool)
    for i in np.unique(s.question[s.cause]): r = np.flatnonzero((s.question == i) & s.cause); out[r[np.argmax(v[r])]] = True
    return out


def fold(name: str, F: int) -> int: return int(hashlib.sha256(f"fold {name}".encode()).hexdigest(), 16) % F


def first_incidents(s: D.System) -> np.ndarray:
    """per page: is it the first one of its kind? by the clock, by the name where there is none"""
    out = np.zeros(s.n, bool); when = np.where(np.isfinite(s.when), s.when, 0.0)
    for u in range(len(s.kinds)): i = np.flatnonzero(s.unit == u); out[i[np.lexsort((s.case[i], when[i]))[0]]] = True
    return out


def if_cause(p: R.Pages, rows: np.ndarray, line: int) -> R.Pages:
    c = p.s.cause.copy(); c[rows] = False; c[line] = True; return replace(p, s=replace(p.s, cause=c))


def folded(p: R.Pages, i: int, closed: np.ndarray, make, how: str, facts: str, F: int, stop: bool = True) -> np.ndarray:
    """for every line of page i: the share of units that it leaves behind, (1 + ...) / (n + 1); stop: only as far as needed to know whether it is above ALPHA"""
    s = p.s; new = np.arange(s.n) == i; mine = p.rows(new); f = np.array([fold(c, F) for c in s.case]) if F < s.n else np.arange(s.n); n = int(closed.sum()); out = np.empty(len(mine))

    def judged(q: R.Pages, train: np.ndarray, pages: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = q.rows(pages); v = np.full(len(s.question), -np.inf); v[r] = R.read_as(how, np.asarray(make(R.Hist(q, train), facts)(r), dtype=float), s.question[r]); return v, R.reached(q, v)
    here = closed & (f == f[i]); v, best = judged(p, closed & ~here, here | new); T0 = np.where(here, best, np.nan); V = v[mine]
    parts = [closed & (f == g) for g in np.unique(f[closed & ~here])]
    for k, line in enumerate(mine):
        q, count, still = if_cause(p, mine, line), 1 + int((T0[here] <= V[k] + TIE).sum()), int((closed & ~here).sum())
        for left in parts:
            if stop and (count > ALPHA * (n + 1) + 1e-9 or count + still <= ALPHA * (n + 1) + 1e-9): break                  # the answer for this miss rate is known
            count += int((judged(q, (closed & ~left) | new, left)[1][left] <= V[k] + TIE).sum()); still -= int(left.sum())
        out[k] = count / (n + 1)
    return out


def bagged(p: R.Pages, i: int, closed: np.ndarray, how: str, facts: str, trees: int = 120) -> np.ndarray:
    """a forest whose trees draw units; every unit is judged by the trees that have not drawn it. The draws belong to the units (hash of the incident's name)."""
    from sklearn.tree import DecisionTreeClassifier
    s = p.s; new = np.arange(s.n) == i; mine, units = p.rows(new), np.flatnonzero(closed | new); r = p.rows(closed | new); X, q = table(p, r, facts).astype(np.float32), np.searchsorted(units, s.question[r]); N = len(units); me = int(np.searchsorted(units, i))
    seed = np.array([int(hashlib.sha256(f"bag {s.case[j]}".encode()).hexdigest()[:12], 16) for j in units]); M = np.stack([np.random.default_rng(x).poisson(1.0, trees) for x in seed]); at = np.flatnonzero(q == me); y0 = s.cause[r].copy(); y0[at] = False; first = np.r_[True, q[1:] != q[:-1]]; begin = np.flatnonzero(first)

    def grow(t: int, y: np.ndarray) -> np.ndarray:
        w = M[q, t].astype(float); a = w * y; b = w * ~y; k = w > 0
        if a.sum() == 0 or b.sum() == 0: return np.zeros(len(q))
        w = a / a.sum() + b / b.sum(); m = DecisionTreeClassifier(min_samples_leaf=2, max_features="sqrt", random_state=t).fit(X[k], y[k], sample_weight=w[k]); return m.predict_proba(X)[:, 1]
    out_of = M == 0; still = np.flatnonzero(out_of[me]); moves = np.flatnonzero(~out_of[me]); S0, C0 = np.zeros(len(q)), np.zeros(len(q))
    for t in still: o = out_of[q, t]; S0[o] += grow(t, y0)[o]; C0[o] += 1
    strong = 1e-6 * s.fact[r][:, :9].sum(1); out = np.empty(len(mine))

    def values(S, C): v = S / np.maximum(C, 1); v = np.clip(v, 0.002, 0.998); v = np.log(v / (1 - v)) + strong; return R.read_as(how, v, q)
    V = values(S0, C0)[at]; closed_cause = y0
    for k in range(len(at)):
        y = y0.copy(); y[at[k]] = True; S, C = S0.copy(), C0.copy()
        for t in moves: o = out_of[q, t]; S[o] += grow(t, y)[o]; C[o] += 1
        v = values(S, C); T = np.full(N, -np.inf); np.maximum.at(T, q[closed_cause], v[closed_cause]); out[k] = (1.0 + (T[np.arange(N) != me] <= V[k] + TIE).sum()) / N
    return out


def memory(p: R.Pages, i: int, closed: np.ndarray, votes: bool) -> np.ndarray:
    """Rivals that know who failed, in the same form: every unit is judged by the other units, the new page with line s as its cause among them.
    votes = False: how often the service was at fault. votes = True: the units vote for their faulty service, the more similar their page the louder."""
    s = p.s; units = np.r_[np.flatnonzero(closed), i]; N = len(units); mine = p.rows(np.arange(s.n) == i); names = {v: j for j, v in enumerate(np.unique(s.source))}; col = np.array([names[v] for v in s.source]); A = s.fact[:, :9] * SCALE[:9]; strong = A.sum(1)
    lines = [p.rows(np.arange(s.n) == u) for u in units]; cause = np.array([r[s.cause[r]][0] for r in lines[:-1]]); V = np.zeros((N, len(names), 9))
    for j, r in enumerate(lines): V[j, col[r]] = A[r]
    V = V.reshape(N, -1); d = np.abs(V[:, None, :] - V[None, :, :]).sum(2) / np.maximum(V.sum(1)[:, None] + V.sum(1)[None, :], 1e-9); np.fill_diagonal(d, np.inf); out = np.empty(len(mine))

    def value(j: int, line: int, root: np.ndarray) -> float:
        same = root == col[line]; same[j] = False
        if not votes: return same.sum() + 1e-3 * strong[line] / SCALE[:9].mean()
        w = np.exp(-(d[j] - d[j].min()) / 0.05); w[j] = 0.0; return np.log((w * same).sum() / w.sum() + 0.5 / N) + strong[line]
    for k, line in enumerate(mine):
        root = np.r_[col[cause], col[line]]; new = value(N - 1, line, np.r_[col[cause], -1]); out[k] = (1 + sum(value(j, cause[j], root) <= new + TIE for j in range(N - 1))) / N
    return out


def fixed(p: R.Pages, i: int, closed: np.ndarray, v: np.ndarray) -> np.ndarray:
    T = np.full(p.s.n, -np.inf); np.maximum.at(T, p.s.question[p.s.cause], v[p.s.cause]); x = v[p.rows(np.arange(p.s.n) == i)]; return (1.0 + (T[closed][None, :] <= x[:, None] + TIE).sum(1)) / (closed.sum() + 1)


def one(a) -> tuple[list, tuple, float]:
    key, i, name, facts, F = a; t = time.process_time(); p = P[key]; s = p.s; closed = FIRST[key] & (s.unit != s.unit[i]); cause = TRUE[key][p.rows(np.arange(s.n) == i)]
    if name == "fixed scores": C = {n: fixed(p, i, closed, v) for n, v in FIXED[key].items()} | {"failed before (knows who failed)": memory(p, i, closed, False), "similar incidents vote (knows who failed)": memory(p, i, closed, True)}
    else: make, how = LEARN[name]; C = {f"{name} | {facts}": bagged(p, i, closed, how, facts) if make == "bag" else folded(p, i, closed, make, how, facts, F)}
    return [dict(system=key, question=int(p.number[i]), case=str(s.case[i]), kind=int(s.unit[i]), method=m, alpha=ALPHA, offered=len(c), lines=int((c > ALPHA + 1e-9).sum()), caught=bool((c[cause] > ALPHA + 1e-9).any()), first=bool(FIRST[key][i]), closed_kinds=int(closed.sum())) for m, c in C.items()], (name, facts), time.process_time() - t


def load_final(path: str, sha: str) -> None:
    """pages of the design step's final loader (export_final.py): 18 and 27 facts only; pages by the incident's name, lines by the service's name"""
    b = open(path, "rb").read(); assert hashlib.sha256(b).hexdigest() == sha, path; z = np.load(io.BytesIO(b))
    for n in dict.fromkeys(f.split("/")[0] for f in z.files):
        g = {f: z[f"{n}/{f}"] for f in ("fact", "page", "at_fault", "cause", "source", "kind", "kinds", "when", "case")}; number = np.argsort(g["case"], kind="stable"); place = np.empty(len(number), dtype=int); place[number] = np.arange(len(number)); o = np.lexsort((g["source"], place[g["page"]]))
        g["fact"] = g["fact"].astype(float); s = D.System(n, g["fact"][o][:, :18], place[g["page"]][o], g["cause"][o], g["source"][o], np.zeros((len(o), 1)), g["kind"][number], g["kinds"], g["when"][number], g["case"][number], {}, ("none",))
        P[n] = R.Pages(s, np.c_[np.zeros((len(o), 21)), g["fact"][o][:, 18:27]], number, np.array([k.rsplit("|", 1)[1] for k in s.kinds])[s.unit], [set(s.source[(s.question == i) & s.cause]) for i in range(s.n)])
        FIRST[n], TRUE[n], FIXED[n] = first_incidents(s), g["at_fault"][o], {"equal points": share((s.fact @ START)[:, None], s.question)[:, 0]}


def load(files: str, shas: str, raw: str) -> None:
    if files.endswith(".npz"): return load_final(files, shas)
    F = dict(zip(files.split(","), shas.split(","))); P.update(R.pages(F)); z = {}
    if raw.endswith(".npz.xz"): z = np.load(io.BytesIO(lzma.decompress(open(raw, "rb").read()))); S = D.load(F, 60)
    elif raw:
        import raw_rows as W
        S, x = D.load(F, 60), {}
        for f in raw.split(","): x.update(json.loads(lzma.decompress(open(f, "rb").read())))
    for k, p in list(P.items()):
        FIRST[k] = first_incidents(p.s); TRUE[k] = p.s.cause; P[k] = p = replace(p, s=replace(p.s, cause=louder(p.s)))
        FIXED[k] = {"equal points": share((p.s.fact @ START)[:, None], p.s.question)[:, 0], **{f"rule: {r}": p.s.rule[:, list(p.s.rules).index(r)] for r in ("largest deviation first", "most severe first", "look-back window")}}
        if not raw: continue
        s = S[k]; name = k.replace(" ", "_")
        if raw.endswith(".npz.xz"):
            if name not in getattr(z, "files", []): continue
            v = z[name] / 100.0
        elif all(c in x for c in s.case): w = W.values(s, x, "entry"); v = np.stack([np.log1p(np.clip(w[f"{m}, {t} s, value"], 0, 1e6)) for t in W.SPANS for m in W.METHODS], 1)
        else: continue
        number = np.argsort(s.case, kind="stable"); place = np.empty(s.n, dtype=int); place[number] = np.arange(s.n); o = np.lexsort((s.source, place[s.question])); P[k] = replace(p, more=np.c_[p.more, v[o]])
        if not raw.endswith(".npz.xz"): FIXED[k] |= {n: x[o] for n, x in w.items()}
        else: FIXED[k] |= {f"{m}, {t} s, value": v[o][:, 3 * a + b] for a, t in enumerate((60, 120, 300)) for b, m in enumerate(("BARO", "N-Sigma", "CIE"))}


def show(d: pd.DataFrame) -> None:
    d = d[np.isclose(d.alpha, 0.10)]; g = d.groupby(["method", "system"])[["lines", "caught"]].mean().unstack(); w = g["lines"].copy(); k = list(w.columns); w["mean"] = np.exp(np.log(w[k]).mean(axis=1)); ref = "points | 18"
    if ref in w.index: w["to points"] = np.exp(np.log(w[k] / w.loc[ref, k]).mean(axis=1))
    w["caught"] = g["caught"].mean(axis=1); z = d[d["first"]].groupby(["method", "system"]).caught.mean().unstack(); w["first missed"], w["most"] = 1 - z.mean(axis=1), 1 - z.min(axis=1); pd.set_option("display.width", 250); print(w.sort_values("mean").round(2).to_string(), flush=True)


def main() -> None:
    q = argparse.ArgumentParser(); q.add_argument("--files", required=True); q.add_argument("--shas", required=True); q.add_argument("--raw", default=""); q.add_argument("--rivals", default="points | 18"); q.add_argument("--systems", default=""); q.add_argument("--folds", type=int, default=5); q.add_argument("--seed", default="page"); q.add_argument("--first", action="store_true", help="new pages: only the first one of every kind"); q.add_argument("--pages", type=int, default=0, help="at most so many pages of a system, drawn by the hash of the incident's name"); q.add_argument("--jobs", type=int, default=8); q.add_argument("--out", default="out"); a = q.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    if os.path.exists("CODE_HASH.json"): e = json.load(open("CODE_HASH.json")); bad = [k for k, v in e.items() if hashlib.sha256(open(k, "rb").read()).hexdigest() != v]; print("code hashes:", len(e) - len(bad), "PASS", len(bad), "FAIL", bad, flush=True); assert not bad
    load(a.files, a.shas, a.raw); keys = [k for k, p in P.items() if len(p.s.kinds) >= 10 and (not a.systems or k in a.systems.split(","))]; names = [tuple(x.strip() for x in (n if "|" in n else n + "|18").split("|")) for n in a.rivals.split(";")]; todo = []
    for k in keys:
        s = P[k].s; pick = sorted(np.flatnonzero(FIRST[k]) if a.first else range(s.n), key=lambda i: hashlib.sha256(f"{a.seed} {s.case[i]}".encode()).hexdigest())[:a.pages or s.n]; todo += [(k, i, n, f, a.folds) for i in pick for n, f in names]
    size = lambda x: -(P[x[0]].s.question == x[1]).sum() * FIRST[x[0]].sum(); todo.sort(key=size); rec, took = [], {}; print(len(todo), "pages x rivals", flush=True)                       # noqa: E731
    with get_context("fork").Pool(a.jobs) as pool:
        for j, (r, n, sec) in enumerate(pool.imap_unordered(one, todo, chunksize=1), 1):
            rec += r; took[n] = took.get(n, 0.0) + sec
            if j % 2000 == 0 or j == len(todo): print(f"{j}/{len(todo)} {(time.time() - t0) / 60:.1f} min", flush=True); pd.DataFrame(rec).to_csv(f"{a.out}/full_rivals.csv.xz", index=False)
    d = pd.DataFrame(rec).sort_values(["system", "question", "method", "alpha"], ignore_index=True); d.to_csv(f"{a.out}/full_rivals.csv.xz", index=False); print("seconds of CPU:", {" | ".join(n): round(x) for n, x in took.items()}, flush=True); show(d)
    json.dump(dict(minutes=round((time.time() - t0) / 60, 1), folds=a.folds, pages=a.pages, rivals=a.rivals, files=dict(zip(a.files.split(","), a.shas.split(",")))), open(f"{a.out}/result.json", "w"), indent=1)


if __name__ == "__main__":
    main()

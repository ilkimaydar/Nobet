"""Rivals that learn at home, on the systems of the plan of the second test: same alarm files, same pages, same closed incidents, same exact list as our method.

One fixed setting per rival, nothing tuned at home. The list is the design step's `homelist.home.chance`; rows have the columns of his run_e.py, so that his
report_e.py reads them. Pages stand in the order of the incident's name, lines in the order of the source's name: a model depends on the set of
closed incidents only.

Pair models. For the exact list the value of kind j must come from the same model when i is new and j left out as when j is new and i left out.
With one kind per bundle (every system with at most --most kinds) this is the design step's rule word for word. For more kinds one model is made per pair of
BUNDLES of kinds, fixed by a hash of the kind's name, and used for every i, j of the two bundles; it has seen neither i nor j. The proof is the same:
take the missed unit with the largest best value; every other missed unit j reached, under the model of that pair, at most its own best value, hence at
most this largest one, so all of them are counted, and at most alpha (n + 1) units can be missed.

Parts  kind   every kind once new, all others closed            curve  K random kinds closed (his draws), the others new
       left   the kinds of the new incident's service left out, against histories of the same size
       time   in the order of the clock, with the kinds and with the incidents as units, and the union of the two lists (our method reads the union)
python3 rivals_e.py --files a.bin,b.bin --shas s,s --parts kind,curve --jobs 8 [--rivals "name;name"] [--systems a25] [--draws 12]"""
from __future__ import annotations
import argparse, hashlib, itertools, json, os, sys, time
from dataclasses import dataclass, replace
from multiprocessing import get_context
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import data as D
import run_e as E
from homelist.facts import CAP, PULL, SCALE, START
from homelist.home import TIE, Closed, chance, learn, share
from homelist.recordings import SIGNALS, Alarms, Questions, first_alarm, near
from homelist.table import order_in, pairs

MORE = [f"{k}: 1/place" for k in SIGNALS] + [f"{k}: log deviation" for k in SIGNALS[:8]] + ["log(1 + alarms within 60 s)", "1/order of strength", "share of all strength", "log(services near)"]


# ------------------------------------------------------------------ pages
@dataclass(frozen=True)
class Pages:
    """A System of the design step, pages by name of the incident, lines by name of the source; `more`: 21 further facts of a line"""
    s: D.System
    more: np.ndarray
    number: np.ndarray         # per page: its number in the design step's System
    type: np.ndarray           # per page: type of fault
    root: list                 # per page: names of the services at fault that have a line

    def rows(self, keep: np.ndarray) -> np.ndarray: return np.flatnonzero(keep[self.s.question])


def further(files: dict[str, str], wait: int) -> dict[str, np.ndarray]:
    """The 21 further facts in the order of the lines of D.load; all known at the time of reading, none from the past of a service."""
    out: dict[str, list] = {}
    for path, sha in files.items():
        a = Alarms.load(path, sha)
        for key in sorted(set(D.key_of(a.cases)) - {""}):
            if key.split()[-1] not in D.ENTRY: continue
            q = first_alarm(a, np.flatnonzero(D.key_of(a.cases) == key), D.ENTRY[key.split()[-1]]); sp = near(a, q, wait).spoke()
            t = near(a, Questions(q.case[sp], q.time[sp], q.asked_by[sp]), wait); of, qq, _ = pairs(t)
            m, k, gap, size = len(qq), len(SIGNALS), np.abs(t.age), np.minimum(t.size, CAP)
            A, B, L = np.zeros((m, k)), np.zeros((m, k)), np.zeros((m, 8))
            np.maximum.at(A, (of, t.kind), 1.0 + 3.0 * np.log(size / 4.0) / np.log(CAP / 4.0)); np.maximum.at(B, (of, t.kind), 1.0 / (order_in(t.question.astype(np.int64) * k + t.kind, gap, -size) + 1.0))
            w = t.kind < 8; np.maximum.at(L, (of[w], t.kind[w]), np.log(np.clip(t.size[w], 4.0, 1e6) / 4.0))
            total = A.sum(1); per = np.bincount(qq, weights=total, minlength=t.n)
            out.setdefault(key, []).append(np.concatenate([B, L, np.stack([np.log1p(np.bincount(of, weights=gap <= 60, minlength=m)), 1.0 / (order_in(qq, -total) + 1), total / per[qq], np.log(np.bincount(qq, minlength=t.n))[qq]], 1)], 1))
    return {k: np.concatenate(v) for k, v in out.items()}


def pages(files: dict[str, str], wait: int = 60) -> dict[str, Pages]:
    more, out = further(files, wait), {}
    for key, s in D.load(files, wait).items():
        assert len(more[key]) == len(s.question), key
        number = np.argsort(s.case, kind="stable"); place = np.empty(s.n, dtype=int); place[number] = np.arange(s.n)
        o = np.lexsort((s.source, place[s.question]))
        t = replace(s, fact=s.fact[o], question=place[s.question][o], cause=s.cause[o], source=s.source[o], rule=s.rule[o], unit=s.unit[number], when=s.when[number], case=s.case[number])
        out[key] = Pages(t, more[key][o], number, np.array([k.rsplit("|", 1)[1] for k in s.kinds])[t.unit], [set(t.source[(t.question == i) & t.cause]) for i in range(s.n)])
    return out


# ------------------------------------------------------------------ rivals: (closed pages) -> function that values the lines of any pages; "share" or "raw"
class Hist:
    """closed incidents: rows in the fixed order"""
    def __init__(self, P: Pages, keep: np.ndarray, unit: np.ndarray | None = None):
        r = P.rows(keep); s = P.s
        self.P, self.keep, self.r, self.y = P, keep, r, s.cause[r]
        self.q = np.unique(s.question[r], return_inverse=True)[1]; self.n = int(keep.sum()); self.type, self.kind = P.type[keep], (s.unit if unit is None else unit)[keep]

    def x(self, facts): return table(self.P, self.r, facts)


def table(P: Pages, r: np.ndarray, facts: str) -> np.ndarray:
    return P.s.fact[r] if facts == "18" else np.c_[P.s.fact[r], P.more[r]]


def points(H, facts="18"):
    if facts == "18": w = learn(Closed(H.x("18"), H.q, H.y, H.kind), START, PULL); return lambda r: H.P.s.fact[r] @ w
    X = H.x(facts); sd = np.r_[np.ones(len(START)), np.maximum(X[:, len(START):].std(0), 1e-3)]
    w = learn(Closed(X / sd, H.q, H.y, H.kind), np.r_[START, np.zeros(X.shape[1] - len(START))], PULL); return lambda r: (table(H.P, r, facts) / sd) @ w


def _odds(p, P, r):
    p = np.clip(p, 0.002, 0.998); return np.log(p / (1 - p)) + 1e-6 * P.s.fact[r][:, :9].sum(1)                      # as in the design step's forest.py


def _yes(m, X): return m.predict_proba(X)[:, list(m.classes_).index(True)] if True in m.classes_ else np.zeros(len(X))


def forest(H, facts="18"):
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced_subsample", random_state=0, n_jobs=1).fit(H.x(facts), H.y)
    return lambda r: _odds(_yes(m, table(H.P, r, facts)), H.P, r)


def per_type(H, tree: bool, facts):
    """one model per type of fault, worth = largest chance over the types (baselines of DejaVu, FSE 2022); types seen once or twice share one model"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    X = H.x(facts); u, c = np.unique(H.type, return_counts=True); f = np.where(np.isin(H.type, u[c >= 3]), H.type, "rare")[H.q]; M = []
    for x in np.unique(f):
        y = H.y & (f == x)
        if y.any(): M.append((DecisionTreeClassifier(min_samples_leaf=2, class_weight="balanced", random_state=0) if tree else RandomForestClassifier(50, min_samples_leaf=2, class_weight="balanced_subsample", random_state=0, n_jobs=1)).fit(X, y))
    return lambda r: _odds(np.max([_yes(m, table(H.P, r, facts)) for m in M], axis=0), H.P, r)


def lambdamart(H, facts="18", trees=120, leaves=8, least=20):
    import lightgbm as lgb
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=trees, learning_rate=0.06, num_leaves=leaves, min_child_samples=least, reg_lambda=5.0, random_state=0, n_jobs=1, verbose=-1, deterministic=True, force_row_wise=True).fit(H.x(facts), H.y.astype(int), group=np.bincount(H.q))
    return lambda r: m.predict(table(H.P, r, facts)) + 1e-6 * H.P.s.fact[r][:, :9].sum(1)


def boosting(H, facts="18"):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.08, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=5.0, early_stopping=False, random_state=0).fit(H.x(facts), H.y)
    return lambda r: m.decision_function(table(H.P, r, facts)) + 1e-6 * H.P.s.fact[r][:, :9].sum(1)


def logistic(H, facts="18"):
    from sklearn.linear_model import LogisticRegression
    X = H.x(facts); mu, sd = X.mean(0), np.maximum(X.std(0), 1e-3); m = LogisticRegression(C=0.05, max_iter=400).fit((X - mu) / sd, H.y)
    return lambda r: m.decision_function((table(H.P, r, facts) - mu) / sd)


def dense(H, facts="18"):
    """small network without a graph (the idea of DiagMLP, arXiv 2501.02766): 16 hidden units, five networks, faulty lines shown more often"""
    from sklearn.neural_network import MLPClassifier
    X = H.x(facts); mu, sd = X.mean(0), np.maximum(X.std(0), 1e-3); Z = np.clip((X - mu) / sd, -6, 6); k = max(1, int(round((~H.y).sum() / max(H.y.sum(), 1) / 2))); i = np.r_[np.arange(len(Z)), np.repeat(np.flatnonzero(H.y), k - 1)]
    M = [MLPClassifier((16,), alpha=1.0, learning_rate_init=0.01, max_iter=60, batch_size=min(64, len(i)), random_state=j).fit(Z[i], H.y[i]) for j in range(5)]
    return lambda r: _odds(np.mean([_yes(m, np.clip((table(H.P, r, facts) - mu) / sd, -6, 6)) for m in M], axis=0), H.P, r)


def nearest_services(H, facts="18"):
    """more like past culprits or like past bystanders: ratio of two kernel densities, width 0.3 of the median distance"""
    from scipy.spatial.distance import cdist
    X = H.x(facts); a, b = X[H.y], X[~H.y]; med = max(float(np.median(cdist(X[:400], b, "cityblock"))), 1e-6) * 0.3
    f = lambda d: np.log(np.mean(np.exp(-(d - d.min(1, keepdims=True)) / med), 1)) - d.min(1) / med                              # noqa: E731
    return lambda r: f(cdist(table(H.P, r, facts), a, "cityblock")) - f(cdist(table(H.P, r, facts), b, "cityblock"))


def _roots(H): return [H.P.root[i] for i in np.flatnonzero(H.keep)]


def past_only(H):
    """how often each service was at fault among the closed incidents; the strength of its alarms only separates equal counts"""
    n = {}
    for x in _roots(H):
        for v in x: n[v] = n.get(v, 0) + 1
    return lambda r: np.array([n.get(v, 0) for v in H.P.s.source[r]], dtype=float) + 1e-3 * H.P.s.fact[r][:, :9].sum(1)


def similar_pages(H):
    """closed incidents vote for their faulty service, the more similar their page the louder (case-based baselines JSS'20 and iSQUAD of DejaVu); plus strength"""
    s, names = H.P.s, {v: i for i, v in enumerate(np.unique(H.P.s.source))}; col = np.array([names[v] for v in s.source]); A = s.fact[:, :9] * SCALE[:9]

    def vectors(r):
        q, i = np.unique(s.question[r], return_inverse=True); V = np.zeros((len(q), len(names), 9)); V[i, col[r]] = A[r]; return V.reshape(len(q), -1), i
    V, _ = vectors(H.r); root = np.zeros((len(V), len(names)))
    for i, x in enumerate(_roots(H)):
        for v in x: root[i, names[v]] = 1.0

    def value(r):
        from scipy.spatial.distance import cdist
        W, i = vectors(r); d = cdist(W, V, "cityblock") / np.maximum(W.sum(1)[:, None] + V.sum(1)[None, :], 1e-9); w = np.exp(-(d - d.min(1, keepdims=True)) / 0.05); w /= w.sum(1, keepdims=True)
        return np.log((w @ root)[i, col[r]] + 0.5 / (len(V) + 1)) + A[r].sum(1)
    return value


# name: (maker, how its values are read, bundles at most). "knows who failed": it may learn which services fail
MOST, FEW = 40, 12                                                                         # more kinds than MOST: Train Ticket (126) and AIOps 2025; FEW for the two slow rivals
SLOW = "points, share, bundles as for the slow rivals"                                       # the row beside which the two slow rivals may stand
RIVALS = {
    "points, share (the paper's method)": (points, "share", MOST), "forest": (forest, "raw", MOST), "forest, 39 facts": (lambda H: forest(H, "39"), "raw", MOST),
    "LambdaMART": (lambdamart, "share", MOST), "LambdaMART, 39 facts": (lambda H: lambdamart(H, "39"), "share", MOST), "LambdaMART, small trees": (lambda H: lambdamart(H, "18", 200, 4, 5), "share", MOST),
    "boosted trees": (boosting, "share", MOST), "points, 39 facts": (lambda H: points(H, "39"), "share", MOST), "logistic regression": (logistic, "share", MOST), "nearest past services": (nearest_services, "share", MOST),
    "decision tree per type of fault": (lambda H: per_type(H, True, "18"), "raw", MOST), "random forest per type of fault": (lambda H: per_type(H, False, "39"), "raw", FEW), "small dense network": (dense, "share", FEW), SLOW: (points, "share", FEW),
    "past failures only (knows who failed)": (past_only, "raw", MOST), "similar past incidents (knows who failed)": (similar_pages, "raw", MOST)}
# the same models, their values read the other way
SAME = {"forest, share": "forest", "forest, 39 facts, share": "forest, 39 facts", "LambdaMART, raw": "LambdaMART", "boosted trees, raw": "boosted trees", "nearest past services, raw": "nearest past services", "random forest per type of fault, share": "random forest per type of fault"}
# mean of the two shares
MEANS = {"mean of forest and points": ("forest", "points, share (the paper's method)"), "mean of LambdaMART and points": ("LambdaMART", "points, share (the paper's method)"), "mean of LambdaMART and forest": ("LambdaMART", "forest")}
MANY = 12                                                                                  # bundles in the order of time and for a service left out, where every page has its own history
MAIN = ("points, share (the paper's method)", "forest", "LambdaMART", "forest, 39 facts", "points, 39 facts", "past failures only (knows who failed)")
TIMED = MAIN[:3] + MAIN[-1:]                                                               # in the order of time and for a service left out: one program each
P: dict[str, Pages] = {}


def read_as(how: str, u: np.ndarray, question: np.ndarray) -> np.ndarray: return share(u[:, None], question)[:, 0] if how == "share" else u


def bundle(names, g: int) -> np.ndarray:
    """number of the bundle of each kind, from a hash of its name; g = 0: every kind its own"""
    if g == 0 or g >= len(names): return np.arange(len(names))
    o = np.argsort([hashlib.sha256(str(n).encode()).hexdigest() for n in names]); b = np.empty(len(names), dtype=int); b[o] = np.arange(len(names)) % g; return b


def pair(a):
    """values of all lines of the bundles A and B under the model that has seen neither"""
    key, name, A, B = a; make, _, g = RIVALS[name]; p = P[key]; b = bundle(p.s.kinds, g)[p.s.unit]; mine = (b == A) | (b == B)
    r = p.rows(mine); return A, B, r, np.asarray(make(Hist(p, ~mine))(r), dtype=np.float64)


def reached(p: Pages, v: np.ndarray) -> np.ndarray:
    out = np.full(p.s.n, -np.inf); np.maximum.at(out, p.s.question[p.s.cause], v[p.s.cause]); return out


def every_kind(key: str, V: dict, name: str, g: int, how: str) -> list[dict]:
    """V[(A, B)] = (rows, values): lists for every kind as the new one, from the pair models. how: share, raw, or done (already read)"""
    p = P[key]; s, bk = p.s, bundle(p.s.kinds, g); n, G = len(s.kinds), bk.max() + 1; V = {c: (r, read_as(how, v, s.question[r])) for c, (r, v) in V.items()}
    T = np.full((len(s.question), G), np.nan)                                               # value of each line under the model of (own bundle, B)
    for (A, B), (r, v) in V.items():
        x = bk[s.unit[s.question[r]]]; T[r[x == A], B] = v[x == A]; T[r[x == B], A] = v[x == B]
    rec, R = [], np.stack([reached(p, T[:, b]) for b in range(G)], 1)
    for u in range(n):
        new = s.unit == u; r, A = p.rows(new), bk[u]; use = np.unique(bk[np.arange(n) != u])
        top = np.max(T[r][:, use], axis=1); old = ~new
        out = {name: chance(top, R[old, A], s.unit[old]), name + ", plain way": chance(T[r, A], R[old, A], s.unit[old])}
        rec += number(E.rows(s, new, out, closed_kinds=n - 1), p)
    return rec


def number(rec: list[dict], p: Pages) -> list[dict]: return [x | {"question": int(p.number[x["question"]])} for x in rec]


def hashed(name: str, g: int) -> int: return int(hashlib.sha256(str(name).encode()).hexdigest(), 16) % g


def history(key: str, old: np.ndarray, new: np.ndarray, names, most: int, incidents: bool = False) -> dict[str, np.ndarray]:
    """Chances of the lines of the new pages from the closed pages `old`. Units: the kinds, or the incidents. Up to `most` closed units every unit is its own
    bundle; above it a unit's bundle comes from the hash of its name alone. A new unit u of bundle A gets the models without A and B, for every bundle B
    of closed units, and closed unit j the value under the model without A and its own bundle: the same model that u gets when j is the new one, so the
    promise is exact. A unit that is closed already (a known kind) gets the models without B, as in the design step's program; for it the kinds promise nothing."""
    p, out = P[key], {}; s = p.s; unit = np.arange(s.n) if incidents else s.unit; label = s.case if incidents else s.kinds
    closed = np.unique(unit[old]); b = np.arange(len(label)) if len(closed) <= most else np.array([hashed(n, most) for n in label]); B = np.unique(b[closed]); r = p.rows(new); where = np.full(len(s.question), -1); where[r] = np.arange(len(r))
    for name in names:
        make, how, _ = RIVALS[name]; seen: dict = {}; got = np.zeros(len(r))

        def model(left: np.ndarray):
            """values of all lines under the model of the closed pages whose unit is not in `left`"""
            k = left.tobytes()
            if k not in seen:
                gone = np.isin(unit, left); f = make(Hist(p, old & ~gone, unit)); v = np.full(len(s.question), -np.inf); x = p.rows((old & gone) | new); v[x] = read_as(how, f(x), s.question[x]); seen[k] = (v, reached(p, v))
            return seen[k]
        for u in np.unique(unit[new]):
            mates = np.zeros(0, dtype=closed.dtype) if u in closed else closed[b[closed] == b[u]]; T, top, mine = np.full(s.n, -np.inf), np.full(len(r), -np.inf), p.rows(new & (unit == u))
            for k in B:
                own = closed[b[closed] == k]; v, best = model(np.union1d(mates, own)); m = old & np.isin(unit, own); T[m] = best[m]; top[where[mine]] = np.maximum(top[where[mine]], v[mine])
            got[where[mine]] = chance(top[where[mine]], T[old], unit[old])
        out[name] = got
    return out


def part_curve(a) -> list[dict]:
    key, K, j = a; p = P[key]; s = p.s; old = np.isin(s.unit, np.random.default_rng([K, j]).permutation(len(s.kinds))[:K])
    d = pd.DataFrame(E.rows(s, ~old, history(key, old, ~old, MAIN, 10 ** 6), (0.10,))); g = d.groupby(["method", "kind"])[["lines", "caught"]].mean().reset_index(); m = g.groupby("method")[["lines", "caught"]].mean().reset_index().assign(kind=-1)
    return pd.concat([m, g]).assign(system=key, closed_kinds=K, draw=j).round(5).to_dict("records")


def part_left(a) -> list[dict]:
    """histories as in run_e.part_left"""
    key, u, what, draw = a; p = P[key]; s = p.s; part = np.array([k.rsplit("|", 1)[0] for k in s.kinds]); gone = np.array([bool(set(x.split("|")) & set(part[u].split("|"))) for x in part])
    if what.endswith("control"):
        rng, m, free = np.random.default_rng([u, draw]), gone.sum() - 1, np.flatnonzero(~gone); gone = np.zeros(len(part), dtype=bool); gone[u] = True; gone[rng.permutation(free)[:m]] = True
    if (~gone).sum() < 9: return []
    new = s.unit == u; return number(E.rows(s, new, history(key, ~gone[s.unit], new, TIMED, MANY), (0.10,), history=what, draw=draw, closed_kinds=int((~gone).sum())), p)


def part_time(a) -> list[dict]:
    key, i, delay = a; p = P[key]; s = p.s; old = s.when + delay < s.when[i]; kinds = len(np.unique(s.unit[old]))
    if kinds < 9: return []
    new = np.arange(s.n) == i; A, B = history(key, old, new, TIMED, MANY), history(key, old, new, TIMED, MANY, incidents=True); out = {**{n + ", kinds": v for n, v in A.items()}, **{n + ", incidents": v for n, v in B.items()}, **{n: np.maximum(A[n], B[n]) for n in A}}
    return number(E.rows(s, new, out, (0.10,), delay=delay, closed_kinds=kinds, closed=int(old.sum()), known=bool(s.unit[i] in s.unit[old])), p)


def work(a): return globals()["part_" + a[0]](a[1])


def main() -> None:
    q = argparse.ArgumentParser(); q.add_argument("--files", required=True); q.add_argument("--shas", required=True); q.add_argument("--out", default="out"); q.add_argument("--jobs", type=int, default=8); q.add_argument("--parts", default="kind"); q.add_argument("--systems", default=""); q.add_argument("--rivals", default=""); q.add_argument("--draws", type=int, default=12); q.add_argument("--sizes", default="9,12,20,30,60"); q.add_argument("--wait", type=int, default=60); q.add_argument("--most", type=int, default=MOST, help="bundles at most in the part kind"); q.add_argument("--few", type=int, default=FEW, help="the same for the slow rivals"); q.add_argument("--many", type=int, default=0, help="the same for time and left"); q.add_argument("--minutes-too", action="store_true")
    a = q.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); D.SPANS_ONLY = not a.minutes_too
    RIVALS.update({n: (f, how, a.few if g == FEW else a.most) for n, (f, how, g) in RIVALS.items()})
    if a.many: globals()["MANY"] = a.many
    if os.path.exists("CODE_HASH.json"):
        e = json.load(open("CODE_HASH.json")); bad = [k for k, v in e.items() if hashlib.sha256(open(k, "rb").read()).hexdigest() != v]; print("code hashes:", len(e) - len(bad), "PASS", len(bad), "FAIL", bad, flush=True); assert not bad
    P.update(pages(dict(zip(a.files.split(","), a.shas.split(","))), a.wait)); keys = [k for k, p in P.items() if len(p.s.kinds) >= 10 and (not a.systems or k in a.systems.split(","))]
    print({k: (P[k].s.n, len(P[k].s.kinds), len(P[k].s.question)) for k in keys}, flush=True); names = [n for n in RIVALS if not a.rivals or n in a.rivals.split(";")]; ctx = get_context("fork")
    if "kind" in a.parts.split(","):
        jobs = [(k, n, A, B) for k in keys for n in names for G in [bundle(P[k].s.kinds, RIVALS[n][2]).max() + 1] for A, B in itertools.combinations_with_replacement(range(G), 2)]
        jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))]; V, rec, took = {}, [], {}
        with ctx.Pool(a.jobs) as pool:
            for i, (j, (A, B, r, v), sec) in enumerate(pool.imap_unordered(_pair, jobs, chunksize=4), 1):
                V.setdefault(j[:2], {})[A, B] = (r, v); took[j[1]] = took.get(j[1], 0.0) + sec
                if i % 5000 == 0 or i == len(jobs): print(f"pair models {i}/{len(jobs)} {(time.time() - t0) / 60:.1f} min", flush=True)
        for k in keys:
            sq = P[k].s.question
            for n in names: rec += every_kind(k, V[k, n], n, RIVALS[n][2], RIVALS[n][1])
            for n, x in SAME.items():
                if (k, x) in V: rec += every_kind(k, V[k, x], n, RIVALS[x][2], "raw" if RIVALS[x][1] == "share" else "share")
            for n, (x, y) in MEANS.items():
                if (k, x) in V and (k, y) in V: rec += every_kind(k, {c: (r, 0.5 * read_as("share", v, sq[r]) + 0.5 * read_as("share", V[k, y][c][1], sq[r])) for c, (r, v) in V[k, x].items()}, n, RIVALS[x][2], "done")
            for n in RULES if not a.rivals else (): rec += number([z for u in range(len(P[k].s.kinds)) for z in E.rows(P[k].s, P[k].s.unit == u, {n: rule_chance(P[k], n, P[k].s.unit != u, P[k].s.unit == u)}, closed_kinds=len(P[k].s.kinds) - 1)], P[k])
        pd.DataFrame(rec).sort_values(["system", "question", "method", "alpha"], ignore_index=True).to_csv(f"{a.out}/kind.csv.xz", index=False); print("seconds of CPU:", {n: round(x) for n, x in took.items()}, flush=True)
        d = pd.DataFrame(rec); d = d[d.alpha == 0.10]; show(d)
    for part in [x for x in a.parts.split(",") if x != "kind"]:
        todo = {"curve": [(k, K, j) for k in keys for K in map(int, a.sizes.split(",")) if K <= len(P[k].s.kinds) - 3 for j in range(a.draws)], "left": [(k, u, w, d) for k in keys for u in range(len(P[k].s.kinds)) for w in ("service", "service control") for d in range(2 if w.endswith("control") else 1)],
                "time": [(k, i, 1200) for k in keys if not k.startswith("re") for i in range(P[k].s.n)]}[part]
        with ctx.Pool(a.jobs) as pool: r = pd.DataFrame([x for y in pool.imap_unordered(work, [(part, todo[i]) for i in np.random.default_rng(0).permutation(len(todo))]) for x in y])
        r.to_csv(f"{a.out}/{part}.csv.xz", index=False); print(part, len(todo), "jobs", len(r), "rows", round((time.time() - t0) / 60, 1), "min", flush=True)
        if part == "curve": g = r[r.kind == -1].groupby(["method", "closed_kinds", "system"])[["lines", "caught"]].mean().reset_index(); g["l"] = np.log(g.lines); w = g.groupby(["method", "closed_kinds"])[["l", "caught"]].mean(); w["l"] = np.exp(w.l); print(w.rename(columns={"l": "lines"}).unstack().round(2).to_string(), flush=True)
    json.dump(dict(minutes=round((time.time() - t0) / 60, 1), parts=a.parts, files=dict(zip(a.files.split(","), a.shas.split(","))), rivals=names), open(f"{a.out}/result.json", "w"), indent=1)


def _pair(j): t = time.process_time(); x = pair(j); return j, x, time.process_time() - t


RULES = ("nothing learned", "rule: largest deviation first", "rule: most severe first", "rule: look-back window")


def rule_chance(p: Pages, name: str, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    s = p.s; v = share((s.fact @ START)[:, None], s.question)[:, 0] if name == "nothing learned" else s.rule[:, list(s.rules).index(name[6:])]; return chance(v[p.rows(new)], reached(p, v)[old], s.unit[old])


def show(d: pd.DataFrame) -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200); g = d.groupby(["method", "system"])[["lines", "caught"]].mean().unstack(); w = g["lines"].copy(); w["mean"] = np.exp(np.log(w).mean(axis=1)); ref = MAIN[0]
    if ref in w.index: w["to points"] = np.exp(np.log(g["lines"] / g["lines"].loc[ref]).mean(axis=1)); w["worst to points"] = (g["lines"] / g["lines"].loc[ref]).max(axis=1)
    w["caught"], w["least"] = g["caught"].mean(axis=1), g["caught"].min(axis=1); print("\nevery kind once new, exact list and plain way, promise 0.90: lines per page"); print(w.sort_values("mean").round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()

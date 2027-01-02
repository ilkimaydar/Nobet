"""Shared loading of the runs of plans/PLAN_REF2.md, with the study programs of this archive unchanged.
AIOps 2026 (net26) names no licence, so no alarm file of it lies here: NOBET_NET26 names a folder with your own net26*.bin and raw.bin (trimmed). Runs A and D need the
files that hold every alarm (events_<set>_all.bin), which are not kept in data/ for any system: NOBET_ALL_ALARMS names a folder with them. Output goes to NOBET_OUT
(default: out/checks_ref2, not under version control); it holds numbers in place of names."""
import glob, hashlib, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.dont_write_bytecode = True
from types import SimpleNamespace
import numpy as np
import pandas as pd
STUDY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(STUDY, "src"))
sys.path.insert(0, os.path.join(STUDY, "src", "study"))
import data as D
import run_final as R
from homelist.alarms import NEVER
from homelist.facts import PULL, START, lines
from homelist.points import TIE, Units, louder
from homelist.reading import chances, chances_fixed
from homelist.recordings import USER_FACING, Alarms, Questions, first_alarm, near
from homelist.rivals import rules
from homelist.table import pairs

ALPHA, DELAY, LEAST, WAIT, RULE = 0.10, 1200, 9, 60, "largest deviation first"
NOB = os.path.join(STUDY, "data")
NET26 = os.environ.get("NOBET_NET26", "")
ALL = os.environ.get("NOBET_ALL_ALARMS", "")
OUT = os.path.abspath(os.environ.get("NOBET_OUT", os.path.join(STUDY, "out", "checks_ref2")))
os.makedirs(OUT, exist_ok=True)
LAST = ("net26", "rca100", "sock23")
# the files that hold every alarm, as used in the study: name -> (SHA-256, system)
UNTRIMMED = {"events_net26p1_all.bin": ("14c3012e9b4aaee1beaea4e1831e922d759324de25830b237ef857181e0783b4", "net26"),
             "events_net26p2_all.bin": ("c3ccbf01fce8472aa05b0ae2319b9e986c61f6a28b0ca5705c84a274ab88413e", "net26"),
             "events_net26p3_all.bin": ("c36c4c46a2f99317b1294a1ae3ef1776c514450dd20ec030ebcfbe4040c490fc", "net26"),
             "events_rca100_all.bin": ("f9caa5dba58fa04c185123a91f6b562ebbcc984637b752aa2605cb6428d4e628", "rca100"),
             "events_sock23_all.bin": ("4bc8c03724cf85074d5906cfb8fbe2d240ef3e8ad23f1efbd3c2f1bae5575daf", "sock23")}
SYSTEMS = os.path.join(STUDY, "results", "systems")
TABLES_IN = os.path.join(STUDY, "results", "paper")
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()


def load(group="all"):
    """The twenty systems with the 27 facts, as in the added checks of the upgrade (same files)."""
    out = {}
    if group in ("all", "seen"):
        files = [f for f in sorted(glob.glob(f"{NOB}/alarms/*.bin")) if not f.endswith(("rca100.bin", "sock23.bin"))]
        raw = [f for f in sorted(glob.glob(f"{NOB}/scores/*.bin")) if not f.endswith("last_test.bin")]
        out |= D.load({f: sha(f) for f in files}, raw, wait=WAIT)
    if group in ("all", "last"):
        files = [f"{NOB}/alarms/rca100.bin", f"{NOB}/alarms/sock23.bin"]
        raw = [f"{NOB}/scores/last_test.bin"]
        if NET26:
            files += glob.glob(os.path.join(NET26, "net26*.bin"))
            raw += [os.path.join(NET26, "raw.bin")]
        files = sorted(files, key=os.path.basename)
        out |= D.load({f: sha(f) for f in files}, raw, wait=WAIT)
    return out


def untrimmed():
    """The systems of the last test from the files that hold every alarm: one Alarms object per system (files joined, names unified).
    A system runs only if all its files are in NOBET_ALL_ALARMS. A file that you made again may differ in its bytes from the one of the study; the programs then
    say so and go on, and the check of run A against the stored lines decides."""
    assert ALL, "set NOBET_ALL_ALARMS to the folder with events_<set>_all.bin"
    want = {k: [f for f, (_, s) in UNTRIMMED.items() if s == k] for k in LAST}
    have = [f for k in LAST if all(os.path.isfile(os.path.join(ALL, f)) for f in want[k]) for f in want[k]]
    assert have, f"no system is complete in {ALL}"
    parts = {}
    for f in have:
        got = sha(os.path.join(ALL, f))
        if got != UNTRIMMED[f][0]:
            print("note:", f, "is not byte for byte the file of the study", flush=True)
        a = Alarms.load(os.path.join(ALL, f), got)
        key = D.key_of(a.cases)
        for k in sorted(set(key) & set(LAST)):
            parts.setdefault(k, []).append((a, np.flatnonzero(key == k)))
    out = {}
    for k, p in parts.items():
        names = np.unique(np.concatenate([a.names for a, _ in p]))
        case, service, kind, at, size, frames, ids, off = [], [], [], [], [], [], [], 0
        for a, i in p:
            case.append(a.case + off)
            service.append(np.searchsorted(names, a.names)[a.service])
            kind.append(a.kind), at.append(a.at), size.append(a.size), frames.append(a.cases), ids.append(i + off)
            off += len(a.cases)
        cases = pd.concat(frames, ignore_index=True)
        joined = Alarms(np.concatenate(case), np.concatenate(service), np.concatenate(kind), np.concatenate(at), np.concatenate(size), cases, names)
        out[k] = (joined, np.concatenate(ids))
    return out


def case_names(a, case):
    c = a.cases.iloc[case]
    return (c["name"].astype(str) if "name" in c else c.index.astype(str)).to_numpy().astype(str)


def kind_strings(a, case):
    c = a.cases.iloc[case]
    return (c.root.astype(str) + "|" + c.fault.astype(str)).to_numpy().astype(str)


def column(a, name):
    return pd.to_numeric(a.cases[name], errors="coerce").to_numpy(float)


def events(a, key, c):
    """Severity-1 latency or error alarms of entry services in one recording, by time: rows of a."""
    lo, hi = np.searchsorted(a.case, [c, c + 1])
    r = np.arange(lo, hi)
    r = r[np.isin(a.kind[r], USER_FACING) & (a.at[r, 1] < NEVER) & np.isin(a.names[a.service[r]], D.ENTRY[key])]
    return r[np.argsort(a.at[r, 1], kind="stable")]


def stream_begin(a, key, c):
    return -600.0 if key == "net26" else column(a, "first")[c] + 60


def quiet_pages(a, key, c, q):
    """(second, service) of every page of one recording: an entry alarm after q seconds without one, the q seconds inside the stream, and readable."""
    last, begin, out, prev = column(a, "last")[c], stream_begin(a, key, c), [], -np.inf
    for i in events(a, key, c):
        t = a.at[i, 1]
        if t != prev and t - prev > q and t - q >= begin and t + WAIT <= last:
            out.append((int(t), int(a.service[i])))
        prev = t
    return out


def facts_of(a, q: Questions):
    """spoke per page; one row per line: page, facts (18), at fault, cause (the louder one), value of the loudest-first rule."""
    t = near(a, q, WAIT)
    x, of_row = lines(t), pairs(t)[0]
    value = np.full(len(x.question), -np.inf)
    np.maximum.at(value, of_row, rules(t)[RULE])
    cause = louder(x.fact @ START, x.question, x.cause) if x.cause.any() else x.cause.copy()
    return t.spoke(), SimpleNamespace(page=x.question, fact=x.fact, at_fault=x.cause, cause=cause, val=value, n=t.n)


def table_of(a, key, case, time, asked):
    """A record of pages: only those whose cause had raised an alarm when the list was read (keep_all: every page)."""
    case, time, asked = np.asarray(case, int), np.asarray(time, int), np.asarray(asked, int)
    spoke, _ = facts_of(a, Questions(case, time, asked))
    case, time, asked = case[spoke], time[spoke], asked[spoke]
    _, s = facts_of(a, Questions(case, time, asked))
    names, kind = np.unique(kind_strings(a, case), return_inverse=True)
    s.kind, s.when = kind, column(a, "start")[case] + time
    s.case, s.time, s.asked, s.n_kinds = case, time, asked, len(names)
    return s


def article_pages(a, key, ids):
    q = first_alarm(a, ids, D.ENTRY[key])
    read = q.time + WAIT <= column(a, "last")[q.case]
    return q.case[read], q.time[read], q.asked_by[read]


def units(s, pages):
    return R.units(s, pages)


def on(c):
    return c > ALPHA + TIE


def ours(u, fact, start=START):
    return on(chances(u, start, PULL, fact))


def rule_list(s, u, r, value_new):
    return on(chances_fixed(s.val[r][u.cause], value_new))


def geo(pairs_, draws=2000):
    """geometric mean over systems of sum(x) / sum(y), x and y: one entry per kind; 95% interval over kinds drawn within each system"""
    v, d = 0.0, np.zeros(draws)
    for x, y in pairs_:
        x, y = np.asarray(x, float), np.asarray(y, float)
        q = np.random.default_rng(0).integers(0, len(x), (draws, len(x)))
        v += np.log(x.sum() / y.sum()) / len(pairs_)
        d += np.log(x[q].sum(1) / y[q].sum(1)) / len(pairs_)
    return float(np.exp(v)), float(np.exp(np.quantile(d, 0.025))), float(np.exp(np.quantile(d, 0.975)))

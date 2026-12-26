"""Pages for the agent test DC-50: what every extract of a page shows, before any prompt is written. It reads the frozen loader of the study and the alarm files in place.
For every first page of a kind, with all other kinds closed (as in the planned comparison of the last test), one record holds
  names    all parts of the system that stand on any page or were ever faulty, in a random order that is drawn per page
  lines    one per part with an alarm near the page: its name and the words of the line (time of the first alarm, strongest alarm of every signal), the same words in every extract. The words are those of the old
           test (src/agent/make_prompts.py) but for one group: what the alarm rule calls "sockets" also holds network traffic, threads and the state of routing programs, and each is called by its name here
  time     order of the lines by their first alarm;  loud: by the largest deviation (the fixed rule);  ours: by the learned share (weights from the first incidents of the other closed kinds)
  n_ours, n_rule   number of lines that our first list and the rule's list read at a miss rate of 0.10
  cause    the faulty part or parts
python3 -B pages.py GROUP OUT.json        GROUP: last | fresh | dev | rcaeval"""
from __future__ import annotations
import io
import json
import lzma
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import opened_run as O
from homelist.facts import PULL
from homelist.points import TIE, learn
from homelist.reading import chances, chances_fixed
from homelist.alarms import NEVER
from homelist.recordings import CLIENTS, KIND, Alarms, first_alarm, near

ALPHA, SEED = 0.10, 50
RULE = "rule: largest deviation first"
SIGNAL = ("processor use", "memory use", "disk use", "", "response time", "error rate", "request rate up", "request rate down", "metrics")
GROUP3 = {"net": "network traffic", "socket": "open sockets"}                                     # raw names inside the group "sockets"; two systems keep other things under "socket":
OTHER3 = {"net26": {"socket": "routing state"}, "rca100": {"socket": "threads"}}                  # fresh2.py: routes() and RCA_KPI
NOON = 12 * 3600


def clock(second: float) -> str:
    s = int(NOON + second)
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


class Raw:
    """The alarms of one file with the raw name of every signal beside them, in the order of homelist.recordings.Alarms."""

    def __init__(self, path: str) -> None:
        self.a, z = Alarms.load(path, O.sha(path)), np.load(io.BytesIO(lzma.decompress(open(path, "rb").read())))
        names, at = z["kinds"].astype(str)[z["kind"]], np.where(z["s0"].astype(np.int64) == 32767, NEVER, z["s0"].astype(np.int64))
        keep = np.flatnonzero(np.isin(names, list(KIND)) & ~np.isin(z["services"].astype(str)[z["service"]], CLIENTS))
        self.raw = names[keep[np.lexsort((at[keep], z["case"].astype(np.int64)[keep]))]]
        assert len(self.raw) == len(self.a.kind) and all(KIND[r] == k or (KIND[r], k) == (6, 7) for r, k in zip(self.raw.tolist(), self.a.kind.tolist()))

    def near(self, case: int, t: int, wait: int = 60, back: int = 600) -> np.ndarray:
        """raw names of the rows of homelist.recordings.near for one question"""
        k = np.arange(*np.searchsorted(self.a.case, [case, case + 1]))
        return self.raw[k[(self.a.at[k, 0] <= t + wait) & (self.a.at[k, 0] >= t - back)]]


def describe(t, r: np.ndarray, raw: np.ndarray, system: str) -> str:
    """All signals of one part, the strongest alarm of each, in the order in which they began."""
    word = np.array([(OTHER3.get(system, {}).get(x) or GROUP3[x]) if k == 3 else SIGNAL[k] for k, x in zip(t.kind[r].tolist(), raw[r].tolist())])
    said = []
    for w in dict.fromkeys(word[np.argsort(-t.age[r], kind="stable")].tolist()):
        x = t.size[r[word == w]].max()
        n = f"{x:.0f}" if x < 1000 else "over 1000"
        said.append("no metrics arrive any more" if w == "metrics" else f"request rate {n} {w.split()[-1]}" if w.startswith("request rate") else f"{w} {n}")
    return f"since {clock(-t.age[r].max())}: " + ", ".join(said)


def one_page(key: str, s, i: int, files: list[Raw]) -> dict:
    L = np.flatnonzero(s.page == i)
    u, r = O.R.units(s, O.R.firsts(s, np.flatnonzero(s.kind != s.kind[i])))
    rule = s.value[:, s.methods.index(RULE)]
    c, share = chances(u, O.D.START, PULL, s.fact[L]), s.fact[L] @ learn(u, O.D.START, PULL)
    on, on_rule = c > ALPHA + TIE, chances_fixed(rule[r][u.cause], rule[L]) > ALPHA + TIE
    for y in files:
        x = y.a
        name = (x.cases["name"] if "name" in x.cases else x.cases.index.to_series()).astype(str).to_numpy()
        here = np.flatnonzero((O.D.key_of(x.cases) == key) & (name == s.case[i]))
        if len(here):
            break
    q = first_alarm(x, here, O.D.ENTRY[key.split()[-1]])
    t, raw = near(x, q), y.near(int(q.case[0]), int(q.time[0]))
    assert len(q.case) == 1 and len(raw) == len(t.kind)
    src, src_L = x.names[t.source].astype(str), s.source[L].astype(str)
    began = np.array([t.age[src == n].max() for n in src_L])
    loud = np.lexsort((src_L, -rule[L]))
    ours = np.lexsort((src_L, -rule[L], -np.round(share, 9)))                                    # equal shares: the louder one first, then by name
    by_time = np.lexsort((src_L, -began))
    everyone = sorted(set(s.source.astype(str)) | {n for k in s.kinds for n in str(k).split("|")[:-1]})
    order = np.random.default_rng([SEED, int(i), sum(map(ord, key))]).permutation(len(everyone))
    ours_on, rule_on = [int(j) for j in ours if on[j]], [int(j) for j in loud if on_rule[j]]
    assert rule_on == [int(j) for j in loud[: len(rule_on)]], "the rule's list is a beginning of its order"
    return dict(id=f"{key.replace(' ', '-')}-{i:03d}", system=key, page=int(i), kind=str(s.kinds[s.kind[i]]), asked=str(x.names[q.asked_by[0]]), cause=sorted(str(s.kinds[s.kind[i]]).split("|")[:-1]),
                names=[everyone[j] for j in order], lines=[[n, describe(t, np.flatnonzero(src == n), raw, key.split()[-1])] for n in src_L], time=[int(j) for j in by_time], loud=[int(j) for j in loud], ours=[int(j) for j in ours],
                ours_on=ours_on, n_rule=len(rule_on), speaks=sorted(str(n) for n in src_L[s.at_fault[L]]))


def build(group: str, only: set | None = None) -> list[dict]:
    files, raw = O.SETS[group]
    systems, alarms = O.D.load({f: O.sha(f) for f in files}, raw), [Raw(f) for f in files]
    out = []
    for key, s in systems.items():
        if only and key not in only:
            continue
        for i in O.R.firsts(s, np.arange(s.n)):
            if "|" not in str(s.kinds[s.kind[i]]).rsplit("|", 1)[0]:                              # faults at one place only, as in the old test; the last test has no others
                out.append(one_page(key, s, int(i), alarms))
    return out


if __name__ == "__main__":
    group, dest = sys.argv[1:3]
    t0, pages = time.time(), build(group)
    if os.path.exists(dest):
        raise SystemExit(f"{dest} exists; nothing is overwritten")
    json.dump(pages, open(dest, "w"), separators=(",", ":"))
    n = lambda f: round(float(np.mean([f(p) for p in pages])), 2)                                 # noqa: E731
    print(group, len(pages), "pages", round(time.time() - t0, 1), "s;", "lines", n(lambda p: len(p["lines"])), "| ours", n(lambda p: len(p["ours_on"])), "| rule", n(lambda p: p["n_rule"]),
          "| cause on ours", sum(bool(set(p["speaks"]) & {p["lines"][j][0] for j in p["ours_on"]}) for p in pages), "| on rule", sum(bool(set(p["speaks"]) & {p["lines"][j][0] for j in p["loud"][:p["n_rule"]]}) for p in pages))

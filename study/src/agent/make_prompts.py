"""Prompts for a small open model that plays the on-call engineer: same page, same words, one line per service, lines in the order of time;
only the services that it gets to read differ. The answer is one name out of the services of the system.
python3 make_prompts.py --files a.bin,b.bin --raw raw.bin,raw2.bin --pages 8 --out prompts.jsonl --truth truth.csv"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "study"), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import numpy as np
import pandas as pd
import data as D
import run_final as R
from homelist.facts import PULL
from homelist.points import TIE
from homelist.reading import chances, chances_fixed
from homelist.recordings import Alarms, first_alarm, near

WORDS = ("processor use", "memory use", "disk traffic", "open sockets", "response time", "error rate", "request rate", "request rate", "metrics")
SHOP = {"ob": "an online shop", "ss": "a web shop for socks", "tt": "a train ticket service", "hs": "a hotel booking service", "otel-demo": "a web shop for telescopes", "ts": "a train ticket service",
        "a25": "an online shop", "bank": "a bank's payment platform", "isp": "a telecom company's service platform", "market1": "an online shop", "market2": "an online shop",
        "net26": "a company network with eight sites", "rca100": "a web shop for telescopes", "sock23": "a web shop for socks"}
NOON = 12 * 3600


def clock(second: float) -> str:
    s = int(NOON + second)
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def describe(t, r: np.ndarray) -> str:
    """All signals of one service: the strongest alarm of each, in the order in which they began. Direction only for the request rate."""
    said = []
    for k in dict.fromkeys(int(x) for x in t.kind[r[np.argsort(-t.age[r], kind="stable")]]):
        j = r[t.kind[r] == k]
        j = j[np.argmax(t.size[j])]
        x = t.size[j]
        said.append("no metrics arrive any more" if k == 8 else f"{WORDS[k]} {f'{x:.0f}' if x < 1000 else 'over 1000'}{' up' if k == 6 else ' down' if k == 7 else ''}")
    return f"since {clock(-t.age[r].max())}: " + ", ".join(said)


def drawn(s: D.System, pages: int, seed: int) -> np.ndarray:
    """Pages whose fault lies at one place: one page of every kind in a random order, then second pages."""
    rng, one = np.random.default_rng(seed), np.array(["|" not in k.rsplit("|", 1)[0] for k in s.kinds])
    turn = [rng.permutation(np.flatnonzero(s.kind == u))[0] for u in rng.permutation(len(s.kinds)) if one[u]]
    more = [i for i in rng.permutation(s.n) if i not in set(turn) and one[s.kind[i]]]
    return np.array((turn + more)[:pages], dtype=int)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--files"), p.add_argument("--raw"), p.add_argument("--pages", type=int, default=8), p.add_argument("--systems", default=""), p.add_argument("--out"), p.add_argument("--truth"), p.add_argument("--conditions", default="everything,reading list,as many by deviation"), p.add_argument("--seed", type=int, default=12)
    a = p.parse_args()
    files = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in a.files.split(",")}
    systems, alarms = D.load(files, a.raw.split(",")), [Alarms.load(f, s) for f, s in files.items()]
    prompts, truth = [], []
    for key, s in systems.items():
        if a.systems and key not in a.systems.split(","):
            continue
        app, rule = key.split()[-1], s.value[:, s.methods.index("rule: largest deviation first")]
        everyone, shuffle = sorted(set(s.source) | {x for k in s.kinds for x in k.split("|")[:-1]}), np.random.default_rng([a.seed, 1])
        for i in drawn(s, a.pages, a.seed):
            L, (u, r) = np.flatnonzero(s.page == i), R.units(s, R.firsts(s, np.flatnonzero(s.kind != s.kind[i])))
            c = chances(u, D.START, PULL, s.fact[L])
            order, by = L[np.lexsort((-rule[L], -c))], L[np.argsort(-rule[L], kind="stable")]
            n = max(int((c > 0.10 + TIE).sum()), 1)                                              # an empty list shows its first line
            pick = {"nothing": L[:0], "everything": L, "reading list": order[:n], "reading list, best first": order[:n], "as many by deviation": by[:n], "five by deviation": by[:5],
                    "rule with the same promise": L[chances_fixed(rule[r][u.cause], rule[L]) > 0.10 + TIE], "cause only": L[s.at_fault[L]]}
            for x in alarms:
                name = (x.cases["name"] if "name" in x.cases else pd.Series(x.cases.index)).astype(str).to_numpy()
                here = np.flatnonzero((D.key_of(x.cases) == key) & (name == s.case[i]))
                if len(here):
                    break
            q = first_alarm(x, here, D.ENTRY[app])
            t, names = near(x, q), list(everyone)
            shuffle.shuffle(names)
            src = x.names[t.source]
            head = (f"You are the on-call engineer of {SHOP[app]}. It is made of these parts: {', '.join(names)}.\nAt {clock(0)} you were paged, because users see slow or failing requests at {x.names[q.asked_by[0]]}.\n"
                    "Exactly one part is broken and causes this. Parts that depend on it can raise alarms too.\n")
            how = "by how many standard deviations each signal is off its normal value"
            tail = "\nWhich part is broken? Answer with the exact name of one part from the list above and nothing else."
            began = {y: t.age[src == s.source[y]].max() for y in L}
            for k, v in ((k, pick[k]) for k in a.conditions.split(",")):
                v = v if k == "reading list, best first" else np.array(sorted(v, key=lambda y: (-began[y], y)), dtype=int)
                body = "No alarm log is available.\n" if not len(v) else (f"Alarms, the most suspicious part first ({how}):\n" if k == "reading list, best first" else f"Alarms ({how}):\n") + "".join(
                    f"- {s.source[y]}, {describe(t, np.flatnonzero(src == s.source[y]))}\n" for y in v)
                block = f"{key.replace(' ', '-')}-{i:03d}"
                prompts.append(dict(id=f"{block}-{k}", block=block, prompt=head + body + tail, max_new=24))
                truth.append(dict(id=f"{block}-{k}", system=key, question=int(i), kind=int(s.kind[i]), condition=k, services=len(v), offered=len(L), holds_cause=bool(s.at_fault[v].any()) if len(v) else False,
                                  answer="|".join(s.kinds[s.kind[i]].split("|")[:-1]), names="|".join(everyone), characters=len(head + body + tail), log=len(body)))
    with open(a.out, "w") as f:
        f.writelines(json.dumps(z) + "\n" for z in prompts)
    T = pd.DataFrame(truth)
    T.to_csv(a.truth, index=False)
    print(T.groupby("condition").agg(pages=("id", "size"), services=("services", "mean"), holds_cause=("holds_cause", "mean"), characters=("characters", "mean"), log=("log", "mean")).round(2).to_string())
    print(T[T.condition == "everything"].groupby("system").agg(pages=("id", "size"), kinds=("kind", "nunique"), services=("services", "mean"), names=("names", lambda x: len(x.iloc[0].split("|")))).round(1).to_string())
    print(len(T), "prompts,", round(T.characters.sum() / 3.4), "tokens by a rough count")


if __name__ == "__main__":
    main()

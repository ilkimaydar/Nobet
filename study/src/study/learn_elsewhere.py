"""Points from elsewhere: learned on the first incidents of all kinds of the opened systems that run another application. Writes elsewhere.json (weights of the 27 scaled facts per system)."""
import hashlib, json, sys
import numpy as np
import data as D
from homelist.facts import PULL
from homelist.points import Units, learn
APPLICATION = {"ts": "tt", "a25": "ob", "market1": "ob", "market2": "ob", "sock23": "ss", "rca100": "otel-demo"}
app = lambda k: APPLICATION.get(k.split()[-1], k.split()[-1])                                                                     # noqa: E731
files, raws = sys.argv[1].split(","), sys.argv[2].split(",")
S = D.load({f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}, raws)
out = {}
for key in list(S) + ["net26", "sock23", "rca100"]:
    fact, page, cause, n = [], [], [], 0
    for k, s in S.items():
        if app(k) == app(key):
            continue
        o = np.argsort(s.when, kind="stable")
        first = np.sort(o[np.unique(s.kind[o], return_index=True)[1]])
        r = np.isin(s.page, first)
        fact.append(s.fact[r]), cause.append(s.cause[r]), page.append(np.searchsorted(first, s.page[r]) + n)
        n += len(first)
    out[key] = [round(float(x), 6) for x in learn(Units(np.concatenate(fact), np.concatenate(page), np.concatenate(cause)), D.START, PULL)]
    print(key, n, "units", np.round(out[key], 2).tolist())
json.dump(out, open("elsewhere.json", "w"))

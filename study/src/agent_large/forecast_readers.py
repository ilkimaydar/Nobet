"""Forecast, part 4: readers that judge for themselves by a known measure and only choose among the lines shown (no model, no learned share of the page's own system). How often is their choice the cause, by extract?
python3 -B forecast_readers.py"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import opened_run as O, prompts as P, score as S
PAGES = json.load(open(os.environ["DC50_PAGES"])); files, raw = O.SETS["last"]
systems = O.D.load({f: O.sha(f) for f in files}, raw); E = json.load(open(f"{O.L}/elsewhere.json"))
names = ["sum of the strengths", "weights learned elsewhere", "N-Sigma", "CIE", "BARO", "earliest alarm"]; hit = {n: {c: [] for c in "ERLOF"} for n in names}; sysname = []
for p in PAGES:
    s = systems[p["system"]]; L = np.flatnonzero(s.page == p["page"]); at = {str(n): i for i, n in enumerate(s.source[L])}; idx = [at[l[0]] for l in p["lines"]]; sysname.append(p["system"])
    v = {"sum of the strengths": s.fact[L] @ O.D.START, "weights learned elsewhere": s.fact[L] @ np.array(E[p["system"]]), **{n: s.value[L][:, s.methods.index(f"ranker: {n}, 300 s, value")] for n in ("N-Sigma", "CIE", "BARO")}}
    v = {k: x[idx] for k, x in v.items()}; v["earliest alarm"] = -np.argsort(np.argsort(p["time"])).astype(float)
    for k, x in v.items():
        for c in "ERLOF":
            j = P.shown(p, S.CODE[c]); hit[k][c].append(float(p["lines"][max(j, key=lambda q: (x[q], -q))][0] in p["cause"]))
sysname = np.array(sysname)
for k in names:
    h = {c: np.array(hit[k][c]) for c in "ERLOF"}; d = h["L"] - h["R"]; lo, hi = S.interval(d, sysname)
    print(f"{k:28s}", {c: round(100 * h[c].mean(), 1) for c in h}, f"| ours minus rule's list {100 * d.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}], pages that differ {np.mean(d != 0):.2f}", f"| ours minus everything {100 * (h['L'] - h['E']).mean():+.1f}", f"| ours minus as many loudest {100 * (h['L'] - h['F']).mean():+.1f}")

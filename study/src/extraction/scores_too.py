"""the data step's extraction and, in the same run, the scores of BARO, N-Sigma and CIE at the second of every page (nine facts of the method of the plan of the last test).

Nothing of his program is changed: fresh2.py (which itself extends the frozen run.py of the plan of the second test) is imported and called with its own options. After an
incident has been judged, its page is found from its alarms by the design step's rule (first alarm of an asking service, latency or errors, severity 1, 0 to 600 s
after the fault), the same table of values is built once more from the pieces on the disk, and the services are scored as in job DC-43 (rawscores.py: quiet
part ends 60, 120, 300 s before the page, reading 60 s after it). So the recordings are read once, and what this file adds stays as sealed as the rest.
python3 scores_too.py --jobs 8 --half all --sets net26p1 --history 300,1200        writes out/raw_<sets>_<half>.bin beside the files of fresh2.py"""
import hashlib, json, lzma, os, sys
import numpy as np
import pandas as pd
try: import fresh2                                                                                            # labels and readers of the systems of the plan of the last test, put into run.py
except ImportError: fresh2 = None
import run as F
from rawscores import SPANS, service_scores

WAIT, SKIP, PLACE = 60, ("tx-latency", "tx-error", "tx-load", "gone"), "data/scores"
BASE = F.one


def page_of(events, entry):
    """second of the page after the fault, or None: smallest s1 between 0 and 600 among the alarms of an asking service in latency or errors"""
    t = [e[3] for e in events if e[0] in entry and F.KIND.get(e[1], -1) in F.USER_FACING and 0 <= e[3] <= 600]
    return min(t) if t else None


def one(j):
    r = BASE(j)
    if "events" not in r: return r
    try:
        t = page_of(r["events"], F.ENTRY[r["system"]])
        if t is None: return r
        meta, files, _ = j; read = lambda end: [pd.read_parquet(f + end) for f in files if os.path.exists(f + end)]                                                 # noqa: E731
        m, s = read(".metrics"), read(".spans"); m = pd.concat(m, ignore_index=True) if m else pd.DataFrame({"t": [], "name": [], "value": []}); s = pd.concat(s, ignore_index=True) if s else pd.DataFrame({"t": [], "dur": [], "service": [], "err": []})
        d, t0 = F.wide(m, s, meta["lo"], meta["hi"], meta.get("span_file", True)), int(meta["start"])
        x = {str(w): {k: {n: float(f"{v:.6g}") for n, v in y.items()} for k, y in service_scores(d, t0 + t - w, t0 + t + WAIT, unit=lambda n: n.split("@")[0], skip=SKIP).items()} for w in SPANS}
        os.makedirs(PLACE, exist_ok=True); json.dump([r["name"], x], open(f"{PLACE}/{hashlib.sha256(r['name'].encode()).hexdigest()[:24]}.json", "w"))
    except Exception as e:
        os.makedirs(PLACE, exist_ok=True); json.dump([r["name"], f"{type(e).__name__}: {e}"[:300]], open(f"{PLACE}/{hashlib.sha256(r['name'].encode()).hexdigest()[:24]}.json", "w"))
    return r


F.one = one


def collect() -> dict:
    out, bad = {}, []
    for f in sorted(os.listdir(PLACE)) if os.path.isdir(PLACE) else ():
        n, x = json.load(open(f"{PLACE}/{f}"))
        if isinstance(x, str): bad.append(f"{n}: {x}")
        else: out[n] = {"entry": x}
    a = {k: sys.argv[sys.argv.index(k) + 1] for k in ("--sets", "--half") if k in sys.argv}; name = f"out/raw_{a.get('--sets', 'a25').replace(',', '_')}_{a.get('--half', 'none')}.bin"
    b = lzma.compress(json.dumps(dict(sorted(out.items()))).encode(), preset=9); open(name, "wb").write(b); return dict(file=os.path.basename(name), pages=len(out), failed=bad[:40], bytes=len(b), sha256=hashlib.sha256(b).hexdigest())


if __name__ == "__main__":
    rc = F.main(); x = collect(); F.say("scores of the rankers:", json.dumps(x)[:600])
    if os.path.exists("out/result.json"): o = json.load(open("out/result.json")); o["scores"] = x; json.dump(o, open("out/result.json", "w"))
    sys.exit(rc)

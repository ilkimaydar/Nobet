"""BARO, N-Sigma and CIE scores of every service at the second of the page, for the fresh systems of the plan of the second test.

The recordings are read once more with the data step's frozen program (run.py, loaders.py, lookback/, unchanged). Nothing is judged here.
python3 raw_fresh.py questions.json --sets a25,bank --half all --jobs 8      questions.json: name of the incident -> second of the page after the fault
Writes out/raw.bin (xz of json: name -> "entry" -> quiet part ends this many seconds before the page -> method -> service -> score)."""
import argparse, hashlib, json, lzma, os, sys, time
from multiprocessing import get_context
import numpy as np
import pandas as pd
import run as D
from rawscores import SPANS, service_scores

WAIT, SKIP = 60, ("tx-latency", "tx-error", "tx-load", "gone")                    # the kinds that the design step's reader ignores
SIX = lambda v: {k: float(f"{x:.6g}") for k, x in v.items()}                                                                 # noqa: E731


def scores(job):
    (meta, files), t = job
    try:
        m = [pd.read_parquet(f + ".metrics") for f in files if os.path.exists(f + ".metrics")]; s = [pd.read_parquet(f + ".spans") for f in files if os.path.exists(f + ".spans")]
        m = pd.concat(m, ignore_index=True) if m else pd.DataFrame({"t": [], "name": [], "value": []}); s = pd.concat(s, ignore_index=True) if s else pd.DataFrame({"t": [], "dur": [], "service": [], "err": []})
        d, t0 = D.wide(m, s, meta["lo"], meta["hi"], meta.get("span_file", True)), int(meta["start"])
        return meta["name"], {"entry": {str(w): {k: SIX(v) for k, v in service_scores(d, t0 + t - w, t0 + t + WAIT, unit=lambda n: n.split("@")[0], skip=SKIP).items()} for w in SPANS}}, None
    except Exception as e: return meta["name"], None, f"{type(e).__name__}: {e}"[:300]


def main():
    p = argparse.ArgumentParser(); p.add_argument("questions"); p.add_argument("--jobs", type=int, default=8); p.add_argument("--half", default="all"); p.add_argument("--sets", default="a25"); p.add_argument("--every", type=int, default=0, help="test: ask every incident at this second"); a = p.parse_args()
    q = json.load(open(a.questions)) if not a.every else {}; out, bad = {}, []; D.BACK = 1800                                # as in the extraction with a history of 1,200 s
    for d in ("out", "data", "data/pieces"): os.makedirs(d, exist_ok=True)
    with get_context("spawn").Pool(a.jobs, maxtasksperchild=20) as pool:
        for s in a.sets.split(","):
            try: jobs = D.READ[s](a.half, pool, D.LABELS[s]())
            except Exception as e: bad.append((s, f"{type(e).__name__}: {e}"[:300])); D.say(s, "FAILED", bad[-1]); continue
            todo = [(j, a.every or q[j[0]["name"]]) for j in jobs if a.every or j[0]["name"] in q]
            for name, r, e in pool.imap_unordered(scores, todo, chunksize=1):
                if e: bad.append((name, e))
                else: out[name] = r
            D.say(s, f"{len(todo)} pages, {len(out)} read so far, {len(bad)} failed", bad[:2])
    b = lzma.compress(json.dumps(out).encode(), preset=9); open("out/raw.bin", "wb").write(b)
    json.dump(dict(incidents=len(out), asked=len(q), missing=sorted(set(q) - set(out))[:50], failed=bad[:50], services={k: len(v["entry"]["60"]["CIE"]) for k, v in list(out.items())[:12]}, sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), minutes=round((time.time() - D.T0) / 60, 1)), open("out/result.json", "w")); D.say("done", len(out), "bytes", len(b))
    if a.every:
        for n, r in out.items(): print(n, {w: {m: len(v) for m, v in x.items()} for w, x in r["entry"].items()}, "finite:", all(np.isfinite(list(v.values())).all() for x in r["entry"].values() for v in x.values()))


if __name__ == "__main__":
    sys.exit(main())

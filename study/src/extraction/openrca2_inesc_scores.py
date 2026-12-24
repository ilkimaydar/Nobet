"""BARO, N-Sigma and CIE scores of every service at the second of the question, for the sealed systems of the data-center paper.

The recordings are read once more with the data step's own program (extract.py is his run.py, unchanged). Nothing is judged here.
python3 raw_lists.py questions.json --jobs 8        questions.json: name of the incident -> {who asks: second of the question after the fault}
Writes out/raw.bin (xz of json: name -> who -> quiet part ends this many seconds before the question -> method -> service -> score)."""
import argparse, hashlib, json, lzma, os, sys, time, zipfile
from multiprocessing import get_context
import numpy as np
import pandas as pd
import openrca2_inesc as D
import loaders as L
from rawscores import SPANS, service_scores

ASK = {}
WAIT = 60


def recording(how, meta, arg):
    """The first lines of extract.one: one incident as a table with one row per second."""
    if how == "ops": return L.opslite_series(arg)
    if how == "table": return L.rcaeval_names(arg)
    path, win, lo, hi = arg
    if path not in D._ZIP: D._ZIP[path] = zipfile.ZipFile(path)
    return L.rcaeval_names(L.feup_metrics(D._ZIP[path], win, 0.0, lo, hi))


def one(job):
    (how, meta, arg), asks = job
    try:
        d, t0 = recording(how, meta, arg), int(meta["start"])
        d = d.assign(time=d["time"].astype("int64")).groupby("time", as_index=False).last()
        d = pd.DataFrame({"time": np.arange(d.time.iloc[0], d.time.iloc[-1] + 1)}).merge(d, on="time", how="left")
        r = lambda v: {k: float(f"{x:.6g}") for k, x in v.items()}                                                       # noqa: E731
        return meta["name"], {who: {str(w): {m: r(v) for m, v in service_scores(d, t0 + t - w, t0 + t + WAIT).items()} for w in SPANS} for who, t in asks.items()}, None
    except Exception as e: return meta["name"], None, f"{type(e).__name__}: {e}"[:300]


def main():
    p = argparse.ArgumentParser(); p.add_argument("questions"); p.add_argument("--jobs", type=int, default=8); p.add_argument("--halves", default="dev,sealed"); p.add_argument("--sets", default="ops,ob,ob-out,ss"); p.add_argument("--minutes", type=float, default=80)
    a = p.parse_args()
    q = json.load(open(a.questions)); out, bad, end = {}, [], D.T0 + 60 * a.minutes
    for d in ("out", "data"): os.makedirs(d, exist_ok=True)
    make = {"ops": lambda h: D.ops_jobs(h, ("hs", "otel-demo", "ts"), end), "ob": lambda h: D.feup_archive("ob_online_boutique.zip", "ob", h, end), "ob-out": lambda h: D.feup_archive("ob_online_boutique_failure.zip", "ob", h, end), "ss": lambda h: D.feup_archive("ss_sock_shop.zip", "ss", h, end)}
    with get_context("spawn").Pool(a.jobs, maxtasksperchild=60) as pool:
        for h in a.halves.split(","):
            for s in a.sets.split(","):
                try: jobs, _ = make[s](h)
                except Exception as e: bad.append((s, h, f"{type(e).__name__}: {e}"[:300])); D.say(s, h, "FAILED", bad[-1]); continue
                todo = [(j, q[j[1]["name"]]) for j in jobs if j[1]["name"] in q]
                for name, r, e in pool.imap_unordered(one, todo, chunksize=1):
                    if e: bad.append((name, h, e))
                    else: out[name] = r
                D.say(s, h, f"{len(todo)} incidents that ask, {len(out)} read so far, {len(bad)} failed", bad[:2])
    b = lzma.compress(json.dumps(out).encode(), preset=9); open("out/raw.bin", "wb").write(b)
    json.dump(dict(incidents=len(out), asked=len(q), missing=sorted(set(q) - set(out))[:50], failed=bad[:50], sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), minutes=round((time.time() - D.T0) / 60, 1)), open("out/result.json", "w"))
    D.say("done", len(out), "of", len(q), "bytes", len(b))


if __name__ == "__main__":
    sys.exit(main())

"""RCAEval (Pham et al.): from the public recordings to the two files that the study reads: alarms, and scores of BARO, N-Sigma and CIE at the page.

One recording is a table with one row per second and one column <service>_<signal>. The alarm rule is homelist.alarms, unchanged. A service whose processor
signal was there in at least 80 percent of the time before the fault and is then missing for 30 seconds, while other services are still recorded, counts as
stopped. The rankers see the ten minutes before the end of the quiet part (60, 120 or 300 s before the page) and what follows until the page is read, 60 s
after it. For the manuscript these steps were three programs; this file joins them, and the notebook compares its output with theirs.
Usage: PYTHONPATH=.. python3 rcaeval.py OUT [--sets re1ob,re1ss] [--jobs 2]      writes OUT/alarms.bin, OUT/scores.bin; fetches from Hugging Face without a login"""
from __future__ import annotations
import argparse
import glob
import hashlib
import io
import json
import lzma
import os
import re
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "study"), HERE]
from homelist.alarms import AFTER, NEVER, alarms, robust_z               # noqa: E402
from homelist.recordings import Alarms, first_alarm                      # noqa: E402
from rawscores import SPANS, service_scores                              # noqa: E402

REVISION, WAIT = "8b6c06a7a15bcecdbf70b611a13b789c5925dc17", 60


def gone(x: np.ndarray, anyone: np.ndarray, t: np.ndarray, still: int = 30) -> list[int]:
    """rows at which a signal has been missing for `still` seconds although others are recorded"""
    have, before = np.isfinite(x), (t < 0) & anyone
    if not before.any() or have[before].mean() < 0.8:
        return []
    miss = np.flatnonzero(~have & anyone)
    runs = np.split(miss, np.flatnonzero(np.diff(miss) > 1) + 1) if len(miss) else []
    return [int(r[0]) + still - 1 for r in runs if len(r) >= still and r[0] > 0]


def recording(folder: str) -> tuple[pd.DataFrame, int]:
    """one row per second, and the second at which the fault was injected (used for judging alone)"""
    d = pd.read_parquet(folder + "/metrics.parquet")
    d = d.loc[:, ~d.columns.duplicated()]
    d["time"] = d["time"].astype("int64")
    d = d.groupby("time", as_index=False).last()
    d = pd.DataFrame({"time": np.arange(d["time"].iloc[0], d["time"].iloc[-1] + 1)}).merge(d, on="time", how="left")
    with open(folder + "/inject_time.txt") as f:
        return d, int(float(f.read().strip()))


def events(folder: str) -> dict:
    d, fault = recording(folder)
    t = d["time"].to_numpy() - fault
    name, first, out = os.path.basename(folder), int(t[0]), []
    second = lambda i: 32767 if i == NEVER else int(i + first)           # noqa: E731
    for c in d.columns:
        if c == "time" or "_" not in c:
            continue
        x = pd.to_numeric(d[c], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(x).any():
            continue
        service, kind = c.rsplit("_", 1)
        for a in alarms(robust_z(x)):
            size = np.clip(np.round(12 * np.log2(np.maximum(a["size"], 4.0) / 4.0)), 0, 255).astype(int)
            out.append((service, kind, *map(second, a["at"]), a["rose"], *size))
    cpu = [c for c in d.columns if c.endswith("_cpu")]
    X = d[cpu].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    some = np.isfinite(X).any(axis=1)
    for j, c in enumerate(cpu):
        out += [(c[:-4], "gone", *[i + first] * 4, 0, *[255] * len(AFTER)) for i in gone(X[:, j], some, t)]
    suite, system, service, kind, rep = re.match(r"^(re\d)(ob|ss|tt)_(.+)_([^_]+)_(\d+)$", name).groups()
    return dict(name=name, suite=suite, system=system, root=service, fault=kind, rep=int(rep), start=first, stop=int(t[-1]), metrics=len(d.columns) - 1, n_events=len(out), events=out)


def score(job: tuple[str, int]) -> tuple[str, dict]:
    folder, page = job
    d, fault = recording(folder)
    cut = lambda v: {k: float(f"{x:.6g}") for k, x in v.items()}         # noqa: E731
    return os.path.basename(folder), {"entry": {str(s): {m: cut(v) for m, v in service_scores(d, fault + page - s, fault + page + WAIT).items()} for s in SPANS}}


def pack(R: list[dict]) -> bytes:
    """the format that homelist.recordings.Alarms reads: xz of a numpy archive"""
    cases = pd.DataFrame([{k: v for k, v in r.items() if k != "events"} for r in R])
    e = pd.DataFrame([(i, *x) for i, r in enumerate(R) for x in r["events"]], columns=["case", "service", "kind", "s0", "s1", "s2", "s3", "rose", *(f"d{a}" for a in AFTER)])
    services, kinds, b = sorted(e.service.unique()), sorted(e.kind.unique()), io.BytesIO()
    np.savez(b, case=e.case.to_numpy(np.uint16), service=e.service.map({s: i for i, s in enumerate(services)}).to_numpy(np.uint8), kind=e.kind.map({s: i for i, s in enumerate(kinds)}).to_numpy(np.uint8), rose=e.rose.to_numpy(np.uint8),
             **{c: e[c].to_numpy(np.int16) for c in ("s0", "s1", "s2", "s3")}, **{f"d{a}": e[f"d{a}"].to_numpy(np.uint8) for a in AFTER}, services=np.array(services), kinds=np.array(kinds), cases=np.frombuffer(cases.to_csv(index=False).encode(), dtype=np.uint8))
    return lzma.compress(b.getvalue(), preset=6)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out"), p.add_argument("--sets", default="re1ob,re1ss,re1tt,re2ob,re2ss,re2tt,re3ob,re3ss,re3tt"), p.add_argument("--jobs", type=int, default=os.cpu_count()), p.add_argument("--data", default="")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0, root, sets = time.time(), a.data, a.sets.split(",")
    if not root:
        from huggingface_hub import snapshot_download
        root = snapshot_download("phamquiluan/RCAEval", repo_type="dataset", revision=REVISION, local_dir=a.out + "/data", max_workers=8, allow_patterns=[f"{s}_*/{f}" for s in sets for f in ("metrics.parquet", "inject_time.txt")])
    folders = sorted(f for s in sets for f in glob.glob(f"{root}/{s}_*") if os.path.exists(f + "/metrics.parquet"))
    files = [f"{f}/{n}" for f in folders for n in ("inject_time.txt", "metrics.parquet")]
    digest = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
    mark = hashlib.sha256("\n".join(f"{f.split('/')[-2]}/{f.split('/')[-1]} {os.path.getsize(f)} {digest(f)}" for f in files).encode()).hexdigest()
    print(f"{len(folders)} recordings, {sum(map(os.path.getsize, files)):,} bytes, {time.time() - t0:.0f} s; SHA-256 over the names, sizes and SHA-256 of all files: {mark}", flush=True)
    with Pool(a.jobs) as pool:
        R = sorted(pool.imap_unordered(events, folders, chunksize=2), key=lambda r: r["name"])
        b = pack(R)
        open(a.out + "/alarms.bin", "wb").write(b)
        sha = hashlib.sha256(b).hexdigest()
        print(f"alarms: {sum(len(r['events']) for r in R):,}, {time.time() - t0:.0f} s", flush=True)
        A, pages = Alarms.load(a.out + "/alarms.bin", sha), {}
        from data import ENTRY
        for s in ("ob", "ss", "tt"):
            q = first_alarm(A, np.flatnonzero((A.cases.system == s).to_numpy()), ENTRY[s])
            pages |= dict(zip(A.cases["name"].to_numpy()[q.case], q.time))
        S = dict(pool.imap_unordered(score, [(f, int(pages[os.path.basename(f)])) for f in folders if os.path.basename(f) in pages], chunksize=2))
    open(a.out + "/scores.bin", "wb").write(lzma.compress(json.dumps(S).encode(), preset=6))
    json.dump(dict(recordings=len(folders), pages=len(pages), input=mark, alarms_sha256=sha, seconds=round(time.time() - t0)), open(a.out + "/result.json", "w"), indent=1)
    print(f"scores for {len(S)} pages, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

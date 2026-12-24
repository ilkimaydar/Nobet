"""Alarm events of the sealed target systems of the data-center paper, development half only, and what plan D must know
about them: kinds of incidents, silent services, and how often the entry service asks.

Targets: Hotel Reservation (hs) and OTel shop (otel-demo) of OpenRCA 2.0; INESC TEC / FEUP telemetry: Online Boutique (ob),
Sock Shop (ss), Train Ticket (tt), each with six kinds of faults, and with full outages (ob-out, ss-out, tt-out).
Train Ticket of OpenRCA 2.0 (ts) runs along for comparison.

The alarm rule, the question and the names of the entry services are the design step's own (folder lookback, package 0.3).
Which half an incident belongs to is decided by loaders.dev_half, a fixed hash of its name. This program opens telemetry
only of the half named by --half; labels are read for all incidents. The default is the development half.

python3 run.py --jobs 8 [--half dev] [--sets ops,ob,tt,tt-out,ss]
Writes out/events_<half>.bin (format of the design step's DC-03, read it with lookback.cases.Alarms.load), out/facts.json,
out/incidents.csv, out/kinds.csv and out/result.json."""
import argparse
import hashlib
import io
import json
import lzma
import os
import re
import sys
import time
import zipfile
from multiprocessing import get_context

import numpy as np
import pandas as pd

import loaders as L
from lookback.cases import ENTRY, KIND, USER_FACING, Alarms, first_alarm, near
from lookback.events import AFTER, NEVER, alarms, robust_z
from lookback.table import one_per_service

L.ZENODO, L.HF = os.environ.get("DC_ZENODO", L.ZENODO), os.environ.get("DC_HF", L.HF)          # a local server in the test
BACK, AHEAD = 1200, 900                       # seconds of record before and after a fault, INESC TEC
T0, OUT = time.time(), {}
IN_HALF = {"dev": L.dev_half, "sealed": lambda n: not L.dev_half(n)}


def say(*a):
    print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)


def show(title, d, n=60):
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60):
        print(f"\n--- {title}\n{d.head(n).round(3).to_string(index=False)}\n", flush=True)


# ------------------------------------------------------------------------------------------------ one recording -> alarms
def gone(x, anyone, t, still=30):
    """Seconds at which a series that was there before the fault falls silent for `still` seconds, while other services are
    still recorded (`anyone`). x: values, NaN where nothing is known."""
    have, before = np.isfinite(x), (t < 0) & anyone
    if not before.any() or have[before].mean() < 0.8:
        return []
    miss = np.flatnonzero(~have & anyone)
    runs = np.split(miss, np.flatnonzero(np.diff(miss) > 1) + 1) if len(miss) else []
    return [int(r[0]) + still - 1 for r in runs if len(r) >= still and r[0] > 0]


def alarm_rows(d, t0):
    """All alarms of one recording by the design step's rule. d: time (whole seconds) and <service>_<kind>. Two more kinds, which the
    lead's reader leaves out: `gone` (the processor metric of a service stops for 30 s) and what the recording brings
    beyond his seven kinds (restarts, neterr)."""
    d = d.assign(time=d["time"].astype("int64")).groupby("time", as_index=False).last()
    d = pd.DataFrame({"time": np.arange(d.time.iloc[0], d.time.iloc[-1] + 1)}).merge(d, on="time", how="left")
    t, first, out = d.time.to_numpy() - t0, int(d.time.iloc[0] - t0), []
    f = lambda i: 32767 if i == NEVER else int(i + first)                                                                   # noqa: E731
    code = lambda v: np.clip(np.round(12 * np.log2(np.maximum(v, 4.0) / 4.0)), 0, 255).astype(int)                            # noqa: E731
    cpu = [c for c in d.columns if c.endswith("_cpu")]
    anyone = np.isfinite(d[cpu].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)).any(axis=1) if cpu else np.zeros(len(d), dtype=bool)
    for c in d.columns:
        if c == "time" or "_" not in c:
            continue
        x = pd.to_numeric(d[c], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(x).any():
            continue
        service, kind = c.rsplit("_", 1)
        for a in alarms(robust_z(x)):
            out.append((service, kind, *map(f, a["at"]), a["rose"], *code(np.array(a["size"]))))
        if kind == "cpu":
            out += [(service, "gone", *[i + first] * 4, 0, *[255] * len(AFTER)) for i in gone(x, anyone, t)]
    return out, first, int(t[-1])


def recorded(d, t0, lo, hi):
    t = d["time"].to_numpy()
    return [float(np.isin(np.arange(a, b), t).mean()) if b > a else np.nan for a, b in ((lo, int(t0)), (int(t0), hi))]


_ZIP = {}


def one(j):
    """One incident: its row for the case table, and its alarms."""
    how, meta, arg = j
    t0 = int(meta["start"])
    try:
        if how == "ops":
            d, base = L.opslite_series(arg), {}
        elif how == "table":
            d, base = L.rcaeval_names(arg), {}
        else:
            path, win, lo, hi = arg
            if path not in _ZIP:
                _ZIP[path] = zipfile.ZipFile(path)
            d = L.rcaeval_names(L.feup_metrics(_ZIP[path], win, 0.0, lo, hi))
            base = {}
        if len(d) < 60:
            raise ValueError(f"only {len(d)} seconds recorded")
        lo, hi = meta["lo"], meta["hi"]
        ev, first, last = alarm_rows(d, t0)
        roots = meta["root"].split("|")
        own = [c for c in d.columns if c.rsplit("_", 1)[0] in roots and pd.to_numeric(d[c], errors="coerce").notna().any()]
        live = [c for c in own if pd.to_numeric(d[c], errors="coerce").nunique() > 1]
        b, a = recorded(d, t0, lo, hi)
        base.update(first=first, last=last, recorded_before=b, recorded_after=a, series=d.shape[1] - 1, services=len({c.rsplit("_", 1)[0] for c in d.columns if "_" in c}),
                    root_series="|".join(sorted({c.rsplit("_", 1)[1] for c in own})), root_live="|".join(sorted({c.rsplit("_", 1)[1] for c in live})))
        return {**meta, **base, "events": ev}
    except Exception as e:
        return {**meta, "error": f"{type(e).__name__}: {e}"[:300]}


# ------------------------------------------------------------------------------------------------ the sets
def ops_jobs(half, systems, deadline):
    rev = L.hf_revision(L.OPSLITE_REPO)["sha"]
    tree = L.hf_tree(L.OPSLITE_REPO, revision=rev)
    L.hf_fetch(L.OPSLITE_REPO, [e for e in tree if e["path"] == "manifest.jsonl"], "data/ops", rev)
    man = pd.DataFrame([json.loads(x) for x in open("data/ops/manifest.jsonl")])
    man["system"] = man.system.astype(str).str.replace(r"\d+$", "", regex=True)
    lab = pd.DataFrame({"name": man.name, "system": man.system, "root": ["|".join(sorted(x)) for x in man.root_services], "fault": ["+".join(sorted(set(x))) for x in man.chaos_types],
                        "n_required": man.n_required_faults, "n_injected": man.n_injected_faults, "edges": man.n_service_edges})
    pick = lab[lab.system.isin(systems) & lab.name.map(IN_HALF[half])]
    by = {}
    for e in tree:
        p = e["path"].split("/")
        if p[0] == "cases" and len(p) == 3:
            by.setdefault(p[1], []).append(e)
    use = ("_traces.parquet", "_metrics.parquet", "_metrics_sum.parquet", "env.json", "label.json")
    files = [e for n in pick.name for e in by.get(n, []) if e["path"].endswith(use)]
    m = L.hf_fetch(L.OPSLITE_REPO, files, "data/ops", rev, deadline=deadline)
    OUT["ops"] = {"revision": rev, "files": len(files), "bytes": int(sum(e["size"] for e in files)), "manifest_sha256": L.manifest_hash(m) if isinstance(m, pd.DataFrame) else None}
    say("OpenRCA 2.0:", json.dumps(OUT["ops"]), pick.system.value_counts().to_dict())
    jobs = []
    for r in pick.to_dict("records"):
        p = os.path.join("data/ops/cases", r["name"])
        c = L.opslite_case(p, traces=False)
        if c["roots"]:                                          # the label file is the last word on what was required
            r.update(root="|".join(c["roots"]), fault="+".join(c["faults"]))
        jobs.append(("ops", {**r, "suite": "ops", "start": c["t0"], "lo": c["normal_start"], "hi": c["abnormal_end"]}, p))
    return jobs, lab


def bounds(i, k):
    """The stretch of record that belongs to one injection: not before a minute after the end of the one before, and not
    beyond the start of the next, so that nothing of another incident is opened."""
    before = i.end[i.end <= i.start[k]].max() if (i.end <= i.start[k]).any() else -np.inf
    after = i.start[i.start > i.start[k]].min() if (i.start > i.start[k]).any() else np.inf
    return int(max(i.start[k] - BACK, before + 60)), int(min(i.start[k] + AHEAD, after - 1))


def feup_labels(i, system):
    out = i.system if "system" in i else np.where(i.fault == "failure", system + "-out", system)
    return pd.DataFrame({"name": system + "/" + i.id, "id": i.id, "system": out, "root": i.service, "fault": i.fault, "n_required": 1, "n_injected": 1, "edges": -1, "start": i.start, "end": i.end})


def feup_archive(name, system, half, deadline):
    """Jobs of one archive: Online Boutique by range requests, the two others whole."""
    url, part = L.zenodo_url(L.FEUP_RECORD, name), system == "ob"
    fact = {"archive": name}
    if part:
        with zipfile.ZipFile(L.RangeReader(url, block=1 << 20)) as z:
            i, w = L.feup_injections(z), L.feup_windows(z)
            shift = L.feup_clock_shift(z, w)
    else:
        h = L.download(url, "data/" + name, parts=8, piece=32 << 20, deadline=deadline)
        fact.update(bytes=h["bytes"], sha256=h["sha256"], md5=h["md5"], md5_as_printed=h["md5"] == L.FEUP_FILES[name][1], seconds=h["seconds"])
        try:
            zipfile.ZipFile(h["path"]).close()
        except zipfile.BadZipFile:
            fact["repair"] = L.zip_repair(h["path"])
        path, shift = h["path"], 0.0
        with zipfile.ZipFile(path) as z:
            i, w = L.feup_injections(z), L.feup_windows(z)
            n = pd.Series([re.sub(r"[^/]+$", "", re.sub(r"\d{9,11}", "<unix>", x)) for x in z.namelist()]).value_counts()
        fact.update(members=int(n.sum()), folders=n.head(12).to_dict())
    lab, (x, y) = feup_labels(i, system), L.feup_reach(w, shift)
    met = w.kind == "metrics"
    fact.update(injections=len(i), windows=w.kind.value_counts().to_dict(), clock_shift_s=shift)
    if met.any():
        fact["metrics_from"], fact["metrics_to"] = str(pd.Timestamp(w.start[met].min(), unit="s")), str(pd.Timestamp(w.start[met].max(), unit="s"))
        fact["labels_from"], fact["labels_to"] = str(pd.Timestamp(i.start.min(), unit="s")), str(pd.Timestamp(i.end.max(), unit="s"))
    todo, want = [], set()
    for k in np.flatnonzero(i.id.map(IN_HALF[half])):
        lo, hi = bounds(i, k)
        q = w[met & (y > lo - 60) & (x < hi + 60)]
        todo.append((k, lo, hi, q.assign(start=q.start + (shift if (q.clock == "clock").all() else 0.0), end=q.end + shift)))
        want |= set(q.file)
    if part:
        r = L.zip_subset(url, lambda inf: [m for m in inf if m.filename in want], f"data/{half}_{name}", deadline=deadline)
        path = r["path"]
        fact.update(bytes=r["archive_bytes"], bytes_read=r["bytes"], members=r["members"], late=len(r["late"]), sha256_of_copy=L.file_hashes(path)["sha256"], seconds=r["seconds"])
    OUT[name] = fact
    say(name, json.dumps(fact))
    jobs = [("zip", {**lab.iloc[k].drop("id").to_dict(), "suite": "inesc", "lo": lo, "hi": hi}, (path, q, lo, hi)) for k, lo, hi, q in todo]
    return jobs, lab


def tt_merged(half, deadline):
    """Train Ticket, 180 injections of six kinds: labels in one archive, the metrics in one JSON file of another."""
    n, prep = "tt_train_ticket_anomaly_injection_logs.zip", "tt_train_ticket_prepared.zip"
    with zipfile.ZipFile(L.download(L.zenodo_url(L.FEUP_RECORD, n), "data/" + n, md5=L.FEUP_FILES[n][1])["path"]) as z:
        i = L.feup_injections(z)
    r = L.zip_subset(L.zenodo_url(L.FEUP_RECORD, prep), lambda inf: [x for x in inf if x.filename.endswith("metrics.json")], "data/tt_metrics.zip", deadline=deadline)
    pick = np.flatnonzero(i.id.map(IN_HALF[half]))
    span = {i.id[k]: bounds(i, k) for k in pick}
    with zipfile.ZipFile("data/tt_metrics.zip") as z, z.open(z.namelist()[0]) as f:
        tab = L.feup_merged_windows(f, span)
    lab = feup_labels(i, "tt")
    OUT[prep] = {"injections": len(i), "bytes_read": r["bytes"], "seconds": r["seconds"]}
    say(prep, json.dumps(OUT[prep]))
    return [("table", {**lab.iloc[k].drop("id").to_dict(), "suite": "inesc", "lo": span[i.id[k]][0], "hi": span[i.id[k]][1]}, tab[i.id[k]]) for k in pick], lab


# ------------------------------------------------------------------------------------------------ what plan D must know
def pack_events(rows, path):
    """The design step's format of DC-03: xz of an npz."""
    case = pd.DataFrame([{k: v for k, v in r.items() if k != "events"} | {"n_events": len(r["events"])} for r in rows])
    col = ["case", "service", "kind", "s0", "s1", "s2", "s3", "rose"] + [f"d{a}" for a in AFTER]
    ev = pd.DataFrame([(i, *e) for i, r in enumerate(rows) for e in r["events"]], columns=col)
    sv, kd, buf = sorted(ev.service.unique()), sorted(ev.kind.unique()), io.BytesIO()
    if len(sv) > 255:
        raise ValueError("more than 255 names of services")
    np.savez(buf, case=ev.case.to_numpy(np.uint16), service=ev.service.map({s: i for i, s in enumerate(sv)}).to_numpy(np.uint8), kind=ev.kind.map({s: i for i, s in enumerate(kd)}).to_numpy(np.uint8),
             rose=ev.rose.to_numpy(np.uint8), **{c: ev[c].to_numpy(np.int16) for c in ("s0", "s1", "s2", "s3")}, **{f"d{a}": ev[f"d{a}"].to_numpy(np.uint8) for a in AFTER},
             services=np.array(sv), kinds=np.array(kd), cases=np.frombuffer(case.to_csv(index=False).encode(), dtype=np.uint8))
    b = lzma.compress(buf.getvalue(), preset=9)
    open(path, "wb").write(b)
    return case, ev, hashlib.sha256(b).hexdigest()


def kinds_table(lab, half):
    """From the labels alone: kinds (faulty service x fault) in all, in the opened half, and in the other."""
    lab = lab.assign(kind=lab.root + " x " + lab.fault, here=lab.name.str.split("/").str[-1].map(IN_HALF[half]))
    k = lab.groupby(["system", "root", "fault", "kind"]).here.agg(["size", "sum"]).reset_index().rename(columns={"size": "all", "sum": "opened"})
    k["other"] = k["all"] - k.opened
    s = [{"system": n, "incidents": len(x), "opened": int(x.here.sum()), "other_half": int((~x.here).sum()), "faulty_services": x.root.nunique(), "fault_types": x.fault.nunique(),
          "several_faults": int((x.n_required > 1).sum()), "kinds": x.kind.nunique(), "kinds_opened": x[x.here].kind.nunique(), "kinds_other": x[~x.here].kind.nunique(),
          "kinds_only_in_other": len(set(x[~x.here].kind) - set(x[x.here].kind)), "kinds_seen_once": int((x.kind.value_counts() == 1).sum()), "largest_kind": int(x.kind.value_counts().iloc[0]),
          "largest_fault_share": float(x.fault.value_counts(normalize=True).iloc[0])} for n, x in lab.groupby("system")]
    return k.drop(columns="kind"), pd.DataFrame(s)


def facts(path, sha, wait=60):
    """Kinds of silence and of questions in the opened half, with the design step's own functions."""
    a = Alarms.load(path, sha)
    z = np.load(io.BytesIO(lzma.decompress(open(path, "rb").read())))
    raw = pd.DataFrame({"case": z["case"].astype(int), "service": z["services"].astype(str)[z["service"]], "kind": z["kinds"].astype(str)[z["kind"]], "at": z["s0"].astype(int), "s1": z["s1"].astype(int)})
    c = a.cases
    inc = c[["name", "system", "root", "fault", "n_required", "first", "last", "recorded_before", "recorded_after", "series", "services", "root_series", "root_live", "n_events"]].copy()
    root = [set(r.split("|")) for r in c.root.astype(str)]
    raw["own"] = [s in root[i] for i, s in zip(raw.case, raw.service)]
    raw["known"] = raw.kind.map(lambda k: k in KIND)
    user = raw.kind.map(lambda k: KIND.get(k, -1) in USER_FACING)
    entry = [ENTRY[s.split("-out")[0]] for s in c.system]
    at_entry = np.array([s in entry[i] for i, s in zip(raw.case, raw.service)])
    first = lambda m: raw[m & (raw["at"] >= 0)].groupby("case")["at"].min()                                                     # noqa: E731
    inc["entry_in_record"] = [bool({e for e in entry[i]} & set(raw.service[raw.case == i])) for i in range(len(c))]
    for n, m in (("own_first", raw.own & raw.known), ("own_first_any_kind", raw.own), ("own_gone", raw.own & (raw.kind == "gone")), ("own_restart", raw.own & (raw.kind == "restarts")),
                 ("own_load", raw.own & (raw.kind == "workload"))):
        inc[n] = first(m).reindex(range(len(c))).to_numpy()
    inc["own_kinds"] = [("|".join(sorted(set(raw.kind[raw.own & (raw.case == i) & (raw["at"] >= 0)])))) for i in range(len(c))]
    quiet = raw[at_entry & user & (raw["at"] < 0) & (raw.s1 != 32767)].groupby("case").size()
    inc["entry_alarms_before"], inc["hours_before"] = quiet.reindex(range(len(c))).fillna(0).to_numpy(), np.maximum(-inc["first"] - 60, 0) / 3600.0
    inc["other_alarms_before"] = raw[raw.known & (raw["at"] < 0)].groupby("case").size().reindex(range(len(c))).fillna(0).to_numpy()
    tab = {}
    for s in sorted(c.system.unique()):
        ids = np.flatnonzero((c.system == s).to_numpy())
        for who, e, sev in (("entry", ENTRY[s.split("-out")[0]], 1), ("any", None, 2)):
            q = first_alarm(a, ids, e, sev)
            col = pd.DataFrame(index=q.case, data={f"{who}_asks_at": q.time})
            if len(q.case):
                t = near(a, q, wait=wait)
                one_each = one_per_service(t, t.severity.astype(float))
                col[f"{who}_spoke"], col[f"{who}_alarms"], col[f"{who}_lines"] = t.spoke(), np.bincount(t.question, minlength=t.n), np.bincount(t.question[one_each], minlength=t.n)
                for w in (0, 30, 120):
                    x = near(a, q, wait=w)
                    col[f"{who}_spoke_{w}"] = x.spoke()
            for n in col:
                if n not in inc:
                    inc[n] = np.nan if n.endswith(("_at", "_alarms", "_lines")) else None
                inc.loc[col.index, n] = col[n].astype(object if "spoke" in n else float).to_numpy()

    def line(x):
        q = x[x.entry_asks_at.notna()]
        spoke = q.entry_spoke.astype(bool) if len(q) else pd.Series(dtype=bool)
        return pd.Series({"incidents": len(x), "entry_asks": len(q) / len(x), "after_s_q50": q.entry_asks_at.median(), "after_s_q90": q.entry_asks_at.quantile(.9) if len(q) else np.nan, "faulty_spoke": spoke.mean() if len(q) else np.nan,
                          "asked_and_spoke": spoke.sum() / len(x), "faulty_silent_all_along": x.own_first.isna().mean(), "same_with_gone_restarts": x.own_first_any_kind.isna().mean(),
                          "any_asks": x.any_asks_at.notna().mean(), "alarms_near": q.entry_alarms.median(), "lines_near": q.entry_lines.median(), "recorded_after": x.recorded_after.mean()})

    single = inc[inc.n_required.astype(int) == 1]
    tab["by_fault"] = single.groupby(["system", "fault"]).apply(line, include_groups=False).reset_index()
    tab["by_system"] = single.groupby("system").apply(line, include_groups=False).reset_index()
    h = inc.groupby("system").agg(hours=("hours_before", "sum"), entry_alarms=("entry_alarms_before", "sum"), all_alarms=("other_alarms_before", "sum"), entry_in_record=("entry_in_record", "mean"), services=("services", "median")).reset_index()
    h["entry_alarms_per_hour"], h["all_alarms_per_hour"] = h.entry_alarms / h.hours, h.all_alarms / h.hours
    tab["quiet"] = h
    k = raw[raw.own & (raw["at"] >= 0)].merge(c[["system", "fault"]].reset_index().rename(columns={"index": "case"}), on="case").groupby(["system", "fault", "kind"]).case.nunique().reset_index(name="n")
    k["share"] = k.n / k.set_index(["system", "fault"]).index.map(c.groupby(["system", "fault"]).size()).to_numpy()
    tab["own_kinds"] = k.pivot_table(index=["system", "fault"], columns="kind", values="share").fillna(0.0).reset_index()
    return inc, tab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--half", choices=("dev", "sealed"), default="dev")
    p.add_argument("--sets", default="ops,ob,tt,tt-out,ss")
    p.add_argument("--minutes", type=float, default=40.0)
    a = p.parse_args()
    for d in ("out", "data"):
        os.makedirs(d, exist_ok=True)
    end, sets, rows, labels = T0 + 60 * a.minutes, a.sets.split(","), [], []
    make = {"ops": lambda: ops_jobs(a.half, ("hs", "otel-demo", "ts"), end), "ob": lambda: feup_archive("ob_online_boutique.zip", "ob", a.half, end),
            "ob-out": lambda: feup_archive("ob_online_boutique_failure.zip", "ob", a.half, end), "tt": lambda: tt_merged(a.half, end),
            "tt-out": lambda: feup_archive("tt_train_ticket_failures.zip", "tt", a.half, end), "ss": lambda: feup_archive("ss_sock_shop.zip", "ss", a.half, end)}
    if "ob" in sets:
        sets.insert(sets.index("ob") + 1, "ob-out")
    with get_context("spawn").Pool(a.jobs, maxtasksperchild=60) as pool:
        for s in sets:
            try:
                jobs, lab = make[s]()
                labels.append(lab)
                got = list(pool.imap_unordered(one, jobs, chunksize=1))
                bad = [f"{g['name']}: {g['error']}" for g in got if "error" in g]
                rows += [g for g in got if "error" not in g]
                OUT.setdefault("failed", {})[s] = bad[:30]
                say(f"{s}: alarms of {len(got) - len(bad)} incidents, {len(bad)} failed", bad[:3])
            except Exception as e:
                OUT.setdefault("sets_failed", {})[s] = f"{type(e).__name__}: {e}"[:400]
                say(f"{s} FAILED: {type(e).__name__}: {e}"[:600])
    if labels:
        k, s = kinds_table(pd.concat(labels, ignore_index=True), a.half)
        k.to_csv("out/kinds.csv", index=False)
        OUT["kinds"] = json.loads(s.to_json(orient="records"))
        show("kinds of incidents (faulty service x fault), labels of ALL incidents; opened = " + a.half, s)
        show("each kind", k, 300)
    if rows:
        rows.sort(key=lambda r: (r["system"], r["name"]))
        path = f"out/events_{a.half}.bin"
        case, ev, sha = pack_events(rows, path)
        OUT["events"] = {"file": os.path.basename(path), "sha256": sha, "cases": len(case), "events": len(ev), "bytes": os.path.getsize(path)}
        say("events:", json.dumps(OUT["events"]))
        inc, tab = facts(path, sha)
        inc.to_csv("out/incidents.csv", index=False)
        OUT["facts"] = {n: json.loads(t.to_json(orient="records")) for n, t in tab.items()}
        show("by system, incidents with one fault: does the entry service ask (latency or errors, severity 1), had the faulty service spoken 60 s later", tab["by_system"])
        show("the same by fault", tab["by_fault"], 90)
        show("quiet time before the faults: alarms per hour", tab["quiet"])
        show("which kinds of alarms the faulty service raised after the fault, share of incidents", tab["own_kinds"], 90)
    OUT["half"], OUT["minutes"] = a.half, round((time.time() - T0) / 60, 1)
    json.dump(OUT, open("out/result.json", "w"), default=str)
    say("done", {f: os.path.getsize("out/" + f) for f in os.listdir("out")})


if __name__ == "__main__":
    sys.exit(main())

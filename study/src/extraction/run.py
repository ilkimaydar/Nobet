"""Alarm events of fresh systems for the one confirming run of the plan of the second test of the data-center paper.

Sets, all public, read from Hugging Face or Zenodo without login:
  a25                       AIOps Challenge 2025: HipsterShop with TiDB, 400 injected faults, one per hour (CC BY-NC 4.0)
  bank, market1, market2, telecom   OpenRCA 1.0: 136, 70, 78 and 51 faults (data CC BY-NC 4.0 according to the article of its authors); every file is checked
                            against the CRC-32 in the authors' own archives, those of a25 against the SHA-256 in the authors' repository
  isp                       DejaVu A (Zenodo 6955909, CC BY 4.0): the telecom system with 188 faults, 48 of the 51 among them, one value a minute, no
                            spans. Use telecom or isp, never both in one test.

Which telemetry is opened is decided by --half alone:
  none    labels and file lists only
  reader  the named reader incidents, opened to write this program and left out of every test
  dev, sealed   the two halves by loaders.dev_half (fixed hash of the incident name), without the reader incidents
  all     every incident but the reader incidents, for a test in the order of time
  quiet   a25 only: 40 stretches of 2025-06-29 (UTC+8), a day of record after the last labelled fault: how often does the rule
          speak when nothing is wrong? Counted for a history of 300 s, as in the rule, and for 600 and 1200 s

Alarm rule, question and output format are those of the job D03 (lookback, unchanged); a stopped processor metric is the
extra kind `gone` as in amendment D2. New against D03: a service has several pods and several signals of one kind, each is
judged on its own and all its alarms stand under the name of the service; metrics come about every 60 s and hold until the
next sample, at most three steps (as in loaders.opslite_series); load, errors and latency per second come from the spans.

python3 run.py --jobs 8 --half none --sets a25,bank,market1,market2,telecom [--history 300,1200]
"""
import argparse
import hashlib
import io
import json
import lzma
import os
import re
import sys
import tarfile
import time
import traceback
import zipfile
import zlib
from multiprocessing import get_context

import numpy as np
import pandas as pd

import loaders as L
from lookback.cases import CLIENTS, ENTRY, KIND, USER_FACING, Alarms, first_alarm, near
import lookback.events as E
from lookback.events import AFTER, NEVER, alarms, robust_z
from lookback.table import one_per_service

L.HF, L.ZENODO = os.environ.get("DC_HF", L.HF), os.environ.get("DC_ZENODO", L.ZENODO)                                              # a local server in the test
BACK, AHEAD, STEP = 1200, 900, 60                                                      # seconds before and after a fault; usual step of the metrics
T0, OUT, PAST = time.time(), {}, E.PAST_S
# Seconds after its time stamp at which a minute value may be known. A stamp often names the BEGINNING of the minute that the value
# describes; an alarm at the stamp would then know up to 60 seconds of the future. clock() compares the metrics that follow the load
# with the number of spans, minute by minute (reader incidents and the quiet day only, job DC-D07z): the service tables of AIOps 2025
# (apm) and the transactions of the bank describe the minute that begins at the stamp (r = 1.00); pods and machines of AIOps 2025
# describe about the 50 s before it to 10 s after it, those of the markets about 20 s before to 40 s after; the telecom system of
# OpenRCA carries true seconds and describes the 60 s before (r = 1.00); DejaVu A shows a fault at its own minute.
LATE = {"a25": 30, "apm": 60, "bank": 60, "market": 60, "telecom": 0, "isp": 60}
A25, A25_REV = "PolarBear2026/AIOps2025", "f4dad4da052aa770ac7d118be0378e14a6e1cd79"
READER = {"a25/345fbe93-80", "a25/74a44ae7-81", "a25/ae4abdbe-103", "bank/1614789240-MG01", "telecom/1586534700-docker_003", "isp/1586534700-docker_003",
          "market1/1647736751-cartservice"}
# who asks: the shop's front; the bus where every call of the telecom system begins, or its two machines; the bank's gateways, where 5,899 of the
# 6,260 transactions of the reader incident begin (job DC-D07b)
ENTRY.update({"a25": ("frontend",), "market1": ("frontend",), "market2": ("frontend",), "telecom": ("osb_001",), "isp": ("os_021", "os_022"), "bank": ("IG01", "IG02")})
IN_HALF = {"none": lambda n: False, "reader": lambda n: n in READER, "dev": lambda n: n not in READER and L.dev_half(n.split("/")[-1]),
           "sealed": lambda n: n not in READER and not L.dev_half(n.split("/")[-1]), "all": lambda n: n not in READER, "quiet": lambda n: "/quiet-" in n}


def say(*a):
    print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)


def show(title, d, n=60):
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60):
        print(f"\n--- {title}\n{d.head(n).round(3).to_string(index=False)}\n", flush=True)


# ------------------------------------------------------------------------------------------------ one recording -> alarms
def gone(x, anyone, t, still=30):
    """Seconds at which a series that was there before the fault falls silent for `still` seconds, while other services are
    still recorded (`anyone`). x: values, NaN where nothing is known. The seconds before its first value do not count: at the
    start of a record the metrics come in one after the other within a minute."""
    have, before = np.isfinite(x), (t < 0) & anyone
    if not before.any() or have[before].mean() < 0.8:
        return []
    miss = np.flatnonzero(~have & anyone & (np.arange(len(x)) > have.argmax()))
    runs = np.split(miss, np.flatnonzero(np.diff(miss) > 1) + 1) if len(miss) else []
    return [int(r[0]) + still - 1 for r in runs if len(r) >= still and r[0] > 0]


def alarm_rows(d, t0, history=300):
    """All alarms of one recording by the design step's rule. d: time (whole seconds) and <service>[@<which>]_<kind>. history: length of the
    look-back in seconds for the metrics that come once a minute; what comes from the spans keeps the 300 s of the rule."""
    fast = set(d.attrs.get("spans", ()))
    t, first, out = d.time.to_numpy() - t0, int(d.time.iloc[0] - t0), []
    f = lambda i: 32767 if i == NEVER else int(i + first)                                                                   # noqa: E731
    code = lambda v: np.clip(np.round(12 * np.log2(np.maximum(v, 4.0) / 4.0)), 0, 255).astype(int)                            # noqa: E731
    cpu = [c for c in d.columns if c.endswith("_cpu")]
    anyone = np.isfinite(d[cpu].to_numpy(dtype=float)).any(axis=1) if cpu else np.zeros(len(d), dtype=bool)
    for c in d.columns:
        if c == "time":
            continue
        x = d[c].to_numpy(dtype=float)
        if not np.isfinite(x).any():
            continue
        name, kind = c.rsplit("_", 1)
        service = name.split("@")[0]
        E.PAST_S = PAST if c in fast else history
        for a in alarms(robust_z(x)):
            out.append((service, kind, *map(f, a["at"]), a["rose"], *code(np.array(a["size"]))))
        E.PAST_S = PAST
        if kind == "cpu" and not name.endswith(".jvm"):
            out += [(service, "gone", *[i + first] * 4, 0, *[255] * len(AFTER)) for i in gone(x, anyone, t)]
    return out, first, int(t[-1])


ASIDE = {"tx-latency": "latency-90", "tx-error": "error", "tx-load": "workload"}


def wide(m, tr, lo, hi, use_spans=True):
    """One table per second: metrics (t, name, value; held for at most three of their steps) and, from the spans
    (t, dur, service, err), load, errors and latency of every service, all its pods together. AIOps 2025 has no span files for 42
    of its 432 hours, in which 40 faults lie (job DC-D08). use_spans is False if the file of the hour in which the fault begins
    does not exist; then all three signals come from the minute tables of the services (@apm), never from both in one incident.
    The choice depends on the list of files alone, not on what the spans show."""
    grid = np.arange(lo, hi)
    d, spans = {"time": grid}, use_spans and len(tr) > 0
    if spans:
        known = np.zeros(len(grid), dtype=bool)                                # stretches without any span at all are gaps, not quiet
        known[np.unique(np.clip(np.floor(tr.t.to_numpy()).astype(np.int64) - lo, 0, len(grid) - 1))] = True
        known = pd.Series(np.where(known, 1.0, np.nan)).ffill(limit=30).notna().to_numpy()
    if len(m):
        apm = m.name.str.contains("@apm_", regex=False)
        if apm.any():
            m = m[~apm] if spans else pd.concat([m[~apm], m[apm].assign(name=lambda x: x.name.str.replace(r"tx-\w+$", lambda k: ASIDE[k.group(0)], regex=True))], ignore_index=True)
        m = m.assign(i=np.floor(m.t.to_numpy()).astype(np.int64) - lo)
        m = m[(m.i >= 0) & (m.i < len(grid)) & np.isfinite(m.value)].groupby(["name", "i"], as_index=False).value.sum()
        for name, g in m.groupby("name", sort=True):
            x, i = np.full(len(grid), np.nan), np.unique(g.i.to_numpy())
            x[g.i.to_numpy()] = g.value.to_numpy()
            step = float(np.median(np.diff(i))) if len(i) > 2 else STEP
            d[name] = pd.Series(x).ffill(limit=int(max(3 * step, 3)) - 1).to_numpy()
    d = pd.DataFrame(d)
    if spans:
        x = L.spans_to_metrics(tr[["t", "dur", "service", "err"]], lo, hi).drop(columns="time")
        x[~known] = np.nan
        d = pd.concat([d[[c for c in d.columns if c not in x.columns]], x], axis=1)
        d.attrs["spans"] = list(x.columns)
    d.attrs["source"] = "spans" if spans else "minutes"
    return d


def one(j):
    """One incident: its row for the case table, and its alarms. The pieces of the archives were written by the readers."""
    meta, files, histories = j
    t0, lo, hi = int(meta["start"]), meta["lo"], meta["hi"]
    try:
        m = [pd.read_parquet(f + ".metrics") for f in files if os.path.exists(f + ".metrics")]
        s = [pd.read_parquet(f + ".spans") for f in files if os.path.exists(f + ".spans")]
        m = pd.concat(m, ignore_index=True) if m else pd.DataFrame({"t": [], "name": [], "value": []})
        s = pd.concat(s, ignore_index=True) if s else pd.DataFrame({"t": [], "dur": [], "service": [], "err": []})
        d = wide(m, s, lo, hi, meta.get("span_file", True))
        if d.shape[1] < 2:
            raise ValueError("nothing recorded")
        judged = {h: alarm_rows(d, t0, h) for h in histories}
        ev = judged[histories[0]][0]
        roots = meta["root"].split("|")
        own = [c for c in d.columns[1:] if c.rsplit("_", 1)[0].split("@")[0] in roots and np.isfinite(d[c]).any()]
        live = [c for c in own if d[c].nunique() > 1]
        there = np.isfinite(d.iloc[:, 1:].to_numpy()).any(axis=1)
        first, last = (int(i) + lo - t0 for i in np.flatnonzero(there)[[0, -1]])                # the record may begin after the window does: first fault of a day
        base = dict(first=first, last=last, recorded_before=float(there[:t0 - lo].mean()) if t0 > lo else np.nan, recorded_after=float(there[t0 - lo:].mean()), series=d.shape[1] - 1,
                    services=len({c.rsplit("_", 1)[0].split("@")[0] for c in d.columns[1:]}), root_series="|".join(sorted({c.rsplit("_", 1)[1] for c in own})),
                    root_live="|".join(sorted({c.rsplit("_", 1)[1] for c in live})), spans=len(s), source=d.attrs["source"],
                    first_span=int(np.floor(s.t.min())) - t0 if len(s) else np.nan)
        if meta["name"] in READER:
            base["look"] = look(d, s, meta) + "\nwhich minute does a minute value describe?\n" + clock(m, s).to_string(index=False)
        if "/quiet-" in meta["name"]:
            base["noise"], base["clock"] = noise(d, t0), clock(m, s)
            base["noise_minutes"] = noise(wide(m, s, lo, hi, False), t0)
        return {**meta, **base, "events": ev, "more": {h: x[0] for h, x in judged.items()}}
    except Exception as e:
        return {**meta, "error": f"{type(e).__name__}: {e}"[:300]}


def noise(d, t0):
    """Alarms of a quiet stretch in the 900 s after t0: per length of history the rows (service, kind, highest severity, second)."""
    out = []
    for past in (300, 600, 1200):
        E.PAST_S = past
        for c in d.columns[1:]:
            name, kind = c.rsplit("_", 1)
            x = d[c].to_numpy(dtype=float)
            if np.isfinite(x).any():
                out += [(past, name.split("@")[0], kind, sum(v != NEVER for v in a["at"]) - 1, int(d.time.iloc[a["at"][0]] - t0)) for a in E.alarms(E.robust_z(x)) if d.time.iloc[a["at"][0]] >= t0]
    E.PAST_S = PAST
    return out


def noise_table(rows, entry):
    """Per length of history: alarms per hour by kind, pages per hour (latency or error, severity 1, at the entry), services with an alarm in 660 s."""
    d = pd.DataFrame([(r["name"], *x) for r in rows for x in r["noise"]], columns=["name", "past", "service", "kind", "severity", "at"])
    hours, out = len(rows) * AHEAD / 3600, []
    for past, x in d.groupby("past"):
        user = x.kind.map(lambda k: KIND.get(k, -1) in USER_FACING)
        near = x[x["at"] < 660].groupby("name").service.nunique().reindex([r["name"] for r in rows], fill_value=0)
        out.append({"history_s": int(past), "hours": hours, "alarms_per_hour": len(x) / hours, "of_severity_1": float((x.severity >= 1).sum() / hours), "pages_per_hour": float((x.service.isin(entry) & user & (x.severity >= 1)).sum() / hours),
                    "services_in_660_s_median": float(near.median()), **{f"{k}_per_hour": float((x.kind == k).sum() / hours) for k in sorted(x.kind.unique())}})
    return pd.DataFrame(out)


def clock(m, s):
    """Which minute does the value stamped t describe? The number of spans of a service in the minute that begins at t + lag is
    compared (correlation) with the metrics of the same service that follow the load. The time t is the one at which this program
    lets the value be known (stamp plus LATE), so the best lag must be -60 or less: only minutes that are over."""
    if not len(s) or not len(m):
        return pd.DataFrame()
    m = m.assign(unit=m.name.str.rsplit("_", n=1).str[0].str.split("@").str[0], kind=m.name.str.rsplit("_", n=1).str[1])
    tx = m[m.kind.isin(["tx-load"]) & m.unit.str.startswith("ServiceTest")]
    if len(tx):                                                                       # bank: all transactions against the calls at its gateways
        m = pd.concat([m, tx.groupby("t", as_index=False).value.sum().assign(unit="IG", kind="tx-load", name="all transactions")], ignore_index=True)
        s = pd.concat([s, s[s.service.isin(["IG01", "IG02"])].assign(service="IG")], ignore_index=True)
    out = []
    for unit, x in s.groupby("service"):
        start = np.sort(x.t.to_numpy())
        if len(start) < 1000:
            continue
        for (kind, name), q in m[(m.unit == unit) & m.kind.isin(["net", "cpu", "workload", "tx-load"])].groupby(["kind", "name"]):
            q = q.groupby("t").value.sum()
            t, v, r = q.index.to_numpy(float), q.to_numpy(float), {}
            for lag in range(-180, 121, 10):
                a, b = np.searchsorted(start, [t + lag, t + lag + 60])
                ok = (t + lag >= start[0]) & (t + lag + 60 <= start[-1])
                if ok.sum() >= 12 and np.std(v[ok]) > 0 and np.std((b - a)[ok]) > 0:
                    r[lag] = float(np.corrcoef(v[ok], (b - a)[ok])[0, 1])
            if r:
                best = max(r, key=r.get)
                out.append((name + "" if "transactions" in name else name, len(t), float(np.median(t % 60)), best, round(r[best], 2), round(r.get(-60, np.nan), 2), round(r.get(0, np.nan), 2)))
    return pd.DataFrame(out, columns=["metric", "values", "second of the minute", "best lag", "r at best", "r at -60 s", "r at 0 s"]).sort_values("r at best", ascending=False).head(14)


def look(d, s, meta):
    """What a reader incident looks like, to check the reading (printed for reader incidents only)."""
    t = d.time.to_numpy() - meta["start"]
    rows = [(c, int(np.isfinite(d[c]).sum()), d[c].nunique(), float(d[c][t < 0].median()), float(d[c][(t >= 60) & (t < 600)].median())) for c in d.columns[1:]]
    q = pd.DataFrame(rows, columns=["series", "seconds", "values", "before", "after"])
    keep = q[q.series.str.startswith(tuple(meta["root"].split("|")) + ENTRY.get(meta["system"], ()))]
    return keep.to_string(index=False) + "\nall series by kind: " + str(q.series.str.rsplit("_", n=1).str[-1].value_counts().to_dict()) + "\nspans by service: " + str(s.service.value_counts().to_dict()) + \
        "\nfailed spans by service: " + str(s[s.err.astype(bool)].service.value_counts().to_dict())


# ------------------------------------------------------------------------------------------------ labels -> windows
def finish_labels(d):
    """Order in time, and the stretch of record that belongs to one incident: not before a minute after the end of the one
    before, not beyond the start of the next, so that nothing of another incident is opened."""
    d = d.sort_values(["start", "name"], ignore_index=True)
    s, e = d.start.to_numpy(float), d.end.to_numpy(float)
    before = np.r_[-np.inf, np.maximum.accumulate(e)[:-1]]
    later = np.array([s[s > x].min() if (s > x).any() else np.inf for x in s])
    d["lo"] = np.maximum(s - BACK, np.minimum(before + 60, s - 60)).astype(np.int64)
    d["hi"] = np.minimum(s + AHEAD, later - 1).astype(np.int64)
    d["order"] = np.arange(len(d))
    return d.assign(n_required=1, n_injected=1, edges=-1)


def unit_of(pod):
    """adservice-0, adservice2-0 -> adservice; tidb-tikv-0 -> tidb-tikv; machines (aiops-k8s-06, node-1) and other names stay."""
    if re.match(r"^(aiops-k8s|k8s-master|node)-?\d+$", pod):
        return pod
    m = re.match(r"^(.*?[a-z])\d?-\d+$", pod)
    return m.group(1) if m else pod


# ------------------------------------------------------------------------------------------------ AIOps Challenge 2025
def a25_labels():
    """Label fields only: key_observations, key_metrics and fault_description, which tell what the telemetry shows, are not read."""
    h = L.download(L.hf_url(A25, "groundtruth.jsonl", A25_REV), "data/a25_groundtruth.jsonl")
    rows = [{k: json.loads(x).get(k) for k in ("uuid", "fault_type", "instance_type", "service", "instance", "start_time", "end_time")} for x in open(h["path"], encoding="utf-8")]
    d = pd.DataFrame(rows)
    sec = lambda c: (pd.to_datetime(c, utc=True, format="ISO8601") - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()    # noqa: E731
    inst = [x if isinstance(x, list) else [x] for x in d.instance]
    OUT["a25_labels"] = {"revision": A25_REV, "sha256": h["sha256"], "incidents": len(d)}
    return finish_labels(pd.DataFrame({"name": "a25/" + d.uuid, "system": "a25", "suite": "aiops2025", "root": ["|".join(dict.fromkeys(unit_of(str(p)) for p in x)) for x in inst],
                                       "fault": d.fault_type.str.replace(" ", "-"), "level": d.instance_type, "start": sec(d.start_time), "end": sec(d.end_time)}))


# SHA-256 of the archives as named in the authors' own repository (git pointers of www.aiops.cn/gitlab/aiops-live-benchmark/agenticopseval, commit 69cf364)
A25_SHA = {"2025-06-06": "5bd98449cf9568befa67fea54cd8040210efe03bbeeeb69b170418882f471cc1", "2025-06-07": "5643f03b20c96021139c477249116e7d28d1da2dd94fed409178de1bfc28e909",
           "2025-06-08": "6e1a0ce1c6514d654113cd8e56df7545b2f3cb81faef9b557ebd523b23cef953", "2025-06-09": "c5cd27de256f9ef9a215d38394980d6556f272e4ce5c7f9b0cfd632f8d0f0d18",
           "2025-06-10": "4cb1b857bd38a0e102c66987876a75dc8f0b8b123b11b405694f4e0666fbe94a", "2025-06-11": "8ca2d6c10ab7945c6ed75a4e5697f9ff64a884590cdc5f716ea5cfa9755b5354",
           "2025-06-12": "209b684671a8c53a3bdc02f0965a713624a7f0826fcdc29a32c008f1a6bc231d", "2025-06-13": "605d310c5697a0c85252807e0f79cd70253c07c31db1dffd3348783fc3ee9158",
           "2025-06-14": "a8aae5b0c0021e72877f72b3238a49a67732e9c22c40c48f470cc2738ffe18a5", "2025-06-17": "1b57de94079b46fe87fbf87d5ba3b8e453d8250784ade7f6b356880652bad5a7",
           "2025-06-18": "03c323ec9469c3875bfe2723600636b969344881fb6213cc172575b3aae682f5", "2025-06-19": "7cf8b88fc69d6aad20daaac6adadc3e7a7c25d2df02c205067002101fd9b7d63",
           "2025-06-20": "47852bc001f81b647c3e3be9e4f7f2c61951a590c67541a23232bc3e28635dde", "2025-06-21": "9c8a984eab940958c4c514383621817d136d1b046cd49cf1325a37c29da86d6a",
           "2025-06-24": "f7b5d54b39534cc1f92c6744dab7f7be163cd65b9c72b3c206e50cc5a93fe8ca", "2025-06-27": "ed62992c4ff7972c2d264e0c1cf72d51c5408172e17ed92da19c79d33231c6b7",
           "2025-06-28": "c0a1b77f9b40c5d423d8a8a1a0066970a56067b450c9768311cec8b92204f637", "2025-06-29": "8ea0860a350eac1abc418eb8c60b3b4e1bec54bfef51a3f310f8912b08b3f225"}

# file of a metric -> kind of signal and what the name of the unit is
A25_POD = {"pod_cpu_usage": ("cpu", ""), "pod_memory_working_set_bytes": ("mem", ""), "pod_fs_reads_bytes": ("disk", ""), "pod_fs_writes_bytes": ("disk", ""),
           "pod_network_receive_bytes": ("net", ""), "pod_network_transmit_bytes": ("net", "")}
A25_NODE = {"node_cpu_usage_rate": ("cpu", ""), "node_memory_usage_rate": ("mem", ""), "node_filesystem_usage_rate": ("disk", ".fs"), "node_disk_read_bytes_total": ("disk", ""),
            "node_disk_written_bytes_total": ("disk", ""), "node_network_receive_bytes_total": ("net", ""), "node_network_transmit_bytes_total": ("net", ""), "node_sockstat_TCP_inuse": ("socket", "")}
A25_DB = {"tidb_cpu_usage": ("cpu", ""), "tidb_memory_usage": ("mem", ""), "tidb_duration_95th": ("latency-90", ""), "tidb_failed_query_ops": ("error", ""), "tidb_qps": ("workload", ""),
          "tidb_connection_count": ("socket", ""), "tikv_cpu_usage": ("cpu", ""), "tikv_memory_usage": ("mem", ""), "tikv_read_mbps": ("disk", ""), "tikv_write_wal_mbps": ("disk", ""),
          "tikv_store_size": ("disk", ".fs"), "tikv_grpc_qps": ("workload", ""), "tikv_raft_propose_wait": ("latency-90", ""), "pd_cpu_usage": ("cpu", ""), "pd_memory_usage": ("mem", "")}


NO_SPANS = ("adservice", "currencyservice", "paymentservice")                         # these three send none; their minute tables are used throughout


def iso_seconds(c):
    return ((pd.to_datetime(c, utc=True, format="ISO8601", errors="coerce") - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()).to_numpy(float)


def a25_metric(name, b):
    """One metric file -> t, name, value in the common form, or None if it is not one of the signals used."""
    f = os.path.basename(name)
    m = re.match(r"infra_(pod|node)_(.+)_\d{4}-\d\d-\d\d\.parquet$", f)
    if m and m.group(2) in (A25_POD if m.group(1) == "pod" else A25_NODE):
        kpi = m.group(2)
        kind, end = (A25_POD if m.group(1) == "pod" else A25_NODE)[kpi]
        d = pd.read_parquet(io.BytesIO(b))
        if m.group(1) == "pod":
            d = d[d["pod"].astype(str).str.match(r"^[a-z-]+-\d+$")].reset_index(drop=True)          # example-ant-... are test jobs of the platform
            unit = d["pod"].astype(str)
            name = unit.map({u: f"{unit_of(u)}@{u}{end}_{kind}" for u in unit.unique()})
        elif end == ".fs":
            name = d["kubernetes_node"].astype(str) + "@" + d["mountpoint"].astype(str).str.replace("_", "-") + "_" + kind
        else:
            name = d["kubernetes_node"].astype(str) + (f"@{end}" if end else "") + "_" + kind
        x = pd.DataFrame({"t": iso_seconds(d["time"]) + LATE["a25"], "name": name, "value": pd.to_numeric(d[kpi], errors="coerce")})
        return x.groupby(["name", "t"], as_index=False).value.sum(min_count=1) if end != ".fs" else x.groupby(["name", "t"], as_index=False).value.max()
    m = re.match(r"infra_((tidb|tikv|pd)_(.+))_\d{4}-\d\d-\d\d\.parquet$", f)
    if m and m.group(1) in A25_DB:
        kind, end = A25_DB[m.group(1)]
        d = pd.read_parquet(io.BytesIO(b))
        x = pd.DataFrame({"t": iso_seconds(d["time"]) + LATE["a25"], "value": pd.to_numeric(d[m.group(3)], errors="coerce")})
        x = x.groupby("t", as_index=False).value.sum(min_count=1)
        return x.assign(name=f"tidb-{m.group(2)}" + (f"@{end}" if end else "") + "_" + kind)[["name", "t", "value"]]
    m = re.match(r"service_([a-z]+service|frontend)_\d{4}-\d\d-\d\d\.parquet$", f)
    if m and "/apm/service/" in name:
        d = pd.read_parquet(io.BytesIO(b))
        t, own = iso_seconds(d["time"]) + LATE["apm"], m.group(1) in NO_SPANS
        return pd.concat([pd.DataFrame({"name": m.group(1) + (f"_{kind}" if own else f"@apm_tx-{aside}"), "t": t, "value": pd.to_numeric(d[c], errors="coerce") / u}) for c, kind, aside, u in
                          (("rrt", "latency-90", "latency", 1000.0), ("error", "error", "error", 60.0), ("request", "workload", "load", 60.0))], ignore_index=True)
    return None


STATUS = ("rpc.grpc.status_code", "status.code", "http.status_code", "http.response.status_code", "error", "otel.status_code")


def a25_spans(b, windows):
    """Spans of one hour that begin in one of the windows: t (s), dur (ms), service, err. A span failed if its call ended with a
    gRPC code from 1 to 16, an HTTP code from 500 on, or the word error."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    tab = pq.read_table(io.BytesIO(b), columns=["startTime", "duration", "tags", "process"])
    tab = tab.filter(pa.array(in_windows(tab.column("startTime").to_numpy() / 1e6, [(lo - 30, hi) for lo, hi in windows])))
    if not len(tab):
        return None
    name = pc.struct_field(tab.column("process").combine_chunks(), "serviceName").dictionary_encode()
    known = np.array(["redis-cart" if x == "redis" else unit_of(str(x)) for x in name.dictionary.to_pylist()], dtype=object)      # the cache is called so elsewhere
    tags = tab.column("tags").combine_chunks()
    flat = pc.list_flatten(tags)
    hit = pc.is_in(pc.struct_field(flat, "key"), value_set=pa.array(STATUS))
    row = pc.list_parent_indices(tags).filter(hit).to_numpy(zero_copy_only=False)
    key, val = (pc.struct_field(flat, c).filter(hit).cast(pa.string()).to_pandas().fillna("").str.lower() for c in ("key", "value"))
    n, http = pd.to_numeric(val, errors="coerce"), key.str.startswith("http")
    bad = np.where(key == "error", val == "true", (val == "error") | (http & (n >= 500)) | (~http & (n >= 1) & (n <= 16)))
    err = np.zeros(len(tab), dtype=bool)
    err[row[bad.astype(bool)]] = True
    return pd.DataFrame({"t": tab.column("startTime").to_numpy() / 1e6, "dur": tab.column("duration").to_numpy() / 1e3, "service": known[name.indices.to_numpy(zero_copy_only=False)], "err": err})


def safe(job):
    """Run one piece of work in a worker; an error comes back as text, because some errors cannot travel between processes."""
    f, j = job
    try:
        return globals()[f](j)
    except Exception:
        return {"error": traceback.format_exc()[-1500:]}


def results(pool, f, todo):
    for r in pool.imap_unordered(safe, [(f, j) for j in todo], chunksize=1):
        if "error" in r:
            raise RuntimeError(f"{f}: {r['error']}")
        yield r


def a25_day(j):
    """One archive (one day, UTC+8): cut out what belongs to the wanted incidents and write one piece per incident."""
    entry, md5, todo, chatty = j
    t1 = time.time()
    h = L.download(L.hf_url(A25, entry["path"], A25_REV), "data/" + entry["path"], size=entry["size"], sha256=entry["sha256"], md5=md5, parts=4, piece=32 << 20)
    day = entry["path"][:10]
    if "127.0.0.1" not in L.HF and h["sha256"] != A25_SHA[day]:
        raise RuntimeError(f"{day}: not the archive of the authors")
    a = pd.Timestamp(day, tz="Asia/Shanghai").timestamp()
    need = {f"{int((x - a) // 3600):02d}" for i in todo for x in np.arange(i["lo"] - 30, i["hi"] + 600, 300) if a <= x < a + 86400}
    met, spans, n, seen, hours = [], [], 0, [], []
    with tarfile.open(h["path"], mode="r|gz") as t:
        for m in t:
            f = os.path.basename(m.name)
            if not m.isfile() or f.startswith("._") or not f.endswith(".parquet"):
                continue
            n += 1
            if "/trace-parquet/" in m.name:
                hh = re.search(r"_(\d\d)-\d\d-\d\d\.parquet$", f)
                if hh:
                    hours.append(hh.group(1))
                if hh and hh.group(1) in need:
                    b = t.extractfile(m).read()
                    if chatty and not seen:
                        seen.append(peek(b))
                    x = a25_spans(b, [(i["lo"], i["hi"]) for i in todo])
                    if x is not None:
                        spans.append(x)
            elif "/metric-parquet/" in m.name:
                x = a25_metric(m.name, t.extractfile(m).read())
                if x is not None:
                    met.append(x)
    met = pd.concat(met, ignore_index=True) if met else None
    spans = pd.concat(spans, ignore_index=True) if spans else None
    for i in todo:
        f = f"data/pieces/{i['name'].replace('/', '_')}.{day}"
        if met is not None:
            x = met[(met.t >= i["lo"]) & (met.t < i["hi"])]
            if len(x):
                x.to_parquet(f + ".metrics", index=False)
        if spans is not None:
            x = spans[(spans.t >= i["lo"] - 30) & (spans.t < i["hi"])]
            if len(x):
                x.to_parquet(f + ".spans", index=False)
    os.remove(h["path"])                                                              # our own copy of a public file, to keep the disk free
    return {"day": day, "bytes": h["bytes"], "sha256": h["sha256"], "md5_as_printed": h["md5"] == md5, "sha256_of_the_authors": h["sha256"] == A25_SHA[day], "files": n, "load_s": h["seconds"], "seconds": round(time.time() - t1, 1), "span_files": " ".join(sorted(hours)), "look": seen}


def peek(b):
    import pyarrow.parquet as pq
    p = pq.ParquetFile(io.BytesIO(b))
    r = next(p.iter_batches(batch_size=2)).to_pylist()
    return str(p.schema_arrow)[:1500] + "\n" + "\n".join(str(x)[:1800] for x in r)


def quiet_day(lab, day="2025-06-29", every=2100):
    """Made-up times on a day without any labelled fault, written like incidents without a faulty service."""
    a = pd.Timestamp(day, tz="Asia/Shanghai").timestamp()
    assert not ((lab.end > a - 3600) & (lab.start < a + 86400)).any(), "a labelled fault lies on the quiet day"
    t = np.arange(a + BACK + 60, a + 86400 - AHEAD, every)[:40]
    return pd.DataFrame({"name": [f"a25/quiet-{int(x)}" for x in t], "system": "a25", "suite": "aiops2025", "root": "(none)", "fault": "(none)", "level": "", "start": t, "end": t, "lo": (t - BACK).astype(np.int64), "hi": (t + AHEAD).astype(np.int64),
                         "order": np.arange(len(t)), "n_required": 0, "n_injected": 0, "edges": -1})


def a25(half, pool, lab):
    want = quiet_day(lab) if half == "quiet" else lab[lab.name.map(IN_HALF[half])]
    tree = {e["path"]: e for e in L.hf_tree(A25, revision=A25_REV)}
    L.download(L.hf_url(A25, "checksums.md5", A25_REV), "data/a25_md5")
    md5 = {x.split()[1]: x.split()[0] for x in open("data/a25_md5") if x.strip()}
    days = {n: (pd.Timestamp(n[:10], tz="Asia/Shanghai").timestamp(), e) for n, e in tree.items() if n.endswith(".tar.gz")}
    OUT["a25_files"] = {"archives": len(days), "bytes": int(sum(e["size"] for _, e in days.values())), "md5_named": len(md5)}
    say("AIOps 2025:", json.dumps(OUT["a25_files"]))
    todo = []
    for n, (a, e) in sorted(days.items()):
        q = want[(want.hi > a) & (want.lo - 30 < a + 86400)]
        if len(q):
            todo.append((e, md5.get(n), q.to_dict("records"), half in ("reader", "quiet")))
    got = []
    for r in results(pool, "a25_day", todo):
        for x in r.pop("look"):
            print("first spans of the first file read:\n" + x, flush=True)
        got.append(r)
        say("archive", json.dumps(r))
    OUT["a25_archives"] = got
    there = {(r["day"], h) for r in got for h in r["span_files"].split()}
    hour = pd.to_datetime(want.start, unit="s", utc=True).dt.tz_convert("Asia/Shanghai")
    want = want.assign(span_file=[(x.strftime("%Y-%m-%d"), x.strftime("%H")) in there for x in hour])
    say("faults in an hour without span file:", int((~want.span_file).sum()), "of", len(want))
    return [(i, sorted(f"data/pieces/{i['name'].replace('/', '_')}.{n[:10]}" for n in days)) for i in want.to_dict("records")]


# ------------------------------------------------------------------------------------------------ OpenRCA 1.0
ORCA, ORCA_REV = "cdreetz/OpenRCA", "7a29a7c3600cc07b7760a6c5097d36ac8573f039"
ORCA_DIR = {"bank": "Bank", "market1": "Market/cloudbed-1", "market2": "Market/cloudbed-2", "telecom": "Telecom"}
LASTS = 600                                                  # the labels give no end: ten minutes are assumed when the record of the next one is cut
# (pattern of the metric name, kind of signal, what is added to the name of the unit)
KPI = {"bank": ((r"OSLinux-CPU_CPU_CPUCpuUtil$", "cpu", ""), (r"JVM-Operating System_\d+_JVM_JVM_CPULoad$", "cpu", ".jvm"), (r"OSLinux-OSLinux_MEMORY_MEMORY_NoCacheMemPerc$", "mem", ""),
                (r"JVM-Memory_\d+_JVM_Memory_HeapMemoryUsed$", "mem", ".jvm"), (r"OSLinux-OSLinux_LOCALDISK_LOCALDISK-(\w+)_DSKPercentBusy$", "disk", ".busy"),
                (r"OSLinux-OSLinux_LOCALDISK_LOCALDISK-(\w+)_DSKReadWrite$", "disk", ".io"),
                (r"OSLinux-OSLinux_FILESYSTEM_(.*)_FSCapacity$", "disk", ".fs"), (r"OSLinux-OSLinux_NETWORK_(\w+)_NETKBTotalPerSec$", "net", ""), (r"OSLinux-OSLinux_NETWORK_NETWORK_TotalTcpConnNum$", "socket", "")),
       "market": ((r"container_cpu_usage_seconds$", "cpu", ""), (r"container_memory_working_set_MB$", "mem", ""), (r"container_fs_reads_MB\./dev/(\w+)$", "disk", ""), (r"container_fs_writes_MB\./dev/(\w+)$", "disk", ""),
                  (r"container_network_receive_MB\.(\w+)$", "net", ""), (r"container_network_transmit_MB\.(\w+)$", "net", ""), (r"container_sockets$", "socket", ""),
                  (r"system\.cpu\.pct_usage$", "cpu", ""), (r"system\.mem\.pct_usage$", "mem", ""), (r"system\.io\.util$", "disk", ".busy"), (r"system\.io\.rkb_s$", "disk", ".io"), (r"system\.io\.wkb_s$", "disk", ".io"),
                  (r"system\.disk\.pct_usage$", "disk", ".fs"), (r"system\.net\.bytes_rcvd$", "net", ""), (r"system\.net\.bytes_sent$", "net", ""), (r"system\.tcp\.connect\.num$", "socket", "")),
       "telecom": ((r"container_cpu_used$", "cpu", ""), (r"container_mem_used$", "mem", ""), (r"container_session_used$", "socket", ""), (r"CPU_util_pct$", "cpu", ""), (r"Memory_used_pct$", "mem", ""),
                   (r"Disk_io_util$", "disk", ".busy"), (r"Disk_rd_kbs$", "disk", ".r"), (r"Disk_wr_kbs$", "disk", ".w"), (r"Incoming_network_traffic$", "net", ".rx"), (r"Outgoing_network_traffic$", "net", ".tx"),
                   (r"ss_total$", "socket", ""), (r"CPU_Used_Pct$", "cpu", ""), (r"MEM_Used_Pct$", "mem", ""), (r"Physical_Read_Per_Sec$", "disk", ".r"), (r"Redo_Per_Sec$", "disk", ".w"), (r"Sess_Connect$", "socket", ""),
                   (r"Proc_Used_Pct$", "socket", ".proc"), (r"Call_Per_Sec$", "workload", ""), (r"tnsping_result_time$", "latency-90", ""), (r"used_memory$", "mem", ""), (r"connected_clients$", "socket", ""),
                   (r"instantaneous_ops_per_sec$", "workload", ""))}
MET_FILES = ("metric_container.csv", "metric_node.csv", "metric_service.csv", "metric_middleware.csv", "metric_app.csv")
SPAN_COLS = {"bank": ["timestamp", "cmdb_id", "duration"], "market": ["timestamp", "cmdb_id", "duration", "status_code"], "telecom": ["callType", "startTime", "elapsedTime", "success", "cmdb_id", "dsName", "serviceName"]}


def official(path, local):
    """The files come from a copy; each is compared with the CRC-32 that stands in the archives of the authors' public folder
    (openrca_official_crc.csv, read from the directories of these archives by the job DC-D06e)."""
    if "127.0.0.1" in L.HF:                                                           # made-up files of the test
        return
    want = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "openrca_official_crc.csv"), dtype={"crc32": str}).set_index("path").loc[path]
    c, n = 0, 0
    with open(local, "rb") as f:
        while b := f.read(1 << 24):
            c, n = zlib.crc32(b, c), n + len(b)
    if n != int(want["size"]) or f"{c:08x}" != want["crc32"]:
        raise RuntimeError(f"{path}: not the file of the authors")


def orca_labels(s):
    h = L.download(L.hf_url(ORCA, f"{ORCA_DIR[s]}/record.csv", ORCA_REV), f"data/{s}_record.csv")
    official(f"{ORCA_DIR[s]}/record.csv", h["path"])
    d = pd.read_csv(h["path"]).sort_values(["timestamp", "component"], ignore_index=True)
    OUT[s + "_labels"] = {"revision": ORCA_REV, "sha256": h["sha256"], "incidents": len(d)}
    root = [unit_of(str(c)) if s.startswith("market") and not str(c).startswith("node-") else str(c) for c in d.component]
    t = d.timestamp.astype(float)
    return finish_labels(pd.DataFrame({"name": [f"{s}/{int(x)}-{c}" for x, c in zip(d.timestamp, d.component)], "system": s, "suite": "openrca1", "root": root, "fault": d.reason.str.replace(" ", "-"),
                                       "level": d.level, "start": t, "end": t + LASTS}))


def batches(path, cols):
    """Some columns of a large CSV file as a stream of tables of strings, with little memory."""
    import pyarrow as pa
    import pyarrow.csv as pv
    bad = [0]

    def skip(row):
        bad[0] += 1
        return "skip"
    r = pv.open_csv(path, read_options=pv.ReadOptions(block_size=1 << 26, use_threads=False), parse_options=pv.ParseOptions(newlines_in_values=False, invalid_row_handler=skip),
                    convert_options=pv.ConvertOptions(include_columns=cols, column_types={c: pa.string() for c in cols}, strings_can_be_null=True))
    for b in r:
        yield b
    if bad[0]:
        print("rows left out of", path, bad[0], flush=True)


def in_windows(t, windows):
    keep = np.zeros(len(t), dtype=bool)
    for lo, hi in windows:
        keep |= (t >= lo) & (t < hi)
    return keep


def to_float(col):
    import pyarrow as pa
    import pyarrow.compute as pc
    try:
        return pc.cast(col, pa.float64()).to_numpy(zero_copy_only=False)
    except pa.ArrowInvalid:
        return pd.to_numeric(pd.Series(col.to_pylist()), errors="coerce").to_numpy(float)


def orca_spans(path, fam, windows):
    """Spans in the form t (s), dur (ms), service, err. Of the telecom system a database call counts for the container that
    made it and for the database, a call of the service bus for its host and for the service that users see (osb_001)."""
    import pyarrow as pa
    out, time_col = [], "startTime" if fam == "telecom" else "timestamp"
    for b in batches(path, SPAN_COLS[fam]):
        t = to_float(b.column(b.schema.get_field_index(time_col))) / 1e3
        keep = in_windows(t, [(lo - 30, hi) for lo, hi in windows])
        if keep.any():
            out.append(b.filter(pa.array(keep)).to_pandas())
    if not out:
        return None
    d = pd.concat(out, ignore_index=True)
    t, dur = pd.to_numeric(d[time_col], errors="coerce") / 1e3, pd.to_numeric(d["elapsedTime" if fam == "telecom" else "duration"], errors="coerce") / (1e3 if fam == "market" else 1.0)
    if fam == "bank":
        x = pd.DataFrame({"t": t, "dur": dur, "service": d.cmdb_id, "err": False})
    elif fam == "market":
        code = d.status_code.fillna("0").astype(str).str.lower()
        n = pd.to_numeric(code, errors="coerce")
        x = pd.DataFrame({"t": t, "dur": dur, "service": d.cmdb_id.map({p: unit_of(str(p)) for p in d.cmdb_id.unique()}),
                          "err": ((n >= 1) & (n <= 16)) | (n >= 500) | (n.isna() & ~code.isin(["ok", "", "nan", "none"]))})
    else:
        x = pd.DataFrame({"t": t, "dur": dur, "service": d.cmdb_id, "err": d.success.astype(str).str.lower().eq("false")})
        db = x[(d.callType == "JDBC") & d.dsName.notna()].assign(service=d.dsName)
        osb = x[d.callType == "OSB"].assign(service=d.serviceName)
        x = pd.concat([x, db, osb], ignore_index=True)
    return x[np.isfinite(x.t) & np.isfinite(x.dur) & x.service.notna()].reset_index(drop=True)


def orca_metrics(path, fam, windows, unused):
    """One metric file -> t, name, value in the common form."""
    f, d = os.path.basename(path), []
    for c in pd.read_csv(path, chunksize=1_000_000, on_bad_lines="skip"):
        tc = "startTime" if "startTime" in c else "timestamp"
        t = pd.to_numeric(c[tc], errors="coerce").to_numpy(float)
        t = (t / 1e3 if np.nanmedian(t) > 1e11 else t) + LATE[fam]
        k = in_windows(t, windows)
        if k.any():
            d.append(c[k].assign(t=t[k]))
    if not d:
        return None
    d = pd.concat(d, ignore_index=True)
    if f == "metric_app.csv" and "tc" in d:                     # bank: response time, success and response rate, number of each transaction; kinds that the reader of the design step skips
        return pd.concat([pd.DataFrame({"t": d.t, "name": d.tc.astype(str) + end, "value": v}) for end, v in
                          (("_tx-latency", d.mrt), ("_tx-error", 200.0 - d.sr - d.rr), ("_tx-load", d.cnt))], ignore_index=True)
    if "kpi_name" not in d and "name" not in d:                                      # the per-minute tables of services repeat what the spans say
        return None
    kpi, unit = d["kpi_name" if "kpi_name" in d else "name"].astype(str), d.cmdb_id.astype(str)
    out = []
    for k in kpi.unique():
        hit = next(((m, kind, end) for m, kind, end in ((re.match(p, k), kind, end) for p, kind, end in KPI[fam]) if m), None)
        if hit is None:
            unused[k] = unused.get(k, 0) + int((kpi == k).sum())
            continue
        m, kind, end = hit
        q = d[kpi == k]
        u = unit[q.index]
        part = end + "".join("." + re.sub(r"[_@]", "-", x) for x in m.groups())
        if fam == "market":
            pod = u.str.replace(r"^node-\d+\.", "", regex=True)
            name = pod.map({p: (p + (f"@{part}" if part else "")) if p.startswith("node-") else f"{unit_of(p)}@{p}{part}" for p in pod.unique()})
        elif "itemid" in q:                                                          # several cards or disks of one machine
            many = q.groupby("cmdb_id").itemid.nunique().max() > 1
            name = u + ("@" + part + "." + q.itemid.astype(str) if many else f"@{part}" if part else "")
        else:
            name = u + (f"@{part}" if part else "")
        out.append(pd.DataFrame({"t": q.t, "name": name + "_" + kind, "value": pd.to_numeric(q["value"], errors="coerce")}))
    return pd.concat(out, ignore_index=True) if out else None


def orca_day(j):
    """One file of one day: cut out what belongs to the wanted incidents, one piece per incident."""
    s, e, todo, chatty = j
    t1, fam, f = time.time(), "market" if s.startswith("market") else s, os.path.basename(e["path"])
    h = L.download(L.hf_url(ORCA, e["path"], ORCA_REV), "data/" + e["path"], size=e["size"], sha256=e["sha256"], parts=4, piece=64 << 20)
    official(e["path"], h["path"])
    windows, unused, day = [(i["lo"], i["hi"]) for i in todo], {}, e["path"].split("/")[-3]
    spans = f == "trace_span.csv"
    d = orca_spans(h["path"], fam, windows) if spans else orca_metrics(h["path"], fam, windows, unused)
    for i in todo if d is not None else ():
        x = d[(d.t >= i["lo"] - (30 if spans else 0)) & (d.t < i["hi"])]
        if len(x):
            x.to_parquet(f"data/pieces/{i['name'].replace('/', '_')}.{day}.{f[:-4]}" + (".spans" if spans else ".metrics"), index=False)
    os.remove(h["path"])                                                              # our own copy of a public file, to keep the disk free
    return {"file": e["path"], "bytes": h["bytes"], "sha256": h["sha256"], "rows": 0 if d is None else len(d), "load_s": h["seconds"], "seconds": round(time.time() - t1, 1), "unused": unused if chatty else {}}


def orca(s):
    def read(half, pool, lab):
        want = lab[lab.name.map(IN_HALF[half])]
        todo = []
        for e in L.hf_tree(ORCA, ORCA_DIR[s] + "/telemetry", ORCA_REV):
            m = re.search(r"/(\d{4})_(\d\d)_(\d\d)/(metric|trace)/(\w+\.csv)$", e["path"])
            if not m or m.group(5) not in MET_FILES + ("trace_span.csv",):
                continue
            a = pd.Timestamp("-".join(m.groups()[:3]), tz="Asia/Shanghai").timestamp()
            q = want[(want.hi > a) & (want.lo - 30 < a + 86400)]
            if len(q):
                todo.append((s, e, q.to_dict("records"), half == "reader"))
        todo.sort(key=lambda x: -x[1]["size"])
        got = []
        for r in results(pool, "orca_day", todo):
            u = r.pop("unused")
            if u:
                print(f"signals not used, {r['file']}:", ", ".join(sorted(u)), flush=True)
            got.append(r)
        OUT[s + "_files"] = {"files": len(got), "bytes": sum(r["bytes"] for r in got), "list_sha256": hashlib.sha256("\n".join(sorted(r["file"] + " " + r["sha256"] for r in got)).encode()).hexdigest()}
        say(s, json.dumps(OUT[s + "_files"]), "slowest", sorted(((r["seconds"], r["file"]) for r in got), reverse=True)[:3])
        have = {}
        for f in os.listdir("data/pieces"):
            have.setdefault(f.split(".20")[0], set()).add(re.sub(r"\.(spans|metrics)$", "", f))
        return [(i, sorted("data/pieces/" + f for f in have.get(i["name"].replace("/", "_"), ()))) for i in want.to_dict("records")]
    return read


# ------------------------------------------------------------------------------------------------ DejaVu A: the telecom system again, more incidents, minutes only
ISP_KPI = ((r"container_cpu_used$|CPU_util_pct$|CPU_Used_Pct$", "cpu", ""), (r"container_mem_used$|Memory_used_pct$|MEM_Used_Pct$", "mem", ""), (r"container_session_used$|ss_total$|Sess_Connect$", "socket", ""),
           (r"Proc_Used_Pct$", "socket", ".proc"), (r"Disk_io_util$", "disk", ".busy"), (r"Physical_Read_Per_Sec$", "disk", ".r"), (r"Redo_Per_Sec$", "disk", ".w"),
           (r"Incoming_network_traffic$|Outgoing_network_traffic$", "net", ""), (r"cost$", "latency-90", ""), (r"count$", "workload", ""), (r"succ_rate$", "error", ""))


def isp_file(n):
    return L.download(L.zenodo_url("6955909", n), "data/" + n, md5=L.DEJAVU[n], parts=8, piece=32 << 20)


def isp_labels():
    """188 faults of the telecom system: 78 from 10 April and 110 from 29 May 2020 on. A fault at two places has two units."""
    d = []
    for n in ("A1.zip", "A2.zip"):
        with zipfile.ZipFile(isp_file(n)["path"]) as z:
            d.append(pd.read_csv(io.BytesIO(z.read(n[:2] + "/faults.csv"))).assign(archive=n[:2]))
    d = pd.concat(d, ignore_index=True)
    root = ["|".join(sorted({p.split(" ")[0] for p in x.split(";")})) for x in d.root_cause_node]
    fault = ["+".join(sorted({re.sub(r"\s+", "-", p.strip()) for p in x.split(";")})) for x in d.fault_description]
    t = d.timestamp.astype(float)
    OUT["isp_labels"] = {"record": "Zenodo 6955909", "incidents": len(d)}
    return finish_labels(pd.DataFrame({"name": [f"isp/{int(x)}-{r}" for x, r in zip(d.timestamp, root)], "system": "isp", "suite": "dejavu", "root": root, "fault": fault, "level": d.object, "start": t, "end": t + LASTS}))


def isp(half, pool, lab):
    want, out = lab[lab.name.map(IN_HALF[half])], []
    for n in ("A1.zip", "A2.zip"):
        with zipfile.ZipFile(isp_file(n)["path"]) as z:
            m = pd.read_csv(io.BytesIO(z.read(n[:2] + "/metrics.csv")), usecols=["name", "timestamp", "value"])
        names, unused = {}, []
        for x in m["name"].unique():
            u, k = str(x).split("##", 1) if "##" in str(x) else ("", str(x))
            hit = next(((kind, end) for p, kind, end in ISP_KPI if re.match(p, k)), None)
            if hit and u:
                names[x] = f"{u}@{hit[1]}_{hit[0]}" if hit[1] else f"{u}_{hit[0]}"
            else:
                unused.append(k)
        if half == "reader":
            print(n, "signals not used:", ", ".join(sorted(set(unused))), "| units:", sorted({v.rsplit("_", 1)[0].split("@")[0] for v in names.values()}), flush=True)
        m = m[m["name"].isin(names)].assign(name=lambda d: d["name"].map(names), t=lambda d: d.timestamp.astype(float) + LATE["isp"])
        m.loc[m["name"].str.endswith("_error"), "value"] = 1.0 - m.loc[m["name"].str.endswith("_error"), "value"]                # share of failed calls
        for i in want.to_dict("records"):
            x = m[(m.t >= i["lo"]) & (m.t < i["hi"])]
            if len(x):
                f = f"data/pieces/{i['name'].replace('/', '_')}.{n[:2]}"
                x[["t", "name", "value"]].to_parquet(f + ".metrics", index=False)
                out.append((i["name"], f))
    return [(i, [f for a, f in out if a == i["name"]]) for i in want.to_dict("records")]


# ------------------------------------------------------------------------------------------------ what the plan of the second test must know
def pack_events(rows, path):
    """The design step's format of DC-03: xz of an npz."""
    case = pd.DataFrame([{k: v for k, v in r.items() if k not in ("events", "look", "noise", "noise_minutes", "clock", "more")} | {"n_events": len(r["events"])} for r in rows])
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
    """From the labels alone: kinds (faulty service x fault) in all, and in the opened part."""
    lab = lab.assign(kind=lab.root + " x " + lab.fault, here=lab.name.map(IN_HALF[half]), left_out=lab.name.isin(READER))
    k = lab.groupby(["system", "root", "fault"]).here.agg(["size", "sum"]).reset_index().rename(columns={"size": "all", "sum": "opened"})
    s = []
    for n, x in lab.groupby("system", sort=False):
        t, y = x[~x.left_out], np.diff(np.sort(x.start.to_numpy())) / 60
        seen, again = set(), 0
        for q in t.sort_values("start").kind:
            again += q in seen
            seen.add(q)
        s.append({"system": n, "incidents": len(x), "left_out": int(x.left_out.sum()), "opened": int(x.here.sum()), "faulty_units": x.root.nunique(), "fault_types": x.fault.nunique(), "kinds": t.kind.nunique(),
                  "kinds_twice": int((t.kind.value_counts() > 1).sum()), "kind_seen_before": round(again / max(len(t), 1), 3), "largest_kind": int(t.kind.value_counts().iloc[0]), "days": x.start.floordiv(86400).nunique(),
                  "gap_min_q10": round(float(np.quantile(y, .1)), 1), "gap_min_q50": round(float(np.quantile(y, .5)), 1), "record_before_s_q10": float((x.start - x.lo).quantile(.1)), "record_after_s_q10": float((x.hi - x.start).quantile(.1))})
    return k, pd.DataFrame(s)


def facts(path, sha, wait=60):
    """Kinds of silence and of questions in the opened part, with the design step's own functions."""
    a = Alarms.load(path, sha)
    z = np.load(io.BytesIO(lzma.decompress(open(path, "rb").read())))
    raw = pd.DataFrame({"case": z["case"].astype(int), "service": z["services"].astype(str)[z["service"]], "kind": z["kinds"].astype(str)[z["kind"]], "at": z["s0"].astype(int), "s1": z["s1"].astype(int)})
    c = a.cases
    inc = c[["name", "system", "root", "fault", "level", "first", "last", "recorded_before", "recorded_after", "series", "services", "root_series", "root_live", "spans", "source", "first_span", "n_events"] + (["span_file"] if "span_file" in c else [])].copy()
    root = [set(r.split("|")) for r in c.root.astype(str)]
    raw["own"], raw["known"] = [s in root[i] for i, s in zip(raw.case, raw.service)], raw.kind.map(lambda k: k in KIND)
    entry = [ENTRY[s] for s in c.system]
    at_entry, user = np.array([s in entry[i] for i, s in zip(raw.case, raw.service)], dtype=bool), raw.kind.map(lambda k: KIND.get(k, -1) in USER_FACING)
    first = lambda m: raw[m & (raw["at"] >= 0)].groupby("case")["at"].min()                                                     # noqa: E731
    for n, m in (("own_first", raw.own & raw.known), ("own_first_any_kind", raw.own), ("own_gone", raw.own & (raw.kind == "gone"))):
        inc[n] = first(m).reindex(range(len(c))).to_numpy()
    inc["own_kinds"] = ["|".join(sorted(set(raw.kind[raw.own & (raw.case == i) & (raw["at"] >= 0)]))) for i in range(len(c))]
    inc["hours_before"] = np.maximum(-inc["first"] - 60, 0) / 3600.0
    for n, m in (("entry_alarms_before", at_entry & user & (raw.s1 != 32767)), ("all_alarms_before", raw.known)):
        inc[n] = raw[m & (raw["at"] < 0)].groupby("case").size().reindex(range(len(c))).fillna(0).to_numpy()
    for s in sorted(c.system.unique()):
        ids = np.flatnonzero((c.system == s).to_numpy())
        for who, e, sev in (("entry", ENTRY[s], 1), ("any", None, 2)):
            q = first_alarm(a, ids, e, sev)
            if not len(q.case):
                continue
            t = near(a, q, wait=wait)
            one_each = one_per_service(t, t.severity.astype(float))
            for n, v in ((f"{who}_asks_at", q.time), (f"{who}_spoke", t.spoke().astype(float)), (f"{who}_alarms", np.bincount(t.question, minlength=t.n)), (f"{who}_lines", np.bincount(t.question[one_each], minlength=t.n))):
                if n not in inc:
                    inc[n] = np.nan
                inc.loc[q.case, n] = np.asarray(v, dtype=float)
    for n in ("entry_asks_at", "entry_spoke", "entry_alarms", "entry_lines", "any_asks_at", "any_spoke"):
        if n not in inc:
            inc[n] = np.nan

    def line(x):
        q = x[x.entry_asks_at.notna()]
        return pd.Series({"incidents": len(x), "entry_asks": len(q) / len(x), "after_s_q50": q.entry_asks_at.median(), "faulty_spoke": q.entry_spoke.mean(), "faulty_silent_all_along": x.own_first.isna().mean(),
                          "same_with_gone": x.own_first_any_kind.isna().mean(), "any_asks": x.any_asks_at.notna().mean(), "alarms_near": q.entry_alarms.median(), "lines_near": q.entry_lines.median(),
                          "entry_alarms_per_quiet_hour": x.entry_alarms_before.sum() / max(x.hours_before.sum(), 1e-9), "all_alarms_per_quiet_hour": x.all_alarms_before.sum() / max(x.hours_before.sum(), 1e-9)})

    return inc, {"by_system": inc.groupby("system").apply(line, include_groups=False).reset_index(), "by_fault": inc.groupby(["system", "fault"]).apply(line, include_groups=False).reset_index()}


LABELS = {"a25": a25_labels, "isp": isp_labels, **{s: (lambda s=s: orca_labels(s)) for s in ORCA_DIR}}
READ = {"a25": a25, "isp": isp, **{s: orca(s) for s in ORCA_DIR}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--half", choices=tuple(IN_HALF), default="none")
    p.add_argument("--sets", default="a25")
    p.add_argument("--history", default="300", help="look-back of the rule for minute metrics in seconds; 300,1200 writes two files, the second one with _h1200 in its name")
    a = p.parse_args()
    histories = [int(x) for x in a.history.split(",")]
    global BACK
    BACK = max(BACK, 600 + max(histories))                                             # an alarm ten minutes before the fault needs its history as well
    for d in ("out", "data", "data/pieces"):
        os.makedirs(d, exist_ok=True)
    OUT.update(half=a.half, reader_incidents=sorted(READER), sets_failed={}, failed={}, events={}, facts={})
    labels = []
    with get_context("spawn").Pool(a.jobs, maxtasksperchild=20) as pool:
        for s in a.sets.split(","):
            try:
                lab = LABELS[s]()
                labels.append(lab)
                if a.half == "none":
                    continue
                jobs = READ[s](a.half, pool, lab)
                got = list(pool.imap_unordered(one, [(*j, histories) for j in jobs], chunksize=1))
                rows = sorted((g for g in got if "error" not in g), key=lambda r: r["order"])
                OUT["failed"][s] = [f"{g['name']}: {g['error']}" for g in got if "error" in g][:40]
                say(f"{s}: alarms of {len(rows)} incidents, {len(got) - len(rows)} failed", OUT["failed"][s][:3])
                for r in rows:
                    if "look" in r:
                        print(f"\n=== reader incident {r['name']}: {r['root']} x {r['fault']}, {r['spans']} spans\n{r['look']}\n", flush=True)
                if not rows:
                    continue
                if a.half == "quiet":
                    q = noise_table(rows, ENTRY[s])
                    OUT["quiet"] = json.loads(q.to_json(orient="records"))
                    c = pd.concat([r["clock"] for r in rows if len(r["clock"])], ignore_index=True)
                    c = c.groupby("metric").agg(stretches=("values", "size"), second=("second of the minute", "median"), best_lag=("best lag", "median"), r_60_before=("r at -60 s", "median"), r_0=("r at 0 s", "median")).reset_index()
                    OUT["clock"] = json.loads(c.to_json(orient="records"))
                    show("which minute does a minute value describe? median over the stretches", c.sort_values("r_60_before", ascending=False), 40)
                    show(f"{s}: {len(rows)} quiet stretches of {AHEAD} s; the rule of the paper has a history of 300 s", q.set_index("history_s").T.reset_index())
                    q = noise_table([{**r, "noise": r["noise_minutes"]} for r in rows], ENTRY[s])
                    OUT["quiet_minutes"] = json.loads(q.to_json(orient="records"))
                    show(f"{s}: the same as if no spans were there (minute tables of the services)", q.set_index("history_s").T.reset_index())
                    continue
                for h in histories:
                    end = f"{s}_{a.half}" + (f"_h{h}" if h != PAST else "")
                    path = f"out/events_{end}.bin"
                    case, ev, sha = pack_events([{**r, "events": r["more"][h]} for r in rows], path)
                    OUT["events"][s + (f"_h{h}" if h != PAST else "")] = {"file": os.path.basename(path), "history_of_minute_metrics_s": h, "sha256": sha, "cases": len(case), "events": len(ev), "bytes": os.path.getsize(path)}
                    say("events:", os.path.basename(path), len(case), "incidents", len(ev), "alarms", sha)
                    inc, tab = facts(path, sha)
                    inc.to_csv(f"out/incidents_{end}.csv", index=False)
                    OUT["facts"][s + (f"_h{h}" if h != PAST else "")] = {n: json.loads(t.to_json(orient="records")) for n, t in tab.items()}
                    show(f"{end}: does the entry service ask (latency or errors, severity 1), had the faulty service spoken 60 s later", tab["by_system"])
                    show("the same by fault", tab["by_fault"], 60)
            except Exception as e:
                OUT["sets_failed"][s] = f"{type(e).__name__}: {e}"[:400]
                print(traceback.format_exc(), flush=True)
    if labels:
        lab = pd.concat(labels, ignore_index=True)
        k, s = kinds_table(lab, a.half)
        k.to_csv("out/kinds.csv", index=False)
        lab.assign(left_out=lab.name.isin(READER)).to_csv("out/labels.csv", index=False)
        OUT["kinds"] = json.loads(s.to_json(orient="records"))
        show("labels of ALL incidents; kind = faulty service x fault; opened = " + a.half, s)
        show("each kind", k, 400)
    OUT["minutes"] = round((time.time() - T0) / 60, 1)
    json.dump(OUT, open("out/result.json", "w"), default=str)
    say("done", {f: os.path.getsize("out/" + f) for f in os.listdir("out")})


if __name__ == "__main__":
    sys.exit(main())

"""Alarm events of three further systems for the last test of the data-center paper (part 2 of FRESH_TARGETS_DC.md).

The program of the plan of the second test (run.py, frozen, sha256 6463dc12...) is used as it is: same alarm rule, same windows, same output, same options.
This file only adds labels and readers for forms of data that run.py does not know.

  net26   AIOps 2026 benchmark (github.com/RyanQT7/AIOps-2026-Benchmark, commit ab465a18, files of 2026-11-30, no licence printed):
          eight sites joined by a backbone, 72 machines, 737 injected faults of 34 types in 35 days. One value a minute per machine and
          interface; the requests of the users are taken from the flow records of the routers (see flows()).
  sock23  recordings of the MetricSifter paper (github.com/ai4sre/metricsifter, release data-v1.0.0, BSD-3-Clause): Sock Shop, 80 faults
          (five of each of 16 kinds), one value every 15 s, 2,400 s before and 300 s after the beginning of each fault.
  rca100  RCA100 v1.1 (www.aiops.cn, repository agenticopseval, commit 69cf364, CC BY-NC-SA 4.0): the OpenTelemetry shop on a public cloud,
          103 faults; the provider's own alert (time, entity) stands beside each incident in the columns alert_at and alert_entity.

Nothing but the named reader incidents was opened to write this. python3 fresh2.py --jobs 8 --half none --sets net26,sock23,rca100 --history 300,1200
(net26p1, net26p2, net26p3 are the three phases of net26 alone.)
"""
import io
import json
import os
import re
import sys
import tarfile
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import loaders as L
import run as F

RAW, GIT = os.environ.get("DC_GH_RAW", "https://raw.githubusercontent.com"), os.environ.get("DC_GH", "https://github.com")
EPOCH = pd.Timestamp("1970-01-01")


def utc(c):
    """Text without zone or with Z -> seconds; all times of net26 are UTC."""
    return (pd.to_datetime(c, utc=True, format="ISO8601").dt.tz_localize(None) - EPOCH).dt.total_seconds()


def long(t, unit, part, kind, value):
    """One signal in the common form t, name = <unit>[@<which>]_<kind>, value."""
    return pd.DataFrame({"t": np.asarray(t, dtype=float), "name": np.asarray(unit, dtype=object) + (f"@{part}" if part else "") + f"_{kind}", "value": pd.to_numeric(pd.Series(np.asarray(value)), errors="coerce").to_numpy(float)})


def cut(d, todo, tail, spans=False, moving=False):
    """Write one piece per wanted incident; nothing outside its window is kept. moving: leave out signals that stay constant in the window (they
    cannot raise an alarm), except the processor, whose end is an alarm of its own."""
    for i in todo if d is not None and len(d) else ():
        x = d[(d.t >= i["lo"] - (30 if spans else 0)) & (d.t < i["hi"])]
        if moving and len(x):
            g = x.groupby("name").value
            n = g.max() > g.min()
            x = x[x.name.isin(n.index[n | n.index.str.endswith("_cpu")])]
        if len(x):
            x.to_parquet(f"data/pieces/{i['name'].replace('/', '_')}.{tail}" + (".spans" if spans else ".metrics"), index=False)


def safe(job):
    """Run one piece of work in a worker; an error comes back as text, because some errors cannot travel between processes."""
    f, j = job
    try:
        return f(j)
    except Exception:
        return {"error": traceback.format_exc()[-1500:]}


def results(pool, f, todo):
    """As in run.py, but the function itself is sent, so that every worker knows this file."""
    for r in pool.imap_unordered(safe, [(f, j) for j in todo], chunksize=1):
        if "error" in r:
            raise RuntimeError(f"{f.__name__}: {r['error']}")
        yield r


def pieces(want):
    have = {}
    for f in os.listdir("data/pieces"):
        have.setdefault(f.split(".")[0], set()).add(re.sub(r"\.(spans|metrics)$", "", f))
    return [(i, sorted("data/pieces/" + f for f in have.get(i["name"].replace("/", "_"), ()))) for i in want.to_dict("records")]


# ------------------------------------------------------------------------------------------------ AIOps 2026: eight sites
NET, NET_REV = "RyanQT7/AIOps-2026-Benchmark", "ab465a183ef172776953682135a15f288b3a0c84"
NET_SHA = {"groundtruth/phase1/ground_truth.jsonl": "96e46ac12af7ecc3665ffb67ecf7f0759d858ec0433fb92aed343982cf060459", "groundtruth/phase2/ground_truth.jsonl": "f6bb45f977a1ed60d5bcd23ff896630e48300f959ca7713c69a3127c42fb59ed",
           "groundtruth/phase3/ground_truth.jsonl": "693f679a8322497383318ac59481ebe1274c28a7517af6220e1a705a55a751c7"}
SITES = ("beida", "chengdu", "guangzhou", "nanjing", "shanghai", "shenyang", "wuhan", "xian")
READ_FROM, READ_TO, READ_SITE = 1789790400, 1789963200, "chengdu"                       # 2026-09-19 04:00 to 09-21 04:00 UTC: opened to write this reader, at this site only
PORTS = {53: "dns", 1053: "dns", 80: "web", 8080: "auth"}                              # the three services that the client machine of every site calls
# column, name of the part, kind, value = a + b * x. The load is read as 1 + load: it sits at 0.00 and 0.01, and the floor of the rule (5 % of the median) would make an alarm of every step
NODE = (("cpu_usage", "", "cpu", 0, 1), ("load1", "load", "cpu", 1, 1), ("memory_available_ratio", "", "mem", 1, -1), ("swap_used_ratio", "swap", "mem", 0, 1), ("disk_read_rate", "r", "disk", 0, 1),
        ("disk_write_rate", "w", "disk", 0, 1), ("disk_io_util", "busy", "disk", 0, 1), ("filesystem_used_ratio", "fs", "disk", 0, 1))


def net_file(path, sha=None):
    return L.download(f"{RAW}/{NET}/{NET_REV}/{path}", "data/net26_" + path.replace("/", "_"), sha256=sha if "127.0.0.1" not in RAW else None)


def net_labels():
    """Kind = faulty machine x type of fault. The label files give beginning and end; no two faults overlap."""
    rows = []
    for p in (1, 2, 3):
        f = f"groundtruth/phase{p}/ground_truth.jsonl"
        for x in open(net_file(f, NET_SHA[f])["path"], encoding="utf-8-sig"):
            if x.strip():
                g = json.loads(x)
                c = g["fault_category"]
                rows.append({"phase": p, "number": int(g["ground_truth_id"].rsplit("_", 1)[1]), "root": g["root_cause"]["network_element_id"], "level": c["major_category"],
                             "fault": f"{c['major_category']}-{c['sub_category']}".replace("_", "-"), "start": g["start_time"], "end": g["end_time"]})
    d = pd.DataFrame(rows)
    d["start"], d["end"] = utc(d.start), utc(d.end)
    F.OUT["net26_labels"] = {"revision": NET_REV, "incidents": len(d)}
    d["name"] = [f"net26/{p}-{n:03d}-{r}" for p, n, r in zip(d.phase, d.number, d.root)]
    d = F.finish_labels(d[["name", "root", "fault", "level", "start", "end"]].assign(system="net26", suite="aiops2026"))
    F.READER.update(d.name[(d.start >= READ_FROM) & (d.start < READ_TO)])                # 29 faults of all sites lie in the opened stretch
    return d


def one_request(x):
    """Flow records of the routers of one site -> one row per request: client, server, sp (port), last (s), dur (ms, NaN if no router saw both
    directions), err. A router that sees both directions writes them with the same first and last time, so the time between them is the
    response time as seen there. Request and reply may cross different routers, and the clocks of the routers differ by up to a second:
    a duration is taken inside one view only (the longest one, at the router next to the client), a reply counts wherever it was seen.
    Single records are missing now and then, so a missing reply alone proves nothing (in the reader stretch 2 of 3 such cases had been
    answered). A request failed if nothing speaks for an answer: over UDP no reply and nothing seen after the question, over TCP at most
    one packet back and no payload sent, that is, the connection never stood."""
    x = x.sort_values(["key", "t"], ignore_index=True)
    n = ((x.key.diff() != 0) | (x.t.diff() > 5)).cumsum().to_numpy()                       # a port is used again after a while; the views of one request lie within a second
    x = x.assign(n=n, long=1000.0 * (x["last"] - x.t))
    both = x.groupby(["n", "view", "t"], as_index=False).agg(lo=("back", "min"), hi=("back", "max"), last=("last", "max"))
    both = both[both.lo != both.hi]
    r = x.groupby("n").agg(client=("client", "first"), server=("server", "first"), sp=("sp", "first"), protocol=("protocol", "first"), last=("last", "max"), long=("long", "max"), asked=("back", "min"))
    r["dur"] = (1000.0 * (both["last"] - both.t)).groupby(both.n).max()
    r["reply"] = x[x.back == 1].groupby("n").packets.max()
    go = x[x.back == 0].groupby("n")
    r["packets"], r["bytes"] = go.packets.max(), go.bytes.max()
    r = r[r.asked == 0].fillna({"reply": 0})
    err = np.where(r.protocol == 6, (r.bytes <= HEADERS * r.packets) & (r.reply <= 1), (r.reply == 0) & (r.long <= 1))
    return r[["client", "server", "sp", "last", "dur"]].assign(err=err).reset_index(drop=True)


HEADERS, LEAST, FORGIVEN = 85, 5, 1                                                     # bytes a packet of an empty TCP packet over IPv6; requests that a median needs; lost requests a minute that raise nothing


def per_minute(r, own):
    """Requests -> per machine, service and minute: number, failed, median response time (of at least LEAST requests). LEAST and FORGIVEN were
    chosen on the reader stretch: 0.37 false pages an hour for the client of one site, 3 for all eight, as many as in AIOps 2025."""
    out = []
    for who in ("client", "server"):
        g = r[r[who].isin(own)].assign(unit=lambda x: x[who].map(own) + "@" + x.sp.map(PORTS)).groupby(["unit", "m"])          # noqa: B023
        q = g.agg(n=("err", "size"), bad=("err", "sum"), p50=("dur", "median"), timed=("dur", "count"))
        out.append(q.assign(p50=q.p50.where(q.timed >= LEAST)).reset_index())
    return pd.concat(out, ignore_index=True)


def flows(f, own, windows, block=1_000_000):
    """Requests of one partition as signals of the client machine of the site and of its server machines, one value a minute for each of the three
    services (<machine>@dns, @web, @auth): median response time, failed requests and requests per second.
    The minute key of the table is the minute of the last packet; its values count from the end of that minute on (LATE). The table is read in
    blocks (it is sorted by minute); a request whose views fall into two minutes is seen whole, because the last minute of a block is read again."""
    col, text = ["minute_utc", "node_key", "interface_id", "protocol", "src_addr", "src_port", "dst_addr", "dst_port", "packets", "bytes", "first_seen", "last_seen"], ("minute_utc", "node_key", "interface_id", "src_addr", "dst_addr", "first_seen", "last_seen")
    keys, rows, known, out, carry, done, late, count, views = [(int(lo // 60) - 3, int(hi // 60)) for lo, hi in windows], 0, set(), [], None, -1, 0, 0, {}

    def work(x, upto):
        nonlocal count
        r = one_request(x)
        r["m"] = np.floor(r["last"] / 60).astype(np.int64)
        r = r[(r.m > done) & (r.m <= upto)]
        count += len(r)
        if len(r):
            out.append(per_minute(r, own))

    for c in pd.read_csv(f, usecols=col, encoding="utf-8-sig", na_values=["\\N"], chunksize=block, dtype={k: str for k in text}):
        rows += len(c)
        code, names = pd.factorize(c.minute_utc)
        mins = (utc(pd.Series(names)) // 60).astype(np.int64).to_numpy()
        here = np.array([any(a <= x <= b for a, b in keys) for x in mins])
        known.update(int(x) for x in mins[here])
        m, top = mins[code], int(mins.max())
        late += int((m <= done).sum())
        c = c.assign(m=m)[here[code] & (c.dst_port.isin(PORTS) | c.src_port.isin(PORTS)).to_numpy() & (c.src_addr.isin(own) | c.dst_addr.isin(own)).to_numpy()]
        back = c.src_port.isin(PORTS).to_numpy()                                          # the reply comes from the port of the service
        v, seen = pd.factorize(c.node_key + c.interface_id)
        v = np.array([views.setdefault(q, len(views)) for q in seen], dtype=np.int64)[v] if len(v) else v           # the same number in every block
        x = pd.DataFrame({"m": c.m.to_numpy(), "back": back.astype(np.int8), "view": v, "client": np.where(back, c.dst_addr, c.src_addr), "server": np.where(back, c.src_addr, c.dst_addr),
                          "sp": np.where(back, c.src_port, c.dst_port).astype(np.int64), "cp": np.where(back, c.dst_port, c.src_port).astype(np.int64), "protocol": c.protocol.to_numpy(), "packets": c.packets.to_numpy(), "bytes": c.bytes.to_numpy(),
                          "t": utc(c.first_seen).to_numpy(float), "last": utc(c.last_seen).to_numpy(float)})
        carry = x if carry is None else pd.concat([carry, x], ignore_index=True)
        if len(carry):
            a, b, p, q = (np.asarray(v, dtype=np.int64) for v in (pd.factorize(carry.client)[0], pd.factorize(carry.server)[0], carry.sp, carry.cp))
            carry["key"] = (a << 48) + (b << 40) + (p << 20) + q                            # one number per conversation
            work(carry[carry.m <= top - 1], top - 2)
            carry = carry[carry.m >= top - 2]
        done = max(done, top - 2)
    if carry is not None and len(carry):
        work(carry, 1 << 40)
    if late:
        F.say("rows that came after their minute was closed:", late, "of", rows)
    if not out:
        return None, rows, 0
    q, met, grid = pd.concat(out, ignore_index=True), [], np.array(sorted(known))          # minutes in which the routers of the site wrote anything at all
    t = 60.0 * grid + F.LATE["net26"]
    for unit, g in q.groupby("unit"):
        g = g.set_index("m")
        n, bad, v = g.n.reindex(grid, fill_value=0), g.bad.reindex(grid, fill_value=0), g.p50.dropna()
        met += [long(t, np.full(len(grid), unit, dtype=object), "", "workload", n / 60.0), long(t, np.full(len(grid), unit, dtype=object), "", "error", (bad - FORGIVEN).clip(lower=0) / 60.0)]
        met.append(long(60.0 * v.index.to_numpy(float) + F.LATE["net26"], np.full(len(v), unit, dtype=object), "", "latency-50", v))
    return pd.concat(met, ignore_index=True), rows, count


FULL = 6.0                                                                              # ospf6_neighbor_state_code of a neighbour whose label says state="Full"
ROUTES = (("bgp_peer_up", "bgp", "sum"), ("bgp_peer_uptime_seconds", "bgp-age", "min"), ("ospf6_neighbor_state_code", "ospf", "full"), ("ospf6_interface_cost", "cost", "sum"),
          ("ipv6_route_count", "routes", "sum"), ("ipv6_route_nexthop_info", "hops", "sum"), ("ipv6_route_change_total", "changes", "sum"))


def routes(d, unit, t):
    """The state of the routing programs as signals of kind socket: sessions and neighbours that stand, age of the youngest session, cost of the
    interfaces, routes, next hops, and the counter of route changes."""
    out = []
    for name, part, how in ROUTES:
        k = (d.metric_name == name).to_numpy()
        if k.any():
            v = d.value.to_numpy(float)[k]
            g = pd.DataFrame({"t": t[k], "unit": unit[k], "v": (v >= FULL).astype(float) if how == "full" else v}).groupby(["unit", "t"], as_index=False).v
            x = g.min() if how == "min" else g.sum()
            out.append(long(x.t, x.unit, part, "socket", x.v))
    return out


def net_table(z, name, windows, late):
    """The rows of one of the three minute tables that lie in a window, with the time at which they may be known."""
    out = []
    for c in pd.read_csv(z.open(name), encoding="utf-8-sig", na_values=["\\N"], chunksize=1_000_000):
        t = utc(c.timestamp).to_numpy(float) + late
        k = F.in_windows(t, windows)
        if k.any():
            out.append(c[k].assign(t=t[k]))
    return pd.concat(out, ignore_index=True) if out else None


def net_part(j):
    """One archive (one site, two to fourteen days)."""
    e, todo, address = j
    t1, site = time.time(), e["site_code"]
    h = L.download(f"{GIT}/{NET}/releases/download/dataset/{e['archive']}", "data/" + e["archive"], size=int(e["archive_bytes"]), parts=4, piece=32 << 20)
    windows, met, rows = [(i["lo"], i["hi"]) for i in todo], [], {}
    own = {a: n for a, n in address.items() if n.startswith(site + "-") and re.search(r"-(traffic-vm|service-vm-\d)$", n)}
    with zipfile.ZipFile(h["path"]) as z:
        for m in z.infolist():
            f = os.path.basename(m.filename)
            if f.startswith("netflow"):
                with z.open(m) as b:
                    d, rows["flows"], rows["requests"] = flows(b, own, windows)
                if d is not None:
                    met.append(d)
            elif f.startswith(("node_metrics", "interface_metrics", "routing_metrics")):
                d = net_table(z, m.filename, windows, F.LATE["net26"])
                rows[f.split("_")[0]] = 0 if d is None else len(d)
                if d is None:
                    continue
                unit, t = (site + "-" + d.node.astype(str)).to_numpy(object), d.t.to_numpy(float)
                if f.startswith("node"):
                    met += [long(t, unit, part, kind, a + b * pd.to_numeric(d[c], errors="coerce")) for c, part, kind, a, b in NODE]
                elif f.startswith("interface"):
                    for i in sorted(d.interface_id.astype(str).unique()):
                        k = (d.interface_id.astype(str) == i).to_numpy()
                        met += [long(t[k], unit[k], f"{i}.{w}", "net", d.loc[k, f"{w}_bytes_rate"]) for w in ("rx", "tx")]
                        met.append(long(t[k], unit[k], i, "error", d.loc[k, ["rx_drop_rate", "tx_drop_rate", "rx_error_rate", "tx_error_rate"]].astype(float).sum(axis=1, min_count=1)))
                else:
                    met += routes(d, unit, t)
    met = pd.concat(met, ignore_index=True) if met else None
    if met is not None:
        met = met[np.isfinite(met.value)].groupby(["name", "t"], as_index=False).value.mean()
    tail = e["archive"][:-4]
    cut(met, todo, tail, moving=True)
    os.remove(h["path"])                                                                # our own copy of a public file, to keep the disk free
    return {"archive": e["archive"], "bytes": h["bytes"], "sha256": h["sha256"], "rows": rows, "load_s": h["seconds"], "seconds": round(time.time() - t1, 1)}


def net(half, pool, lab):
    want = lab[lab.name.map(F.IN_HALF[half])]
    m = pd.read_csv(net_file("manifest.csv")["path"])
    a = pd.read_csv(net_file("metadata/interfaces.csv")["path"])
    address = {str(k): str(n) for k, n in zip(a.ipv6_address, a.node_id) if str(k) not in ("nan", "")}
    m["a"], m["b"] = utc(m.start_utc), utc(m.end_utc)
    if half == "reader":
        m = m[(m.site_code == READ_SITE) & (m.a >= READ_FROM) & (m.b <= READ_TO)]        # of the reader stretch only the partition that was opened before
    todo = []
    for e in m.to_dict("records"):
        q = want[(want.hi > e["a"]) & (want.lo - 300 < e["b"])]
        if len(q):
            todo.append((e, q.to_dict("records"), address))
    todo.sort(key=lambda x: -x[0]["archive_bytes"])
    got = []
    for r in results(pool, net_part, todo):
        got.append(r)
        F.say("archive", json.dumps(r))
    F.OUT["net26_files"] = {"archives": len(got), "bytes": sum(r["bytes"] for r in got), "list_sha256": listed(r["archive"] + " " + r["sha256"] for r in got)}
    return pieces(want)


def listed(lines):
    import hashlib
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ MetricSifter: Sock Shop
SOCK = f"{GIT}/ai4sre/metricsifter/releases/download/data-v1.0.0/ss-small.tar.bz2"
SOCK_SHA = "70bbd3f95529b1cd7a6cef3324f2eb73e9621e4af48bee5f207887a77189de36"
AFTER_START = 300                                                                       # a window ends 300 s after the injection began (workflows/argowf-chaos.cue of ai4sre/meltria)
SOCK_KPI = ((r"c-(?P<u>[\w-]+?)_cpu_usage_seconds_total$", "cpu", "", 1.0), (r"c-(?P<u>[\w-]+?)_memory_working_set_bytes$", "mem", "", 1.0), (r"c-(?P<u>[\w-]+?)_fs_reads_total$", "disk", "r", 1.0),
            (r"c-(?P<u>[\w-]+?)_fs_writes_total$", "disk", "w", 1.0), (r"c-(?P<u>[\w-]+?)_network_receive_bytes_total$", "net", "rx", 1.0), (r"c-(?P<u>[\w-]+?)_network_transmit_bytes_total$", "net", "tx", 1.0),
            (r"s-(?P<u>[\w-]+?)_latency$", "latency-90", "", 1000.0), (r"s-(?P<u>[\w-]+?)_errors$", "error", "", 1.0), (r"s-(?P<u>[\w-]+?)_throughput$", "workload", "", 1.0),
            (r"n-(?P<u>[\w-]+?)_schedstat_running_seconds_total$", "cpu", "", 1.0), (r"n-(?P<u>[\w-]+?)_memory_MemAvailable_bytes$", "mem", "", -1.0),
            (r"n-(?P<u>[\w-]+?)_disk_io_time_seconds_total$", "disk", "busy", 1.0), (r"n-(?P<u>[\w-]+?)_disk_written_bytes_total$", "disk", "w", 1.0))


def sock_file():
    return L.download(SOCK, "data/ss-small.tar.bz2", sha256=SOCK_SHA if "127.0.0.1" not in GIT else None, parts=2, piece=8 << 20)["path"]


def sock_labels():
    """Names of the folders and the small label files; no metrics file is parsed here."""
    rows = []
    with tarfile.open(sock_file(), "r:bz2") as t:
        for m in t:
            if m.name.endswith("/data_spec.json"):
                s, trial = json.load(t.extractfile(m)), m.name.split("/")[-2]
                rows.append({"name": f"sock23/{s['fault_type']}-{s['fault_component']}-{trial}", "root": s["fault_component"], "fault": s["fault_type"], "level": "container", "start": float(s["end"] - AFTER_START), "end": float(s["end"])})
    F.OUT["sock23_labels"] = {"release": "ai4sre/metricsifter data-v1.0.0", "incidents": len(rows)}
    return F.finish_labels(pd.DataFrame(rows).assign(system="sock23", suite="metricsifter"))


def sock(half, pool, lab):
    want, unused = lab[lab.name.map(F.IN_HALF[half])], set()
    todo = {n: i for n, i in zip(want.name, want.to_dict("records"))}
    with tarfile.open(sock_file(), "r:bz2") as t:
        for m in t:
            if not m.name.endswith("/metrics.csv"):
                continue
            _, fault, unit, trial, _ = m.name.split("/")
            i = todo.get(f"sock23/{fault}-{unit}-{trial}")
            if i is None:                                                               # stays closed
                continue
            d = pd.read_csv(io.BytesIO(t.extractfile(m).read()), index_col=0)
            s, out = i["start"] + AFTER_START - 2700 + 15.0 * np.arange(len(d)), []
            for c in d.columns:
                hit = next(((q.group("u"), kind, part, k) for p, kind, part, k in SOCK_KPI if (q := re.match(p, c))), None)
                if hit:
                    u, kind, part, k = hit
                    out.append(long(s, np.full(len(d), "node-" + u[-4:] if c.startswith("n-") else u, dtype=object), part, kind, d[c] * k))
                else:
                    unused.add(c.split("_", 1)[1])
            cut(pd.concat(out, ignore_index=True), [i], "ss")
    if half == "reader":
        print("sock23, signals not used:", len(unused), flush=True)
    return pieces(want)


# ------------------------------------------------------------------------------------------------ RCA100
RCA = os.environ.get("DC_RCA100", "https://www.aiops.cn/gitlab/aiops-live-benchmark/agenticopseval/-/raw/69cf36430b43024d02530c610b1a4738b5c9a7fb/RCA100")
RCA_KPI = {"deployment_cpu_usage_total": ("cpu", "", 1.0), "deployment_memory_usage_total": ("mem", "", 1.0), "node_cpu_usage_rate": ("cpu", "", 1.0), "node_memory_usage_rate": ("mem", "", 1.0), "node_disk_usage_rate": ("disk", "", 1.0),
           "arms_jvm_mem_used_bytes": ("mem", "jvm", 1.0), "arms_jvm_gc_seconds_delta": ("cpu", "gc.jvm", 1.0), "arms_jvm_threads_count": ("socket", "threads", 1.0), "arms_thread_pool_active_thread_count": ("socket", "pool", 1.0)}


# deployments of the cluster itself, no part of the shop (names as printed for the reader incident t001)
PLATFORM = r"^(?:ack-|ACK:|alicloud-|arms-|kube-|metrics-server|gatekeeper|policy-template|storage-operator|o11y-|loongcollector|coredns)"


def rca_json(path):
    return json.load(open(L.download(f"{RCA}/{path}", "data/rca100/" + path.replace("/", "_"))["path"], encoding="utf-8"))


def rca_labels():
    """Of the answer keys only the type of fault, the faulty entity and the window are used; the causal chain and the checkpoints, which tell what the
    telemetry shows, are not looked at. From the task file: time and entity of the provider's own alert."""
    rows = []
    names = open(L.download(f"{RCA}/manifest.txt", "data/rca100/manifest.txt")["path"], encoding="utf-8").read().split()
    with ThreadPoolExecutor(8) as ex:
        both = list(ex.map(lambda n: (rca_json(f"answer_key/{n}.gt.json"), rca_json(f"cases/{n}/task.json")), names))
    for n, (g, k) in zip(names, both):
        o = json.loads(g["raw_ground_truth"])["outcome"]
        who = [str(x.get("entity_name")) for x in o.get("target_entities") or []]
        t = [pd.Timestamp(g[c]).tz_convert("UTC").timestamp() for c in ("time_range_start", "time_range_end")]
        at = re.search(r'alert_time="([^"]+)"', k.get("prompt_text", ""))
        rows.append({"name": f"rca100/{n}", "root": "|".join(dict.fromkeys(who)), "fault": str(o.get("expected_fault_id")).split("-", 1)[-1], "level": "|".join(sorted({str(x.get("entity_type")) for x in o.get("target_entities") or []})), "start": float(int(t[0])),
                     "end": t[1], "alert_at": pd.Timestamp(at.group(1)).tz_convert("UTC").timestamp() - int(t[0]) if at else np.nan, "alert_entity": str((k.get("alert_entity") or {}).get("entity_name", "")).split("::")[0], "alert_title": k.get("alert_title", "")})
    F.OUT["rca100_labels"] = {"commit": "69cf364", "incidents": len(rows)}
    return F.finish_labels(pd.DataFrame(rows).assign(system="rca100", suite="agenticopseval"))


def rca_case(j):
    i = j
    n, t1 = i["name"].split("/")[1], time.time()
    a = L.download(f"{RCA}/cases/{n}/metrics.parquet", f"data/rca100/{n}.metrics.parquet")
    d = pd.read_parquet(a["path"], columns=["time", "entity_set", "entity_name", "metric", "value"])
    d = d[d.metric.isin(RCA_KPI) & ~d.entity_name.astype(str).str.contains(PLATFORM)]
    d = d.assign(t=d.time.astype(float) / 1e6 + F.LATE["rca100"], value=pd.to_numeric(d.value, errors="coerce"))
    d = d.groupby(["metric", "entity_name", "t"], as_index=False).value.sum(min_count=1)
    cut(pd.concat([long(x.t, x.entity_name.str.split("::").str[0], RCA_KPI[m][1], RCA_KPI[m][0], x.value * RCA_KPI[m][2]) for m, x in d.groupby("metric")], ignore_index=True) if len(d) else None, [i], "rca")
    b = L.download(f"{RCA}/cases/{n}/traces.parquet", f"data/rca100/{n}.traces.parquet", parts=2, piece=16 << 20)
    s = pd.read_parquet(b["path"], columns=["startTime", "duration", "serviceName", "statusCode", "attributes"])
    code = s.attributes.astype(str).str.extract(r'"http\.(?:response\.)?status_code":"?(\d{3})', expand=False)
    s = pd.DataFrame({"t": pd.to_numeric(s.startTime, errors="coerce") / 1e9, "dur": pd.to_numeric(s.duration, errors="coerce") / 1e6, "service": s.serviceName.astype(str), "err": (s.statusCode.astype(str) == "2") | (pd.to_numeric(code, errors="coerce") >= 500)})
    s = s[np.isfinite(s.t) & np.isfinite(s.dur)]
    cut(s, [i], "rca", spans=True)
    for f in (a, b):
        os.remove(f["path"])                                                            # our own copies of public files, to keep the disk free
    return {"case": n, "bytes": a["bytes"] + b["bytes"], "sha256": a["sha256"] + b["sha256"], "spans": len(s), "seconds": round(time.time() - t1, 1)}


def rca(half, pool, lab):
    want, got = lab[lab.name.map(F.IN_HALF[half])], []
    for r in results(pool, rca_case, want.to_dict("records")):
        got.append(r)
    F.OUT["rca100_files"] = {"cases": len(got), "bytes": sum(r["bytes"] for r in got), "list_sha256": listed(r["case"] + " " + r["sha256"] for r in got)}
    F.say("rca100", json.dumps(F.OUT["rca100_files"]))
    return pieces(want)


# ------------------------------------------------------------------------------------------------ entered into the tables of the frozen program
ONE = F.one


def one(j):
    """The incident as run.py judges it. Of net26 only the alarms that a page can hold are kept: raised at most 600 s before the fault (a page looks
    back 600 s and comes at 0 s at the earliest) and at most 660 s after it (a page comes at 600 s at the latest and is read 60 s later). Two signals
    of one machine that stop together are one alarm. `raised` counts all alarms, `first` still names the beginning of the record."""
    r = ONE(j)
    if r.get("system") == "net26" and "events" in r:
        keep = lambda x: list(dict.fromkeys(e for e in x if -600 <= e[2] <= 660))            # noqa: E731
        r = {**r, "raised": len(r["events"]), "events": keep(r["events"]), "more": {h: keep(x) for h, x in r["more"].items()}}
    return r


def phase(p):
    """One of the three phases alone, for three smaller jobs; the system keeps the name net26, so the three files are read as one system."""
    def labels():
        d = net_labels()
        return d[d.name.str.startswith(f"net26/{p}-")].reset_index(drop=True)
    return labels


F.LATE.update({"net26": 60, "sock23": 0, "rca100": 60})
F.ENTRY.update({"net26": tuple(f"{s}-traffic-vm" for s in SITES), "sock23": ("front-end",), "rca100": ("frontend-proxy", "frontend")})
F.ENTRY.update({f"net26p{p}": F.ENTRY["net26"] for p in (1, 2, 3)})
F.READER.update({"sock23/pod-memory-hog-catalogue-db-4", "rca100/t001", "rca100/t002"})
F.LABELS.update({"net26": net_labels, "sock23": sock_labels, "rca100": rca_labels, **{f"net26p{p}": phase(p) for p in (1, 2, 3)}})
F.READ.update({"net26": net, "sock23": sock, "rca100": rca, **{f"net26p{p}": net for p in (1, 2, 3)}})
F.one = one                                                                             # main() of run.py sends this function to its workers

if __name__ == "__main__":
    sys.exit(F.main())

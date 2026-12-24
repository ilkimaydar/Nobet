"""loaders.py: readers for the public real datasets of the data-center journal paper (code DC).

What is inside
  1. HTTP helpers: download with checksum, a read-only file over HTTP ranges, Hugging Face listing.
  2. Readers that bring every trace format to one table: RCAEval, OpenRCA 2.0 (ops-lite), the
     INESC TEC / FEUP telemetry (Zenodo 22942816), Nezha.
  3. Labels: fault lists, injection times, root services, call graph and hop distance.
  4. One documented onset rule (OnsetRule, find_onsets), a placebo version of it, delay summaries.
  5. M100 ExaData: index of a monthly tar without downloading it, plugin table, rack series.
  6. Rack-located text logs: BGL (Loghub) and Blue Gene/Q RAS events (ALCF Mira).

Needs numpy, pandas, requests and one parquet engine (pyarrow, as in Colab, or fastparquet).
Nothing here logs in, uses a token, or runs code that came with a dataset.

The common trace table (function normalise_traces) has one row per span:
  t        start time, seconds since 1970 (float64)
  dur      duration in milliseconds (float64)
  service  name of the service that produced the span
  op       operation name
  err      True if the status code says error
  trace_id, span_id, parent_id   only with ids=True
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import random
import re
import struct
import tarfile
import tempfile
import threading
import time
import zipfile
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import chain
from urllib.parse import quote, urlsplit

import numpy as np
import pandas as pd
import requests

__version__ = "1.6"
UA = {"User-Agent": "python-requests academic-data-loader"}
_local = threading.local()


# ---------------------------------------------------------------------------------------------
# 1. HTTP
# ---------------------------------------------------------------------------------------------
class RangeNotSupported(RuntimeError):
    """The server answered a range request with the whole file."""


def _session():
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update(UA)
        _local.session = s
    return s


_PAUSE = {}                                                  # host: time until which its quota is used up


def _asked_wait(h):
    """Seconds that a server asks us to wait: Retry-After, or t= in the RateLimit header of Hugging Face, or the
    X-RateLimit-Reset time of Zenodo. None if it says nothing."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", h.get("Retry-After", "")) or re.search(r"\bt=(\d+)", h.get("RateLimit", ""))
    if m:
        return float(m[1])
    reset = h.get("X-RateLimit-Reset", "")
    return max(0.0, float(reset) - time.time()) + 1.0 if reset.isdigit() else None


def http_request(url, headers=None, stream=False, timeout=60, tries=7, max_wait=120.0, patience=20):
    """GET with retries. Refusals for too many requests (429) are waited out up to `patience` times, as long as the
    server asks, because other programs behind the same address may use up the quota. Other passing errors get
    `tries` attempts, 2, 4, 8, ... seconds apart. When a server says that the quota of the current minute is nearly
    used up (X-RateLimit headers, as on Zenodo), the next request to it waits."""
    err, host, bad, refused = None, urlsplit(url).netloc, 0, 0
    while bad < tries and refused < patience:
        time.sleep(min(max(_PAUSE.get(host, 0.0) - time.time(), 0.0), 61.0))
        try:
            r = _session().get(url, headers=headers or {}, stream=stream, timeout=timeout)
            if r.status_code in (200, 206):
                left, reset = (r.headers.get("X-RateLimit-" + k, "") for k in ("Remaining", "Reset"))
                if left.isdigit() and reset.isdigit() and int(left) < 5:
                    _PAUSE[host] = float(reset) + 0.5
                return r
            err, wait = f"HTTP {r.status_code} for {url}", _asked_wait(r.headers)
            r.close()
            if r.status_code == 429:
                refused += 1
                wait = 30.0 if wait is None else wait
                wait += random.random() * min(wait, 5.0)
            else:
                bad += 1
                if r.status_code not in (408, 500, 502, 503, 504):
                    break
        except requests.RequestException as e:
            err, wait, bad = f"{type(e).__name__}: {str(e)[:200]}", None, bad + 1
        if bad < tries and refused < patience:
            time.sleep(min(2.0 ** bad if wait is None else wait, max_wait))
    raise RuntimeError(err)


def file_hashes(path, chunk=1 << 20):
    a, b, n = hashlib.sha256(), hashlib.md5(), 0
    with open(path, "rb") as f:
        while True:
            x = f.read(chunk)
            if not x:
                break
            a.update(x)
            b.update(x)
            n += len(x)
    return {"bytes": n, "sha256": a.hexdigest(), "md5": b.hexdigest()}


def _fetch_ranges(url, part, parts, piece, deadline):
    """Fill the file `part` with parallel range requests. False if the server does not do ranges."""
    r = http_request(url, headers={"Range": "bytes=0-0"}, stream=True)
    m = re.match(r"bytes\s+\d+-\d+/(\d+)", r.headers.get("Content-Range", ""))
    r.close()
    if r.status_code != 206 or not m:
        return False
    total = int(m[1])
    with open(part, "wb") as f:
        f.truncate(total)

    def one(a):
        if deadline and time.time() > deadline:
            raise TimeoutError(f"deadline reached while reading {url}")
        b = min(a + piece, total) - 1
        for i in range(4):
            try:
                q = http_request(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                if q.status_code == 206 and len(q.content) == b - a + 1:
                    break
            except requests.RequestException:
                pass
            time.sleep(2.0 * (i + 1))
        else:
            raise RuntimeError(f"bytes {a}-{b} of {url} did not arrive")
        with open(part, "r+b") as f:
            f.seek(a)
            f.write(q.content)

    with ThreadPoolExecutor(parts) as ex:
        for f in [ex.submit(one, a) for a in range(0, total, piece)]:
            try:
                f.result()
            except BaseException:
                ex.shutdown(wait=False, cancel_futures=True)
                raise
    return True


def download(url, path, size=None, md5=None, sha256=None, tries=4, chunk=1 << 20, deadline=None, parts=1, piece=8 << 20):
    """Stream url into path. Returns url, path, bytes, sha256, md5, seconds.

    parts > 1 reads the file with that many range requests side by side (Zenodo gives about 1 MB/s per
    connection and about 4.6 MB/s over eight).

    Raises ValueError if a given size or checksum differs. A finished file with the right
    checksum is kept and not fetched again. A broken transfer is continued with a range
    request when the server allows it. deadline is a time.time() value: when it passes, the
    transfer stops with TimeoutError and the part stays as <path>.part.
    """
    t_start = time.time()
    if os.path.exists(path) and (md5 or sha256):
        h = file_hashes(path)
        if (not md5 or h["md5"] == md5) and (not sha256 or h["sha256"] == sha256):
            return {"url": url, "path": path, **h, "seconds": 0.0, "kept": True}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    part = path + ".part"
    last = None
    done = parts > 1 and _fetch_ranges(url, part, parts, piece, deadline)
    for i in range(0 if done else tries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            r = http_request(url, headers={"Range": f"bytes={have}-"} if have else None, stream=True)
            mode = "ab" if have and r.status_code == 206 else "wb"
            with open(part, mode) as f:
                for x in r.iter_content(chunk):
                    f.write(x)
                    if deadline and time.time() > deadline:
                        r.close()
                        raise TimeoutError(f"deadline reached after {f.tell()} bytes of {url}")
            r.close()
            break
        except TimeoutError:
            raise
        except (requests.RequestException, RuntimeError, OSError) as e:
            last = e
            time.sleep(2.0 * (i + 1))
    else:
        if not done:
            raise RuntimeError(f"download failed: {url}: {last}")
    h = file_hashes(part)
    for name, want in (("bytes", size), ("md5", md5), ("sha256", sha256)):
        if want is not None and h[name] != want:
            raise ValueError(f"{name} of {url} is {h[name]}, expected {want}")
    os.replace(part, path)
    return {"url": url, "path": path, **h, "seconds": round(time.time() - t_start, 2), "kept": False}


class RangeReader(io.RawIOBase):
    """Read-only file over HTTP range requests with a small block cache.

    Works as fileobj for zipfile and tarfile, so an archive can be listed and single members
    can be read without fetching all of it. Raises RangeNotSupported if the server ignores ranges.
    """

    def __init__(self, url, block=1 << 16, max_blocks=128):
        super().__init__()
        self.url, self.block, self.max_blocks = url, int(block), int(max_blocks)
        self.pos, self.cache = 0, OrderedDict()
        self.requests, self.fetched, self.lock = 0, 0, threading.Lock()
        r = self._get(0, 0)
        m = re.match(r"bytes\s+\d+-\d+/(\d+)", r.headers.get("Content-Range", ""))
        if not m:
            raise RangeNotSupported(url)
        self.size = int(m.group(1))

    def _get(self, a, b):
        r = http_request(self.url, headers={"Range": f"bytes={a}-{b}"}, stream=True)
        if r.status_code != 206:
            r.close()
            raise RangeNotSupported(self.url)
        r.data = r.content
        with self.lock:
            self.requests += 1
            self.fetched += len(r.data)
            self.limits = {k: v for k, v in r.headers.items() if "ratelimit" in k.lower()}
        return r

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + off
        return self.pos

    def read_range(self, a, n):
        """n bytes from offset a in one request, no cache."""
        n = min(n, self.size - a)
        return self._get(a, a + n - 1).data if n > 0 else b""

    def read_big(self, a, n, parts=8, piece=1 << 22):
        """n bytes from offset a with several requests side by side."""
        n = min(n, self.size - a)
        if n <= piece:
            return self.read_range(a, n)
        with ThreadPoolExecutor(parts) as ex:
            return b"".join(ex.map(lambda o: self.read_range(a + o, min(piece, n - o)), range(0, n, piece)))

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if n > 4 * self.block:
            out = self.read_range(self.pos, n)
            self.pos += len(out)
            return out
        out, need, p = [], n, self.pos
        while need > 0:
            i = p // self.block
            if i not in self.cache:
                a = i * self.block
                self.cache[i] = self._get(a, min(a + self.block, self.size) - 1).data
                if len(self.cache) > self.max_blocks:
                    self.cache.popitem(last=False)
            else:
                self.cache.move_to_end(i)
            o = p - i * self.block
            x = self.cache[i][o:o + need]
            if not x:
                break
            out.append(x)
            p += len(x)
            need -= len(x)
        self.pos = p
        return b"".join(out)

    def readinto(self, b):
        x = self.read(len(b))
        b[:len(x)] = x
        return len(x)


_LOCAL = struct.Struct("<4s5H3I2H")                           # local file header of a zip


def zip_walk(path):
    """Members of a zip whose directory at the end is missing (an upload that was cut, for example), found by walking
    the local headers from the start. Returns ZipInfo objects as infolist() does, and the byte after the last whole
    member. Sizes that stand only behind the data are found by unpacking the member once."""
    out, pos = [], 0
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        while pos + 30 <= size:
            f.seek(pos)
            sig, ver, flag, method, tm, dt, crc, packed, full, n_name, n_extra = _LOCAL.unpack(f.read(30))
            if sig != b"PK\x03\x04":
                break
            raw, extra = f.read(n_name), f.read(n_extra)
            data, i = pos + 30 + n_name + n_extra, 0
            while i + 4 <= len(extra) and 0xFFFFFFFF in (packed, full):          # sizes of large members
                k, n = struct.unpack_from("<HH", extra, i)
                if k == 1:
                    v = list(struct.unpack_from(f"<{n // 8}Q", extra, i + 4))
                    full = v.pop(0) if full == 0xFFFFFFFF and v else full
                    packed = v.pop(0) if packed == 0xFFFFFFFF and v else packed
                    break
                i += 4 + n
            end = data + packed
            if flag & 8:                                         # sizes and checksum stand behind the data
                if method != zipfile.ZIP_DEFLATED:
                    break
                d, read, full, n = zlib.decompressobj(-15), 0, 0, 1 << 12
                f.seek(data)
                while not d.eof:
                    b, n = f.read(n), min(4 * n, 1 << 20)         # most members are small
                    if not b:
                        return out, pos                          # cut inside this member
                    read += len(b)
                    full += len(d.decompress(b))
                packed = read - len(d.unused_data)
                f.seek(data + packed)
                t = f.read(24)
                k = 4 if t[:4] == b"PK\x07\x08" else 0
                crc = int.from_bytes(t[k:k + 4], "little")
                wide = int.from_bytes(t[k + 4:k + 12], "little") == packed and int.from_bytes(t[k + 12:k + 20], "little") == full
                end = data + packed + k + (20 if wide else 12)
            if end > size:
                break                                            # cut inside this member
            z = zipfile.ZipInfo(raw.decode("utf-8" if flag & 0x800 else "cp437"),
                                ((dt >> 9) + 1980, dt >> 5 & 15, dt & 31, tm >> 11, tm >> 5 & 63, (tm & 31) * 2))
            z.compress_type, z.flag_bits, z.CRC, z.compress_size, z.file_size, z.header_offset, z.extract_version = method, flag, crc, packed, full, pos, ver
            out.append(z)
            pos = end
    return out, pos


def zip_repair(path):
    """Writes a new directory behind the whole members of a zip that has none; the file is changed in place.
    Returns the number of members and the bytes at the end that were given up."""
    infos, end = zip_walk(path)
    lost = os.path.getsize(path) - end
    with open(path, "r+b") as f:
        f.truncate(end)
    with zipfile.ZipFile(path, "a") as z:                        # without a directory, zipfile starts at the end
        z.filelist.extend(infos)
        z.NameToInfo.update({i.filename: i for i in infos})
        z._didModify = True
    return {"members": len(infos), "bytes_given_up": lost}


def zip_subset(url, pick, path, parts=8, deadline=None, gap=1 << 19, most=1 << 24):
    """Copy chosen members of a zip on the web into a small local zip, without fetching the rest.

    pick(list of ZipInfo) returns the wanted ones. Members that lie close together (less than `gap` bytes
    between them) come with one range request of at most about `most` bytes. Each member is checked against
    the CRC-32 of the archive. Returns bytes of the whole archive, members, bytes read, requests, seconds,
    and the names that did not arrive before the deadline."""
    t = time.time()
    rr = RangeReader(url, block=1 << 20)
    with zipfile.ZipFile(rr) as z:
        want = [i for i in pick(z.infolist()) if not i.is_dir()]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    span = lambda i: (i.header_offset, i.header_offset + 30 + len(i.filename.encode()) + 256 + i.compress_size)    # noqa: E731
    groups = []
    for i in sorted(want, key=lambda i: i.header_offset):
        a, b = span(i)
        if groups and a - groups[-1][1] <= gap and b - groups[-1][0] <= most:
            groups[-1][1] = max(b, groups[-1][1])
            groups[-1][2].append(i)
        else:
            groups.append([a, b, [i]])

    def one(g):
        if deadline and time.time() > deadline:
            return [(i, None) for i in g[2]]
        block, out = (rr.read_big if g[1] - g[0] > 2 * most else rr.read_range)(g[0], g[1] - g[0]), []
        for i in g[2]:
            o = i.header_offset - g[0]
            o += 30 + int.from_bytes(block[o + 26:o + 28], "little") + int.from_bytes(block[o + 28:o + 30], "little")
            body = block[o:o + i.compress_size]
            if len(body) < i.compress_size:                    # an unusually long header: ask again for this one
                body = rr.read_range(g[0] + o, i.compress_size)
            body = zlib.decompress(body, -15) if i.compress_type == zipfile.ZIP_DEFLATED else body
            if zlib.crc32(body) != i.CRC:
                raise ValueError(f"CRC of {i.filename} in {url} is wrong")
            out.append((i, body))
        return out

    late = []
    with zipfile.ZipFile(path + ".part", "w", zipfile.ZIP_STORED) as out, ThreadPoolExecutor(parts) as ex:
        big = [g for g in groups if g[1] - g[0] > 2 * most]      # these come alone, each with several requests
        for got in chain(ex.map(one, [g for g in groups if g[1] - g[0] <= 2 * most]), map(one, big)):
            for i, body in got:
                if body is None:
                    late.append(i.filename)
                else:
                    out.writestr(i.filename, body)
    os.replace(path + ".part", path)
    return {"url": url, "path": path, "archive_bytes": rr.size, "members": len(want) - len(late), "late": late,
            "bytes": rr.fetched, "requests": rr.requests, "seconds": round(time.time() - t, 1)}


# Hugging Face ---------------------------------------------------------------------------------
HF = "https://huggingface.co"


def hf_url(repo, path, revision="main"):
    return f"{HF}/datasets/{repo}/resolve/{revision}/{quote(path)}"


def hf_revision(repo):
    """Commit hash and licence tag of the main branch, so that a run can be pinned."""
    d = http_request(f"{HF}/api/datasets/{repo}").json()
    lic = [t.split(":", 1)[1] for t in d.get("tags", []) if t.startswith("license:")]
    return {"repo": repo, "sha": d.get("sha"), "lastModified": d.get("lastModified"),
            "gated": d.get("gated"), "license": lic}


def hf_tree(repo, path="", revision="main"):
    """All files below path: path, size, sha256 (None for small files that are not in LFS)."""
    p = "/" + quote(path) if path else ""
    url = f"{HF}/api/datasets/{repo}/tree/{revision}{p}?recursive=true&limit=1000"
    out = []
    while url:
        r = http_request(url)
        for e in r.json():
            if e.get("type") == "file":
                lfs = e.get("lfs") or {}
                out.append({"path": e["path"], "size": lfs.get("size", e.get("size")), "sha256": lfs.get("oid")})
        url = r.links.get("next", {}).get("url")
    return out


def hf_fetch(repo, files, dest, revision="main", workers=8, deadline=None):
    """Download files (rows of hf_tree) into dest, check size and sha256, return the manifest.

    Files that could not be fetched before the deadline are left out of the manifest.
    """
    def one(e):
        if deadline and time.time() > deadline:
            return None
        try:
            h = download(hf_url(repo, e["path"], revision), os.path.join(dest, e["path"]),
                         size=e["size"], sha256=e["sha256"], deadline=deadline)
        except TimeoutError:
            return None
        return {"path": e["path"], "bytes": h["bytes"], "sha256": h["sha256"], "checked": bool(e["sha256"])}

    with ThreadPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(one, files) if r]
    return pd.DataFrame(rows, columns=["path", "bytes", "sha256", "checked"])


def manifest_hash(man):
    """One hash for many files: sha256 over the sorted lines '<sha256>  <bytes>  <path>'."""
    lines = sorted(f"{r.sha256}  {r.bytes}  {r.path}" for r in man.itertuples())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def dev_half(name):
    """True for the development half. A fixed hash of the incident name decides, so that an early
    look at the data never touches the half that is kept for the pre-declared test."""
    return int(hashlib.sha256(str(name).encode()).hexdigest()[:8], 16) % 2 == 0


def hash_order(names, salt="dc"):
    """A fixed pseudo-random order, so that a run cut by time still sees an unbiased sample."""
    return sorted(names, key=lambda n: hashlib.sha256((salt + str(n)).encode()).hexdigest())


# ---------------------------------------------------------------------------------------------
# 2. Tables
# ---------------------------------------------------------------------------------------------
def parquet_columns(src):
    try:
        import pyarrow.parquet as pq
        return list(pq.ParquetFile(src).schema_arrow.names)
    except ImportError:
        import fastparquet
        if hasattr(src, "seek"):
            src.seek(0)
        return list(fastparquet.ParquetFile(src).columns)


def read_parquet(src, columns=None):
    """pandas table from a path or a bytes buffer, with whichever parquet engine is installed."""
    try:
        import pyarrow  # noqa: F401
        engine = "pyarrow"
    except ImportError:
        engine = "fastparquet"
    if isinstance(src, (bytes, bytearray)):
        if engine == "fastparquet":                             # it reads paths only
            with tempfile.NamedTemporaryFile(suffix=".parquet") as f:
                f.write(src)
                f.flush()
                return pd.read_parquet(f.name, columns=columns, engine=engine)
        src = io.BytesIO(src)
    return pd.read_parquet(src, columns=columns, engine=engine)


def epoch_seconds(x):
    """Any time column (datetime with or without zone, int or text in s, ms, us, ns) as float seconds."""
    s = pd.Series(x).reset_index(drop=True)
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    if pd.api.types.is_datetime64_dtype(s.dtype):
        return s.astype("datetime64[ns]").astype("int64").to_numpy() / 1e9
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    if np.isnan(v).all():
        return epoch_seconds(pd.to_datetime(s, utc=True, errors="coerce"))
    m = np.nanmedian(np.abs(v))
    return v / (1e9 if m > 1e17 else 1e6 if m > 1e14 else 1e3 if m > 1e11 else 1.0)


def _code_is_error(code):
    """gRPC codes 1 to 16 and HTTP codes from 400 on count as errors; 0, 2xx, 3xx and blank do not."""
    c = pd.to_numeric(pd.Series(code), errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    with np.errstate(invalid="ignore"):
        return ((c >= 1) & (c <= 16)) | (c >= 400)


SERVICE_ALIAS = {"frontendservice": "frontend", "redis-cart": "redis"}


def _clean_service(s):
    s = pd.Series(s).astype("object").where(pd.notna(s), "unknown").astype(str)
    u = {k: SERVICE_ALIAS.get(k.split(".")[0], k.split(".")[0]) for k in s.unique()}
    return s.map(u).to_numpy(dtype=object)


JAEGER_COLS = ["traceID", "spanID", "parentSpanID", "serviceName", "operationName", "startTime",
               "startTimeMillis", "duration", "statusCode"]
OTEL_COLS = ["time", "trace_id", "span_id", "parent_span_id", "service_name", "span_name", "duration"]


def normalise_traces(df, ids=False):
    """Bring a trace table to the common form (see top of file). The format is seen from the columns.

    Jaeger style (RCAEval, Zenodo 22942816): startTime and duration in microseconds, statusCode.
    OpenTelemetry style (OpenRCA 2.0, RCABench): time, duration in nanoseconds, attr.* status.
    Nezha: StartTimeUnixNano, Duration in microseconds, no status.
    """
    c = set(df.columns)
    if "startTime" in c or "startTimeMillis" in c:
        t = epoch_seconds(df["startTime"] if "startTime" in c else df["startTimeMillis"])
        dur = pd.to_numeric(df["duration"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan) / 1e3
        svc, op = df["serviceName"], df["operationName"] if "operationName" in c else ""
        err = _code_is_error(df["statusCode"]) if "statusCode" in c else np.zeros(len(df), bool)
        idc = ("traceID", "spanID", "parentSpanID")
    elif "service_name" in c and "span_name" in c:
        t = epoch_seconds(df["time"])
        dur = pd.to_numeric(df["duration"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan) / 1e6
        svc, op = df["service_name"], df["span_name"]
        err = np.zeros(len(df), bool)
        for col in df.columns:
            low = col.lower()
            if low.endswith("status_code") and "response" not in low and "http" not in low and "grpc" not in low:
                txt = df[col].astype("object").astype(str).str.lower()
                err |= txt.isin(["error", "status_code_error", "2", "2.0"]).to_numpy()
            elif low.endswith("response.status_code") or low.endswith("http.status_code"):
                v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
                with np.errstate(invalid="ignore"):
                    err |= v >= 500
            elif low.endswith("grpc.status_code"):
                v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
                with np.errstate(invalid="ignore"):
                    err |= (v >= 1) & (v <= 16)
        idc = ("trace_id", "span_id", "parent_span_id")
    elif "StartTimeUnixNano" in c:
        t = epoch_seconds(df["StartTimeUnixNano"])
        dur = pd.to_numeric(df["Duration"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan) / 1e3
        svc = df["PodName"].astype(str).str.replace(r"-[0-9a-f]{6,10}-[0-9a-z]{5}$", "", regex=True)
        op = df["OperationName"]
        err = np.zeros(len(df), bool)
        idc = ("TraceID", "SpanID", "ParentID")
    else:
        raise ValueError(f"unknown trace format, columns {sorted(c)[:20]}")
    out = pd.DataFrame({"t": t, "dur": dur, "service": _clean_service(svc),
                        "op": np.asarray(pd.Series(op, index=df.index).astype(str), dtype=object)
                        if not isinstance(op, str) else np.full(len(df), "", dtype=object),
                        "err": err})
    if ids:
        for new, old in zip(("trace_id", "span_id", "parent_id"), idc):
            out[new] = df[old].astype("object").astype(str).to_numpy(dtype=object) if old in c else ""
    ok = np.isfinite(out["t"].to_numpy()) & np.isfinite(out["dur"].to_numpy())
    return out[ok].sort_values("t", kind="stable").reset_index(drop=True)


# RCAEval --------------------------------------------------------------------------------------
RCAEVAL_REPO = "phamquiluan/RCAEval"          # MIT on Hugging Face; Zenodo 14590730 is CC BY 4.0
RCAEVAL_ZENODO = {                            # name: (bytes as printed, md5)
    "RE1-OB.zip": ("31.0 MB", "47cce26ed24140e8974e68f9db2a5e9c"),
    "RE1-SS.zip": ("79.1 MB", "d2b15cbd3bb3cf6ec5f3cc65f7fac225"),
    "RE1-TT.zip": ("279.7 MB", "48a26925ce47fd4bcfbedbae4f31475b"),
    "RE2-OB.zip": ("1.2 GB", "b9e23f8842c404b396ffd2becff15de4"),
    "RE2-SS.zip": ("245.6 MB", "bd747a8fc7c5be00c613e13fbf9dd74b"),
    "RE2-TT.zip": ("2.8 GB", "a7fbcd1ada406067dcc50771ae398408"),
    "RE3-OB.zip": ("190.8 MB", "96947589084348f9d12cba370313458e"),
    "RE3-SS.zip": ("101.5 MB", "467964eddb2a4fef4d6486c4679e749b"),
    "RE3-TT.zip": ("241.7 MB", "ae1eb5906fb4d13a16a6a5e58faaf30b"),
}


def parse_rcaeval_case(name):
    """'re2ob_checkoutservice_cpu_1' -> suite, system, root service, fault, repetition."""
    m = re.match(r"^(re\d)(ob|ss|tt)_(.+)_([a-z0-9]+)_(\d+)$", name)
    if not m:
        raise ValueError(name)
    return {"suite": m[1].upper(), "system": m[2].upper(), "root": SERVICE_ALIAS.get(m[3], m[3]),
            "fault": m[4], "rep": int(m[5])}


def rcaeval_case(case_dir, what=("traces",), ids=False):
    """One case from the Parquet layout: inject time, common trace table, metrics table, logs table."""
    out = {"name": os.path.basename(os.path.normpath(case_dir))}
    out.update(parse_rcaeval_case(out["name"]))
    with open(os.path.join(case_dir, "inject_time.txt")) as f:
        out["t0"] = int(float(f.read().split()[0]))
    p = os.path.join(case_dir, "traces.parquet")
    if "traces" in what and os.path.exists(p):
        have = parquet_columns(p)
        out["traces"] = normalise_traces(read_parquet(p, [c for c in JAEGER_COLS if c in have]), ids=ids)
    p = os.path.join(case_dir, "metrics.parquet")
    if "metrics" in what and os.path.exists(p):
        out["metrics"] = read_parquet(p)
    p = os.path.join(case_dir, "logs.parquet")
    if "logs" in what and os.path.exists(p):
        out["logs"] = read_parquet(p)
    return out


# OpenRCA 2.0, public copy "ops-lite" ------------------------------------------------------------
OPSLITE_REPO = "anon-ops/ops-lite"            # Apache-2.0 on the card, anonymous copy of OpenRCA 2.0


def opslite_case(case_dir, ids=False, traces=True):
    """One case: t0 (start of the fault window), windows, root services, faults, label graph, traces.

    The time stamps inside causal_graph.json are partly set by the authors' rules (inferred
    states are moved to the onset of their cause), so they are not used as measured delays here.
    """
    def js(n):
        with open(os.path.join(case_dir, n)) as f:
            return json.load(f)
    env, lab = js("env.json"), js("label.json")
    faults = lab.get("faults", [])
    req = [f for f in faults if f.get("role") == "required"]
    out = {"name": lab.get("case", os.path.basename(os.path.normpath(case_dir))),
           "system": re.sub(r"\d+$", "", str(lab.get("system", ""))),
           "t0": int(env["ABNORMAL_START"]), "normal_start": int(env["NORMAL_START"]),
           "abnormal_end": int(env["ABNORMAL_END"]),
           "roots": sorted({f["service"] for f in req}), "faults": sorted({f["chaos_type"] for f in req}),
           "n_faults": len(faults), "n_required": len(req), "service_edges": lab.get("service_edges", [])}
    if traces:
        parts = []
        for w in ("normal", "abnormal"):
            p = os.path.join(case_dir, f"{w}_traces.parquet")
            if os.path.exists(p):
                have = parquet_columns(p)
                cols = [c for c in have if c in OTEL_COLS or c.lower().endswith("status_code")]
                parts.append(normalise_traces(read_parquet(p, cols), ids=ids))
        out["traces"] = pd.concat(parts, ignore_index=True) if parts else None
    return out


# INESC TEC / FEUP telemetry, Zenodo 22942816 ----------------------------------------------------
FEUP_RECORD = "22942816"
FEUP_FILES = {                                # name: (size as printed, md5 as printed)
    "ob_online_boutique.zip": ("1.7 GB", "8c29a4be4cc437d536423ee098b66f54"),
    "ob_online_boutique_failure.zip": ("522.8 MB", "3dbfa9cb645e77556f612ddfce86cce3"),
    "ss_sock_shop.zip": ("1.5 GB", "c568ae977d0c550d480dbdd001655d6a"),
    "tt_train_ticket_anomaly_injection_logs.zip": ("100.5 kB", "3ace9aababb5328429b9bfd50aa7c529"),
    "tt_train_ticket_failures.zip": ("1.4 GB", "34c1f3473ff3845b61fa59d83ca1f6bd"),
    "tt_train_ticket_prepared.zip": ("2.8 GB", "95401c21f5774741db3aed8906a71760"),
}


ZENODO = "https://zenodo.org"


def zenodo_url(record, name):
    return f"{ZENODO}/records/{record}/files/{quote(name)}?download=1"


def first_number(x):
    m = re.search(r"\d+(?:\.\d+)?", str(x))
    return float(m[0]) if m else float("nan")


def feup_injections(zf):
    """All injections of an open zip: id, service, fault, rep, start, end (Unix seconds)."""
    rows = []
    for n in zf.namelist():
        b = os.path.basename(n)
        if not re.match(r"^(injection|failure|sla_failure)_.*\.(txt|json)$", b):
            continue
        raw = zf.read(n).decode("utf-8", "replace")
        if b.endswith(".json"):
            d = json.loads(raw)
        else:
            d = {}
            for line in raw.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    d[k.strip().lower()] = v.strip()
        low = {str(k).lower(): v for k, v in d.items()}
        get = lambda *ks: next((low[k] for k in ks if k in low and low[k] not in (None, "")), None)  # noqa: E731
        start, end = get("fault_start_unix", "start_unix"), get("fault_end_unix", "end_unix")
        if start is None:
            continue
        m = re.search(r"_r?(\d+)\.(?:txt|json)$", b)
        rows.append({"id": b.rsplit(".", 1)[0], "service": str(get("service") or ""),
                     "fault": "failure" if "failure" in b.split("_")[0] or b.startswith("sla_")
                     else str(get("fault_type", "type") or ""),
                     "rep": int(m[1]) if m else -1, "start": first_number(start),
                     "end": first_number(end) if end is not None else np.nan, "file": n})
    return pd.DataFrame(rows).sort_values("start", ignore_index=True) if rows else \
        pd.DataFrame(columns=["id", "service", "fault", "rep", "start", "end", "file"])


_WIN = re.compile(r"/(events|logs|metrics|traces)_(\d{8}-\d{6})_(\d{8}-\d{6})\.(csv|json)$")
_SNAP = re.compile(r"/(\d{9,11})/(events|logs|metrics|traces)\.(csv|json)$")


def feup_windows(zf):
    """Telemetry files of an open zip: kind, start and end from the name (clock text or Unix), file, bytes."""
    rows = []
    for i in zf.infolist():
        m = _WIN.search("/" + i.filename)
        if m:
            a, b = (pd.Timestamp(m[k].replace("-", "T")).timestamp() for k in (2, 3))
            rows.append((m[1], a, b, "clock", i.filename, i.file_size))
            continue
        m = _SNAP.search("/" + i.filename)
        if m:
            rows.append((m[2], float(m[1]), np.nan, "unix", i.filename, i.file_size))
    w = pd.DataFrame(rows, columns=["kind", "start", "end", "clock", "file", "bytes"])
    return w.sort_values(["kind", "start"], ignore_index=True)


def feup_clock_shift(zf, windows, probes=5):
    """Seconds to add to the clock text of the file names to get Unix time.

    The names use the clock of the collecting computer. The spans inside carry Unix time, so the
    shift is the median difference, rounded to a quarter of an hour (0 for snapshots named in Unix time).
    """
    w = windows[(windows.kind == "traces") & (windows.bytes > 2000)]
    if len(w) == 0 or (w.clock == "unix").all():
        return 0.0
    d = []
    for r in w.iloc[np.linspace(0, len(w) - 1, min(probes, len(w))).astype(int)].itertuples():
        t = normalise_traces(pd.read_csv(zf.open(r.file), nrows=2000, low_memory=False))["t"]
        if len(t):
            d.append(float(t.median()) - (r.start + r.end) / 2)
    return float(np.round(np.median(d) / 900) * 900) if d else 0.0


def feup_reach(w, shift):
    """First and last second that a telemetry file can hold. A file named by two clock times holds the time between
    them. A folder named by one Unix time was written after the minute it holds (the two Train Ticket folders that
    were looked at hold the time from 127 to 67 seconds before their name), so it gets a wide margin."""
    one = w.clock.to_numpy() == "unix"
    return pd.Series(np.where(one, w.start - 300, w.start + shift), index=w.index), pd.Series(np.where(one, w.start + 60, w.end + shift), index=w.index)


def feup_traces(zf, windows, shift, lo, hi, ids=False):
    """Common trace table of all spans that start in [lo, hi) (Unix seconds)."""
    w = windows[windows.kind == "traces"]
    a, b = feup_reach(w, shift)
    pick = w[(b > lo - 120) & (a < hi + 120)]
    parts = []
    for f in pick.file:
        with zf.open(f) as h:
            try:
                d = pd.read_csv(h, usecols=lambda c: c in JAEGER_COLS, low_memory=False)
            except pd.errors.EmptyDataError:
                continue
        if len(d):
            parts.append(normalise_traces(d, ids=True))
    if not parts:
        return pd.DataFrame(columns=["t", "dur", "service", "op", "err"])
    t = pd.concat(parts, ignore_index=True)
    t = t[(t.t >= lo) & (t.t < hi)]
    t = t[~t.duplicated("span_id") | (t.span_id == "")]          # snapshots may overlap
    t = t.sort_values("t", kind="stable").reset_index(drop=True)
    return t if ids else t.drop(columns=["trace_id", "span_id", "parent_id"])


def _feup_pick(windows, kind, shift, lo, hi):
    w = windows[windows.kind == kind]
    a, b = feup_reach(w, shift)
    return w[(b > lo - 60) & (a < hi + 60)].file


def feup_metrics(zf, windows, shift, lo, hi):
    """Metrics between lo and hi (Unix seconds) as one table: time and one column <service>_<metric>."""
    got = {}
    for f in _feup_pick(windows, "metrics", shift, lo, hi):
        for k, v in json.loads(zf.read(f)).items():
            for p in v or []:
                if p and p[1] is not None and lo <= float(p[0]) < hi:
                    got.setdefault(k, {})[int(float(p[0]))] = float(p[1])
    d = pd.DataFrame({k: pd.Series(v) for k, v in got.items()}).sort_index()
    d.index.name = "time"
    return d.reset_index()


def feup_merged_series(stream, chunk=1 << 24):
    """Series of a merged metrics.json ({"<service>_<metric>": [[second, value], ...], ...}) one after the other, as
    (name, seconds, values). The file of the Train Ticket part has 1.75 GB, so it is never in memory as a whole."""
    key, stop, buf, seen, m, eof = re.compile(rb'"([^"]{1,300})"\s*:\s*\['), re.compile(rb"\]\s*\]"), bytearray(), 0, None, False
    while True:
        if m is None:
            m = key.search(buf)
            if m:
                name, a = m[1].decode(), m.end()
                seen = a
        if m is not None:
            e = re.compile(rb"\s*\]").match(buf, a)
            if e and e.end() <= len(buf):                        # an empty list
                yield name, np.empty(0), np.empty(0)
                buf, m = buf[e.end():], None
                continue
            e = stop.search(buf, max(a, seen - 64))
            if e:
                v = np.fromstring(bytes(buf[a:e.start()]).translate(None, b"[] \n\r\t").replace(b"null", b"nan").decode(), sep=",").reshape(-1, 2)
                yield name, v[:, 0], v[:, 1]
                buf, m = buf[e.end():], None
                continue
            seen = len(buf)
        if eof:
            return
        b = stream.read(chunk)
        eof = not b
        buf += b


def feup_merged_windows(stream, spans):
    """Cuts the merged metrics into windows. spans: name -> (first second, end second). Returns name -> table with
    time and one column <service>_<metric>, on whole seconds; seconds that the authors took out are missing."""
    got = {k: {} for k in spans}
    for name, t, v in feup_merged_series(stream):
        o = np.argsort(t, kind="stable")
        t, v = np.floor(t[o]).astype("int64"), v[o]
        for k, (lo, hi) in spans.items():
            i, j = np.searchsorted(t, [lo, hi])
            if j > i:
                got[k][name] = pd.Series(v[i:j], index=t[i:j]).groupby(level=0).last()
    out = {}
    for k, c in got.items():
        d = pd.DataFrame(c).sort_index()
        d.index.name = "time"
        out[k] = d.reset_index()
    return out


def rcaeval_names(d):
    """Column names of the FEUP metrics in the layout of RCAEval: <service>_latency-90 instead of <service>_latency_90."""
    return d.rename(columns=lambda c: re.sub(r"_latency_(\d+)$", r"_latency-\1", str(c)))


def feup_table(zf, windows, kind, shift, lo, hi):
    """Logs or Kubernetes events between lo and hi with a column t (Unix seconds); other columns as delivered."""
    parts = []
    for f in _feup_pick(windows, kind, shift, lo, hi):
        with zf.open(f) as h:
            try:
                d = pd.read_csv(h, low_memory=False)
            except pd.errors.EmptyDataError:
                continue
        c = next((x for x in ("timestamp_ms", "timestamp", "time") if x in d), None)
        if len(d) and c:
            parts.append(d.assign(t=epoch_seconds(d[c])))
    if not parts:
        return pd.DataFrame(columns=["t"])
    d = pd.concat(parts, ignore_index=True)
    return d[(d.t >= lo) & (d.t < hi)].drop_duplicates().sort_values("t", kind="stable", ignore_index=True)


def opslite_table(case_dir, kind):
    """Metrics ('metrics', 'metrics_sum', 'metrics_histogram') or logs ('logs') of one OpenRCA 2.0 case, quiet and
    fault window together, with a column t (Unix seconds); other columns as delivered."""
    parts = [read_parquet(p) for p in (os.path.join(case_dir, f"{w}_{kind}.parquet") for w in ("normal", "abnormal")) if os.path.exists(p)]
    if not parts:
        return pd.DataFrame(columns=["t"])
    d = pd.concat(parts, ignore_index=True)
    return d.assign(t=epoch_seconds(d["time"])).sort_values("t", kind="stable", ignore_index=True)


OPSLITE_KINDS = {"cpu": ("metrics", "k8s.pod.cpu.usage"), "mem": ("metrics", "k8s.pod.memory.working_set"), "disk": ("metrics", "k8s.pod.filesystem.usage"),
                 "restarts": ("metrics", "k8s.container.restarts"), "net": ("metrics_sum", "k8s.pod.network.io"), "neterr": ("metrics_sum", "k8s.pod.network.errors")}


def opslite_series(case_dir, kinds=OPSLITE_KINDS, spans=True, window=15):
    """One OpenRCA 2.0 case as a table with one row per second, in the layout of the RCAEval metrics: time and
    <service>_<kind>.

    Recorded: cpu (cores), mem and disk (bytes in use), restarts (count), net and neterr (growth per second of the
    byte and error counters; the release does not say which direction a row means, so the rows of one pod and one
    time stamp are added up). From the spans: workload, error, latency-90 (see spans_to_metrics).
    The row of second s holds what was known at its end: a sample counts from its own time stamp on until the next
    one, at most three of its usual steps. Pods of one service are added up."""
    c = opslite_case(case_dir, traces=spans)
    lo, hi = int(c["normal_start"]), int(c["abnormal_end"])
    known, out, tab = np.arange(lo, hi) + 1.0, {"time": np.arange(lo, hi)}, {}
    for kind, (table, metric) in kinds.items():
        if table not in tab:
            tab[table] = opslite_table(case_dir, table)
        m = tab[table]
        m = m[(m["metric"] == metric) & m["value"].notna()] if len(m) else m
        if not len(m):
            continue
        g = pd.DataFrame({"service": m["service_name"].fillna("").astype(str).to_numpy(), "t": m["t"].to_numpy(), "v": pd.to_numeric(m["value"], errors="coerce").to_numpy(dtype=float),
                          "pod": m[[x for x in ("attr.k8s.pod.name", "attr.k8s.container.name") if x in m]].astype(str).agg("|".join, axis=1).to_numpy()})
        g = g[g.service != ""].groupby(["service", "pod", "t"], sort=True).v.agg(["sum", "size"]).reset_index()
        for (service, _), x in g.groupby(["service", "pod"], sort=False):
            x = x[x["size"] == x["size"].mode().iloc[-1]]        # a time stamp with a row missing would look like a jump
            t, v = x.t.to_numpy(), x["sum"].to_numpy()
            if table == "metrics_sum":
                if len(t) < 2:
                    continue
                v = np.diff(v) / np.maximum(np.diff(t), 1e-3)
                t, v = t[1:][v >= 0], v[v >= 0]                   # a counter that fell was set back by a restart
            if not len(t):
                continue
            step = float(np.median(np.diff(t))) if len(t) > 1 else 10.0
            i = np.searchsorted(t, known, side="left") - 1
            now = np.where((i >= 0) & (known - t[np.maximum(i, 0)] <= max(3 * step, 5.0)), v[np.maximum(i, 0)], np.nan)
            old = out.get(f"{service}_{kind}")
            out[f"{service}_{kind}"] = now if old is None else np.where(np.isnan(old), now, old + np.nan_to_num(now))
    d = pd.DataFrame(out)
    return d.merge(spans_to_metrics(c["traces"], lo, hi, window=window), on="time", how="left") if spans else d


def spans_to_metrics(tr, lo, hi, window=15, q=0.90):
    """Per-second series from spans, in the layout of the RCAEval metrics: time, <service>_workload (spans per
    second), <service>_error (failed spans per second), <service>_latency-90 (milliseconds).

    The value at second t uses only spans that ENDED in the `window` seconds up to t, so nothing is known too
    early. The quantile comes from a histogram with steps of 2 percent. Without a span in the window the latency
    is missing (NaN) and the two rates are 0."""
    lo, hi = int(lo), int(hi)
    n = hi - lo
    end = tr.t.to_numpy() + tr.dur.to_numpy() / 1e3
    b = np.floor(end - lo).astype(np.int64)
    ok = (b >= 0) & (b < n)
    svc, names = pd.factorize(tr.service.to_numpy(), sort=True)
    step, low = np.log(1.02), np.log(1e-3)
    h = np.clip(((np.log(np.maximum(tr.dur.to_numpy(), 1e-3)) - low) / step).astype(np.int64), 0, 1199)
    err, out = tr.err.to_numpy(), {"time": np.arange(lo, hi)}
    run = lambda c: c - np.concatenate([np.zeros((min(window, n),) + c.shape[1:]), c[:-window]])[:n]        # noqa: E731
    for i, name in enumerate(names):
        k = ok & (svc == i)
        c = np.bincount(b[k] * 1200 + h[k], minlength=n * 1200).reshape(n, 1200).cumsum(axis=0).astype(float)
        c = run(c)
        total = c.sum(axis=1)
        e = run(np.bincount(b[k & err], minlength=n).cumsum().astype(float))
        at = (c.cumsum(axis=1) >= q * total[:, None]).argmax(axis=1)
        out[f"{name}_workload"], out[f"{name}_error"] = total / window, e / window
        out[f"{name}_latency-90"] = np.where(total > 0, np.exp(low + step * (at + 0.5)), np.nan)
    return pd.DataFrame(out)


# Nezha (GitHub, MIT) ---------------------------------------------------------------------------
NEZHA = "https://raw.githubusercontent.com/IntelligentDDS/Nezha/main/rca_data"
NEZHA_DAYS = {"2022-08-22": "OB", "2022-08-23": "OB", "2023-01-29": "TT", "2023-01-30": "TT"}


def nezha_faults(day, get=None):
    get = get or (lambda u: http_request(u).content)
    d = json.loads(get(f"{NEZHA}/{day}/{day}-fault_list.json"))
    rows = [{"day": day, "system": NEZHA_DAYS[day], "t0": int(x["inject_timestamp"]),
             "root": re.sub(r"-[0-9a-f]{6,10}-[0-9a-z]{5}$", "", x["inject_pod"]), "fault": x["inject_type"]}
            for v in d.values() for x in v]
    return pd.DataFrame(rows).sort_values("t0", ignore_index=True)


def nezha_traces(day, lo, hi, get=None, ids=False):
    """Spans of one day between lo and hi (Unix seconds) from the per-minute files."""
    get = get or (lambda u: http_request(u, tries=3).content)
    parts, missing = [], []
    for m in range(int(lo // 60) - 1, int(hi // 60) + 2):
        hm = time.strftime("%H_%M", time.gmtime(m * 60))
        try:
            parts.append(normalise_traces(pd.read_csv(io.BytesIO(get(f"{NEZHA}/{day}/trace/{hm}_trace.csv"))), ids=ids))
        except RuntimeError:
            missing.append(hm)
    if not parts:
        return pd.DataFrame(columns=["t", "dur", "service", "op", "err"]), missing
    t = pd.concat(parts, ignore_index=True)
    return t[(t.t >= lo) & (t.t < hi)].sort_values("t", ignore_index=True), missing


# DejaVu (Zenodo 6955909, CC BY 4.0) -------------------------------------------------------------
DEJAVU = {"A1.zip": "13f7dfef84cace7c8652a44b5aa6167a", "A2.zip": "6d76c9aacba554306877eaee7a86cb13",
          "B.zip": "452ffa694fbe370f66feebbd0e875909", "C.zip": "37308c9161a8ea9aae70e5ebb6888a1d",
          "D.zip": "4f92df43302f0aa89b6fe2d80c830fdd"}


def dejavu_faults(zf):
    """Failures of one DejaVu archive: all columns of faults.csv plus t0 (Unix seconds) and roots (list of units)."""
    d = pd.read_csv(zf.open(next(n for n in zf.namelist() if n.endswith("faults.csv"))))
    return d.assign(t0=epoch_seconds(d["timestamp"]), roots=d["root_cause_node"].astype(str).str.split(";")).sort_values("t0", ignore_index=True)


def dejavu_metrics(zf, chunk=2_000_000):
    """Metrics in long form: t (Unix seconds), unit, metric, value. The files name a series '<unit>##<metric>'.
    The pickle files of the archives are never opened."""
    parts = []
    for c in pd.read_csv(zf.open(next(n for n in zf.namelist() if n.endswith("metrics.csv"))), usecols=["timestamp", "name", "value"], chunksize=chunk):
        code, names = pd.factorize(c["name"])
        u = [str(n).split("##", 1) if "##" in str(n) else ["", str(n)] for n in names]
        parts.append(pd.DataFrame({"t": epoch_seconds(c["timestamp"]), "unit": pd.Categorical.from_codes(code, [str(n) for n in names]), "value": c["value"].to_numpy()})
                     .assign(metric=np.array([x[1] for x in u], dtype=object)[code], unit=np.array([x[0] for x in u], dtype=object)[code]))
    return pd.concat(parts, ignore_index=True)[["t", "unit", "metric", "value"]]


# ---------------------------------------------------------------------------------------------
# 3. Call graph
# ---------------------------------------------------------------------------------------------
def call_edges(tr):
    """Caller and callee services with counts, from parent span ids (table read with ids=True)."""
    own = tr[["span_id", "service"]].rename(columns={"span_id": "parent_id", "service": "caller"})
    j = tr[["parent_id", "service"]].merge(own.drop_duplicates("parent_id"), on="parent_id", how="inner")
    j = j[j.caller != j.service]
    e = j.groupby(["caller", "service"]).size().reset_index(name="n")
    return e.rename(columns={"service": "callee"}).sort_values("n", ascending=False, ignore_index=True)


def hop_distance(edges, root):
    """Hops from the root service: {service: (steps, 'up' to callers | 'down' to callees | 'mixed')}.

    'up' follows the calls backwards, which is the way most faults travel (a slow callee slows its caller).
    """
    up, down = {}, {}
    for r in edges.itertuples():
        up.setdefault(r.callee, set()).add(r.caller)
        down.setdefault(r.caller, set()).add(r.callee)
    both = {k: up.get(k, set()) | down.get(k, set()) for k in set(up) | set(down)}

    def bfs(nb):
        d, q = {root: 0}, [root]
        for x in q:
            for y in nb.get(x, ()):
                if y not in d:
                    d[y] = d[x] + 1
                    q.append(y)
        return d
    du, dd, db = bfs(up), bfs(down), bfs(both)
    out = {}
    for s, h in db.items():
        if s == root:
            out[s] = (0, "root")
        elif s in du:
            out[s] = (du[s], "up")
        elif s in dd:
            out[s] = (dd[s], "down")
        else:
            out[s] = (h, "mixed")
    return out


# ---------------------------------------------------------------------------------------------
# 4. Onset rule
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OnsetRule:
    """When does a service start to misbehave after time t0? One rule for all trace sets.

    Spans are counted in bins of `width` seconds. Three signals:
      slow  = per operation of a service: share of spans slower than the 95th percentile of this
              operation before t0,
      error = per operation: share of spans with an error code,
      drop  = per service: number of spans (only a fall counts).
    Centre and scale of a signal come from the bins of the last `base` seconds before t0: median and
    1.4826 * MAD, with floors (0.05 for shares, 10 percent of the median for the count).
    A bin is odd if it lies more than k scales above (slow, error) or below (drop) the centre.
    The onset is the start of the first bin within `horizon` seconds after t0 that is odd and is
    followed by oddness in at least `need` of the `of` bins that start with it (3 of 4).
    Bins with fewer than min_spans spans give no share, and an operation or service with a median below
    min_spans is left out. The onset of a service is the earliest one over its operations and signals.

    Setting: on the one real RCAEval sample case, at 28 quiet moments with 7 services each, the default rule
    never fired (0 of 196); with 1-second bins the same holds for min_spans=10, need=5, of=6 (RULE_1S), while
    3 of 4 would fire in 12 percent. Looking at each operation finds the injected fault of that case (60 s);
    the share over all operations of the service misses it.
    """
    width: float = 5.0
    base: float = 300.0
    horizon: float = 300.0
    k: float = 4.0
    need: int = 3
    of: int = 4
    min_spans: int = 5
    slow_q: float = 0.95
    floor_share: float = 0.05
    floor_count: float = 0.10


RULE_1S = OnsetRule(width=1.0, min_spans=10, need=5, of=6)


def add_codes(tr):
    """Integer codes for service and for service with operation. Do it once when several rules follow."""
    a, names = pd.factorize(tr.service.to_numpy(), sort=True)
    b, _ = pd.factorize(tr.op.to_numpy())
    out = tr.assign(_svc=a, _key=a.astype("int64") * (int(b.max(initial=0)) + 1) + b)
    out.attrs["services"] = list(names)
    return out


def _first_run(odd, need, of):
    """Index of the first True that starts a stretch of `of` bins with at least `need` True, else -1."""
    n = len(odd)
    if n == 0:
        return -1
    c = np.concatenate([[0], np.cumsum(odd.astype(int))])
    ends = np.minimum(np.arange(n) + of, n)
    ok = odd & ((c[ends] - c[np.arange(n)]) >= need)
    i = np.flatnonzero(ok)
    return int(i[0]) if len(i) else -1


def find_onsets(tr, t0, rule=OnsetRule()):
    """Onset per service after t0. Returns service, onset (seconds after t0, NaN if none), signal,
    rate (spans per second before t0)."""
    w = rule.width
    nb, nh = int(round(rule.base / w)), int(round(rule.horizon / w))
    n_b, t = nb + nh, tr.t.to_numpy()
    x = tr[(t >= t0 - nb * w) & (t < t0 + nh * w)]
    if len(x) == 0:
        return pd.DataFrame(columns=["service", "onset", "signal", "rate"])
    if "_key" not in x.columns:
        x = add_codes(x)
    s, u = pd.factorize(x["_svc"].to_numpy(), sort=True)
    names = [x.attrs["services"][i] for i in u]
    key, _ = pd.factorize(x["_key"].to_numpy())
    n_s, n_k = len(names), int(key.max()) + 1
    owner = np.zeros(n_k, dtype=int)
    owner[key] = s
    b = np.clip(np.floor((x.t.to_numpy() - (t0 - nb * w)) / w).astype(int), 0, n_b - 1)
    dur, before = x.dur.to_numpy(), b < nb
    thr = np.full(n_k, np.inf)
    if before.any():
        q = pd.Series(dur[before]).groupby(key[before]).quantile(rule.slow_q)
        thr[q.index.to_numpy()] = q.to_numpy()

    def table(row, n, weight=None):
        return np.bincount(row * n_b + b, weights=weight, minlength=n * n_b).reshape(n, n_b).astype(float)

    count = table(key, n_k)
    slow = table(key, n_k, (dur > thr[key]).astype(float))
    fail = table(key, n_k, x.err.to_numpy().astype(float))
    total = table(s, n_s)
    best, sig = np.full(n_s, np.inf), [""] * n_s

    def look(i, m, sign, floor, label):
        pre = m[:nb][np.isfinite(m[:nb])]
        if len(pre) < max(6, nb // 4):
            return
        c = np.median(pre)
        scale = max(1.4826 * np.median(np.abs(pre - c)), floor)
        with np.errstate(invalid="ignore"):
            j = _first_run(sign * (m[nb:] - c) / scale > rule.k, rule.need, rule.of)
        if j >= 0 and j * w < best[i]:
            best[i], sig[i] = j * w, label

    for j in np.flatnonzero(np.median(count[:, :nb], axis=1) >= rule.min_spans):
        enough = np.where(count[j] >= rule.min_spans, count[j], np.nan)
        look(owner[j], slow[j] / enough, 1, rule.floor_share, "slow")
        if fail[j].any():
            look(owner[j], fail[j] / enough, 1, rule.floor_share, "error")
    for i in range(n_s):
        c = np.median(total[i, :nb])
        if c >= rule.min_spans:
            look(i, total[i], -1, max(rule.floor_count * c, 1.0), "drop")
    return pd.DataFrame({"service": names, "onset": np.where(np.isfinite(best), best, np.nan), "signal": sig,
                         "rate": total[:, :nb].sum(axis=1) / (nb * w)})


def placebo_onsets(tr, t0, rule=OnsetRule(), shift=None):
    """The same rule at a moment before the fault, when nothing was injected. Its hit rate is the noise
    floor of the rule. The moment is t0 - shift; the horizon is cut so that it ends at t0."""
    shift = shift or min(rule.horizon, rule.base / 2)
    r = replace(rule, base=rule.base - shift, horizon=shift)
    return find_onsets(tr[tr.t.to_numpy() < t0], t0 - shift, r)


def metric_onsets(df, t0, step=5.0, base=300.0, horizon=300.0, k=8.0, need=3, of=4, time_col="time"):
    """Onset per service from a wide metric table with columns <service>_<metric> (RCAEval RE1).

    Each column is sampled every `step` seconds (last value). Scale: 1.4826 * MAD of the values before
    t0 with a floor of 5 percent of the median and of 10 percent of the standard deviation. A step is
    odd above k scales in either direction; the stretch rule is the one of OnsetRule. The onset of a
    service is the earliest onset over its columns; `signal` names the metric. k = 8 was set on the two sample
    cases of the RCAEval and BARO repositories, where about 8 percent of the services still fire within 150 s of
    quiet time: with so many columns this rule is noisier than the one on spans.
    """
    t = epoch_seconds(df[time_col]) - t0
    grid = np.arange(-base, horizon, step)
    idx = np.searchsorted(t, grid, side="right") - 1
    nb = int(round(base / step))
    best = {}
    for c in df.columns:
        if c == time_col or c.startswith("time") or "_" not in c or c.endswith("latency-50"):
            continue
        svc, met = c.split("_", 1)
        v = pd.to_numeric(df[c], errors="coerce").ffill().to_numpy(dtype="float64", na_value=np.nan)
        g = np.where(idx >= 0, v[np.maximum(idx, 0)], np.nan)
        pre = g[:nb][np.isfinite(g[:nb])]
        svc = SERVICE_ALIAS.get(svc, svc)
        best.setdefault(svc, (np.nan, ""))
        if len(pre) < nb // 4:
            continue
        m = np.median(pre)
        sc = max(1.4826 * np.median(np.abs(pre - m)), 0.05 * abs(m), 0.1 * np.std(pre), 1e-12)
        with np.errstate(invalid="ignore"):
            odd = np.abs(g[nb:] - m) / sc > k
        j = _first_run(odd, need, of)
        if j >= 0 and not best[svc][0] <= j * step:
            best[svc] = (j * step, met)
    return pd.DataFrame([(s, o, m) for s, (o, m) in best.items()], columns=["service", "onset", "signal"])


def spearman(a, b):
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return float(a.rank().corr(b.rank()))


def delay_summary(rows, by, col="onset"):
    """Per group: observations, share with an onset, and the quantiles of the onsets."""
    out = []
    for k, g in rows.groupby(by, sort=True, dropna=False):
        d = g[col].dropna().to_numpy(dtype=float)
        q = np.quantile(d, [0.1, 0.25, 0.5, 0.75, 0.9]) if len(d) else [np.nan] * 5
        k = k if isinstance(k, tuple) else (k,)
        out.append((*k, len(g), len(d), len(d) / len(g), *q))
    names = [by] if isinstance(by, str) else list(by)
    return pd.DataFrame(out, columns=names + ["n", "n_onset", "share", "q10", "q25", "q50", "q75", "q90"])


def repeatability(rows, pair=("root", "service"), incident="incident", col="onset", min_half=3, seed=7):
    """Do the delays of a pair come back? Incidents are split in two halves at random (fixed seed), the
    median delay of each pair with at least min_half onsets per half is compared between the halves.

    Returns the number of pairs, Spearman correlation of the medians, median absolute difference of the
    medians, and the share of the delay variance that lies between pairs (1 - within / total).
    """
    d = rows.dropna(subset=[col])
    inc = np.array(sorted(d[incident].unique()), dtype=object)
    rng = np.random.default_rng(seed)
    first = set(rng.permutation(inc)[: len(inc) // 2])
    h = d[incident].isin(first)
    g = [x.groupby(list(pair))[col].agg(["median", "size"]) for x in (d[h], d[~h])]
    g = [x[x["size"] >= min_half]["median"] for x in g]
    j = pd.concat(g, axis=1, keys=["a", "b"]).dropna()
    big = d.groupby(list(pair)).filter(lambda x: len(x) >= 2 * min_half)
    share = float("nan")
    if len(big) > 5 and big[col].var() > 0:
        within = big.groupby(list(pair))[col].transform(lambda x: x - x.mean())
        share = float(1 - (within ** 2).mean() / big[col].var(ddof=0))
    return {"pairs": int(len(j)), "spearman": spearman(j.a, j.b) if len(j) else float("nan"),
            "median_abs_diff": float((j.a - j.b).abs().median()) if len(j) else float("nan"),
            "between_pair_share": share}


def window_preview(rows, pair=("root", "service"), col="onset", level=0.9, min_n=9):
    """How wide must a look-back window be to hold the delay with probability `level`?
    One width for all pairs (flat) against one width per pair. Descriptive, in sample, no coverage claim."""
    d = rows.dropna(subset=[col])
    if len(d) == 0:
        return {}
    q = lambda x: float(np.quantile(x, min(1.0, level * (1 + 1 / len(x))), method="higher"))  # noqa: E731
    p = d.groupby(list(pair))[col].agg(["size", q])
    p = p[p["size"] >= min_n]
    return {"flat_width": q(d[col].to_numpy()), "pairs_with_enough": int(len(p)),
            "median_pair_width": float(p.iloc[:, 1].median()) if len(p) else float("nan"),
            "mean_pair_width": float(p.iloc[:, 1].mean()) if len(p) else float("nan")}


# ---------------------------------------------------------------------------------------------
# 5. M100 ExaData (CINECA Marconi100), CC BY 4.0
# ---------------------------------------------------------------------------------------------
M100_MONTHS = {  # month: (Zenodo record, size as printed, md5 as printed or None)
    "20-03": ("7588815", "3.1 GB", "ba06160bbe5687846579fe424903af76"),
    "20-04": ("7588815", "210.8 MB", "1cd2ade092c286b9102ecacd24ba0289"),
    "20-05": ("7588815", "6.6 GB", "acc17e344755ef58a009592b362fd6bf"),
    "20-06": ("7588815", "5.2 GB", "020a708888080eb1d94964a653f7d5f2"),
    "20-07": ("7588815", "4.6 GB", "f5edcdc90b0246d50fb697cacf221434"),
    "20-08": ("7588815", "3.8 GB", "120a99924c7c13b6f59c09c97907117c"),
    "20-09": ("7588815", "4.2 GB", "369814cc4597aaab5d1bca55b5097f81"),
    "20-10": ("7588815", "5.4 GB", "616bc3118006b64af784f24605fd20a9"),
    "20-11": ("7588815", "7.6 GB", "bdd08f25c79417aaf9aa0ecbb75042ef"),
    "20-12": ("7588815", "4.0 GB", "1f3139428a96d1a208e195ed1d7870e6"),
    "21-01": ("7589131", "6.8 GB", "23010c76b0fa8a88b980afe0e53da323"),
    "21-02": ("7589131", "6.4 GB", "10eed30aa685300d811a42d8feb504b6"),
    "21-03": ("7589131", "601.9 MB", "3ce2cf1131024aeb22caf9cd87bdacb4"),
    "21-04": ("7589131", "6.9 GB", "5890f5c75368da66302b61be12d6aedc"),
    "21-05": ("7589131", "9.9 GB", "eed96a2d5b26e3d6f87c603d8104e6fd"),
    "21-06": ("7589131", "14.6 GB", "1dc58f8cd27c80c54886d742bc82e3d9"),
    "21-07": ("7589320", "16.1 GB", "c3fd741fceaa58210b2cedcc5d941acb"),
    "21-08": ("7589320", "15.8 GB", "a298f688670e31b1fc925cd8841beeff"),
    "21-09": ("7589320", "9.9 GB", "206647f98427a9f4e8139ccd954c5282"),
    "21-10": ("7589630", "14.8 GB", "c8a5fc0ea2dbc6f1b531ddd3b909d2b7"),
    "21-11": ("7589630", "14.5 GB", "5d086f756a6dd12b81ee7f50006fcfc9"),
    "21-12": ("7589630", "15.6 GB", "c0bea042254d228f1c878261671ad3ea"),
    "22-01": ("7589942", "15.8 GB", "127ce355ea476f3e9b9faeea3a7d1fbe"),
    "22-02": ("7589942", "8.2 GB", "04fad708ac2e51492541364ad90daad0"),
    "22-03": ("7590061", "31.5 GB", "4c74ad95b6d837d409e24216389bb25e"),
    "22-05": ("7590547", "33.2 GB", None),                                    # size from the article, 22-04 and 22-07: record not known
    "22-06": ("7590555", "27.7 GB", "171b6abddc7325ea2804fc8273845f9b"),
    "22-08": ("7590574", "37.9 GB", None),
    "22-09": ("7590583", "34.1 GB", "9caa1b51b37bd8800ea7f5977c609467"),
}


def m100_bytes(month):
    """Size of the archive of a month as printed, in bytes (rounded)."""
    x, unit = M100_MONTHS[month][1].split()
    return float(x) * {"MB": 1e6, "GB": 1e9}[unit]


def m100_url(month):
    return zenodo_url(M100_MONTHS[month][0], f"{month}.tar")


def _tar_headers(src, size, deadline, small=1 << 20, near=1 << 22, far=1 << 16):
    """Walk the headers of an uncompressed tar through src(first_byte, n_bytes). After a small member the next
    piece is large, so that runs of small files cost one request; after a large member it is short."""
    pos, buf, at, last, over = 0, b"", 0, 0, {}

    def peek(a, n):
        nonlocal buf, at
        if not (at <= a and a + n <= at + len(buf)):
            buf, at = src(a, max(n, near if last < small else far)), a
        return buf[a - at:a - at + n]

    while pos + 512 <= size:
        if deadline and time.time() > deadline:
            yield None
            return
        h = peek(pos, 512)
        if h.count(0) == len(h):
            return                                              # end of archive
        t = tarfile.TarInfo.frombuf(h, "utf-8", "surrogateescape")
        n = int(over.get("size", t.size)) if t.type not in (b"x", b"g", b"L", b"K") else t.size
        data = pos + 512
        if t.type == b"x":                                      # long names and sizes of the pax format
            raw = peek(data, t.size)
            while raw:
                k = int(raw.split(b" ", 1)[0])
                key, val = raw[:k].split(b" ", 1)[1].rstrip(b"\n").split(b"=", 1)
                over[key.decode()] = val.decode("utf-8", "replace")
                raw = raw[k:]
        elif t.type == b"L":
            over["path"] = peek(data, t.size).rstrip(b"\0").decode("utf-8", "replace")
        elif t.type not in (b"g", b"K"):
            if t.type in (b"0", b"\0", b"7"):
                yield over.get("path", t.name), data, n
                last = n
            over = {}
        pos = data + (n + 511) // 512 * 512


def tar_index(fileobj, deadline=None):
    """Members of an uncompressed tar: name, first_byte, n_bytes, plugin, metric. Reads headers only, so it
    also works on a RangeReader without fetching the archive. Stops at the deadline (complete=False)."""
    if hasattr(fileobj, "read_range"):
        src, size = fileobj.read_range, fileobj.size
    else:
        size = fileobj.seek(0, 2)

        def src(a, n):
            fileobj.seek(a)
            return fileobj.read(n)
    rows, complete = [], True
    for m in _tar_headers(src, size, deadline):
        if m is None:
            complete = False
            break
        p = dict(re.findall(r"(year_month|plugin|metric)=([^/]+)", m[0]))
        rows.append((*m, p.get("plugin", ""), p.get("metric", "")))
    d = pd.DataFrame(rows, columns=["name", "first_byte", "n_bytes", "plugin", "metric"])
    d.attrs["complete"] = complete
    return d


def plugin_table(index):
    g = index.groupby("plugin").agg(metrics=("metric", "nunique"), files=("name", "size"), bytes=("n_bytes", "sum"))
    g["MB"] = (g["bytes"] / 1e6).round(1)
    return g.reset_index()


def tar_member(fileobj, row):
    """Bytes of one member given its row of tar_index."""
    if hasattr(fileobj, "read_range"):
        return fileobj.read_big(int(row.first_byte), int(row.n_bytes))     # large member: eight ranges side by side
    fileobj.seek(int(row.first_byte))
    return fileobj.read(int(row.n_bytes))


def m100_rack(node):
    """Rack 0..48 of a compute node 0..979: twenty nodes per rack, one per chassis (node 240 is in rack 12)."""
    return pd.to_numeric(pd.Series(node), errors="coerce").to_numpy(dtype="float64", na_value=np.nan) // 20


def rack_minutes(df, step=60.0, value="value", time_col="timestamp", node="node"):
    """Mean of a node metric per rack and minute: table with index time (Unix s) and one column per rack."""
    t = np.floor(epoch_seconds(df[time_col]) / step) * step
    d = pd.DataFrame({"t": t, "rack": m100_rack(df[node]),
                      "v": pd.to_numeric(df[value], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)})
    d = d[np.isfinite(d.rack) & (d.rack >= 0) & (d.rack < 49) & np.isfinite(d.v)]
    g = d.groupby(["t", "rack"], sort=True).v.mean().unstack("rack")
    g.columns = [int(c) for c in g.columns]
    return g


def rack_minutes_stream(data, step=60.0, batch=2_000_000):
    """rack_minutes for large parquet files (one or several, each as bytes or path) in small batches, so that a
    month of 980 nodes every 20 s fits into little memory. Returns the table and a few facts about the data."""
    parts, info = [], {"rows": 0, "nodes": set(), "columns": None, "step_s": None, "head": None}

    def add(d):
        if info["columns"] is None:
            info["columns"] = {k: str(v) for k, v in d.dtypes.items()}
            info["head"] = d.head(3).astype(str)
        info["rows"] += len(d)
        code, names = pd.factorize(d["node"])
        info["nodes"] |= set(map(str, names))
        if info["step_s"] is None:
            one = np.sort(epoch_seconds(d["timestamp"][code == 0]))
            if len(one) > 5:
                info["step_s"] = float(np.median(np.diff(one)))
        t = np.floor(epoch_seconds(d["timestamp"]) / step) * step
        r = np.append(m100_rack(np.asarray(names, dtype=object).astype(str)), np.nan)[code]
        v = pd.to_numeric(d["value"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        ok = np.isfinite(r) & (r >= 0) & (r < 49) & np.isfinite(v)
        parts.append(pd.DataFrame({"t": t[ok], "rack": r[ok].astype(int), "v": v[ok]}).groupby(["t", "rack"]).v.agg(["sum", "size"]))

    for one in [data] if isinstance(data, (bytes, bytearray, str)) else data:
        try:
            import pyarrow.parquet as pq
            f = pq.ParquetFile(io.BytesIO(one) if isinstance(one, (bytes, bytearray)) else one, read_dictionary=["node"])     # node numbers as codes: ten times faster
            cols = [c for c in f.schema_arrow.names if c in ("timestamp", "value", "node")]
            for b in f.iter_batches(batch_size=batch, columns=cols):
                add(b.to_pandas())
        except ImportError:
            add(read_parquet(one)[["timestamp", "value", "node"]])
    g = pd.concat(parts).groupby(level=[0, 1]).sum()
    info["nodes"] = len(info["nodes"])
    return (g["sum"] / g["size"]).unstack("rack"), info


def nodes_of(x):
    """Node numbers of a job row: the field may be a list, an array or text such as '[12, 13]'."""
    if isinstance(x, (list, tuple, set, np.ndarray)):
        x = " ".join(map(str, x))
    return sorted({int(k) for k in re.findall(r"\d+", str(x))})


# ---------------------------------------------------------------------------------------------
# 6. Text logs with rack positions
# ---------------------------------------------------------------------------------------------
_BGL_LOC = re.compile(r"^R([0-9A-F]{2})(?:-M([01]))?(?:-(N[0-9A-F]|L\d|S|I))?")


def bg_location(loc):
    """Blue Gene location code: 'R02-M1-N0-C:J12-U11' -> rack '02', row 0, column 2, midplane 1."""
    m = _BGL_LOC.match(str(loc))
    if not m:
        return {"rack": None, "row": None, "col": None, "midplane": None}
    return {"rack": m[1], "row": int(m[1][0], 16), "col": int(m[1][1], 16),
            "midplane": int(m[2]) if m[2] else None}


def read_bgl(src, alerts_only=True, max_lines=None):
    """BGL.log of Loghub (Blue Gene/L, 2005): tag ('-' means no alert), t, node, rack, level, message."""
    rows = []
    f = io.TextIOWrapper(src, encoding="utf-8", errors="replace") if not isinstance(src, str) else \
        open(src, encoding="utf-8", errors="replace")
    with f:
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break
            if alerts_only and line.startswith("- "):
                continue
            p = line.rstrip("\n").split(" ", 9)
            if len(p) < 9:
                continue
            m = re.match(r"(\d{4})-(\d\d)-(\d\d)-(\d\d)\.(\d\d)\.(\d\d)\.(\d+)", p[4])
            frac = float("0." + m[7]) if m else 0.0
            rows.append((p[0], float(p[1]) + frac, p[3], p[6], p[7], p[8], p[9] if len(p) > 9 else ""))
    d = pd.DataFrame(rows, columns=["tag", "t", "node", "type", "component", "level", "message"])
    if len(d):
        u = {n: bg_location(n) for n in d.node.unique()}
        for k in ("rack", "row", "col", "midplane"):
            d[k] = d.node.map(lambda n: u[n][k])
    return d


def read_alcf_ras(src, severities=("FATAL", "WARN"), chunk=200000, columns=None):
    """RAS_EVENT CSV of ALCF Mira (Blue Gene/Q), filtered by severity while reading; adds t and rack.
    columns: only these (names in capitals; SEVERITY, EVENT_TIME and LOCATION are needed)."""
    parts = []
    for c in pd.read_csv(src, chunksize=chunk, dtype=str, low_memory=False, usecols=columns and (lambda x: x.strip().upper() in columns)):
        c.columns = [x.strip().upper() for x in c.columns]
        c = c[c["SEVERITY"].str.strip().isin(severities)]
        if len(c):
            parts.append(c)
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    d["t"] = epoch_seconds(pd.to_datetime(d["EVENT_TIME"], utc=True, errors="coerce"))
    u = {n: bg_location(n) for n in d["LOCATION"].dropna().unique()}
    for k in ("rack", "row", "col", "midplane"):
        d[k] = d["LOCATION"].map(lambda n: u.get(n, {}).get(k))
    return d


def pack(df):
    """A table as gzip+base64 CSV text, for the result JSON of a notebook."""
    import base64
    return base64.b64encode(gzip.compress(df.to_csv(index=False).encode(), mtime=0)).decode()


def unpack(text):
    import base64
    return pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(text))))

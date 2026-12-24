"""Ranked services from the raw recording: BARO, N-Sigma and CIE as their papers define them, but anchored at the question.
Nobody tells them when the fault began: the quiet part ends `span` seconds before the question, the disturbed part runs from there
to the moment of reading. This file needs nothing but numpy and pandas. As rivals/rawscores.py; new: `unit` names the service of a series, for services with
several pods or disks (largest value counts), `skip` leaves kinds of signals out."""
from __future__ import annotations
import numpy as np
import pandas as pd

SPANS = (60, 120, 300)
METHODS = ("BARO", "N-Sigma", "CIE")
INTERNAL = ("cpu", "mem", "diskio", "disk", "socket", "net")


def service_scores(d: pd.DataFrame, split: int, end: int, before: int = 600, unit=lambda name: name, skip=()) -> dict[str, dict[str, float]]:
    """d: one row per second, column `time`; returns method -> service -> score. Metrics as in the package RCAEval: latency-50 is dropped,
    gaps are filled forward, metrics that never change before or after are dropped."""
    d = d[(d["time"] >= split - before) & (d["time"] <= end)]
    a, b = d["time"].to_numpy() < split, d["time"].to_numpy() >= split
    out: dict[str, dict[str, float]] = {m: {} for m in METHODS}
    inner: dict[str, float] = {}
    outer: dict[str, float] = {}
    if a.sum() < 30 or b.sum() < 2:
        return out
    for c in d.columns:
        if c == "time" or "_" not in c or c.endswith("_latency-50"):
            continue
        svc, kind = c.rsplit("_", 1)
        svc = unit(svc)
        if kind in skip:
            continue
        x = pd.to_numeric(d[c], errors="coerce").to_numpy(dtype=float)
        x = np.where(np.isfinite(x), x, np.nan)
        x = pd.Series(x).ffill().fillna(0.0).to_numpy()
        u, v = x[a], x[b]
        if not ((u == u[0]).all() or (v == v[0]).all()):         # their drop_constant on each part
            q1, med, q3 = np.quantile(u, [0.25, 0.5, 0.75])
            iqr, sd = q3 - q1, u.std()
            out["BARO"][svc] = max(out["BARO"].get(svc, -np.inf), (v.max() - med) / (iqr if iqr > 0 else 1.0))
            out["N-Sigma"][svc] = max(out["N-Sigma"].get(svc, -np.inf), (v.max() - u.mean()) / (sd if sd > 0 else 1.0))
        sd = u.std()                                              # CIE uses all metrics; a zero scale counts as one
        s = abs(v.max() - u.mean()) / (sd if sd > 0 else 1.0)
        part = inner if kind in INTERNAL else outer
        part[svc] = max(part.get(svc, 0.0), s)
        outer.setdefault(svc, 0.0); inner.setdefault(svc, 0.0)
    for svc in outer:
        t = inner[svc] + outer[svc]
        out["CIE"][svc] = t - np.log1p(t)
    return out

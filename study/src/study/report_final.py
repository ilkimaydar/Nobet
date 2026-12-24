"""Verdicts of the plan of the last test from the files of run_final.py.  python3 report_final.py OUT_FOLDER[,OUT_FOLDER] [--main net26 --others rca100,sock23]   (parts that were run apart)"""
from __future__ import annotations
import argparse
import json
import os
import numpy as np
from scipy.stats import binomtest

A, DRAWS = 1, 2000                                                                           # place of alpha 0.10 among the alphas
OWN, OWN18, LDF, EQUAL, ELSE, ASK, FUSION = "own points", "own points, 18 facts", "rule: largest deviation first", "equal points", "points from elsewhere", "rule: asking source first", "ranker: fusion, 300 s, value"


def load(folders: str, name: str) -> dict:
    """The parts of one system from one or more folders; what stands in both must be equal."""
    d: dict = {}
    for f in folders.split(","):
        if os.path.exists(f"{f}/{name}.npz"):
            z = np.load(f"{f}/{name}.npz", allow_pickle=False)
            for k in z.files:
                if k in d and not np.array_equal(d[k], z[k]):
                    raise ValueError(f"{name}: {k} differs between the folders")
                d[k] = z[k]
    d["at"] = {m: i for i, m in enumerate(d["methods"].tolist())}
    return d


def kind_lines(d: dict, method: str, first: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Sum of lines per kind, over its first page or over all its pages; and the kinds."""
    m = d["first"] if first else np.ones(len(d["first"]), bool)
    return np.bincount(d["kind"][m], weights=d["kind_lines"][m, d["at"][method], A].astype(float), minlength=len(d["kinds"])), d["kind"][m]


def ratio(systems: list[dict], a: str, b: str, first: bool = True) -> dict:
    """Geometric mean over the systems of (lines of a) / (lines of b); 2,000 draws of kinds within every system."""
    value, draws = 0.0, np.zeros(DRAWS)
    for d in systems:
        x, y = kind_lines(d, a, first)[0], kind_lines(d, b, first)[0]
        r = np.random.default_rng(0).integers(0, len(x), (DRAWS, len(x)))
        value += np.log(x.sum() / y.sum()) / len(systems)
        draws += np.log(x[r].sum(1) / y[r].sum(1)) / len(systems)
    lo, hi = np.exp(np.quantile(draws, [0.025, 0.975]))
    return dict(value=float(np.exp(value)), low=float(lo), high=float(hi), each=[round(float(kind_lines(d, a, first)[0].sum() / kind_lines(d, b, first)[0].sum()), 4) for d in systems])


def caught(systems: list[dict], what: str, new: bool, method: str = OWN) -> dict:
    """new: only first pages of kinds that were never closed before (a second page can come before the first incident is closed; it is not counted)"""
    hit = n = 0
    for d in systems:
        if f"time_caught_{what}" in d:
            m = (d["time_more"][:, 2] == 0) & d["first"][d["time_at"][:, 0]] if new else np.ones(len(d["time_more"]), bool)
            hit, n = hit + int(d[f"time_caught_{what}"][m, d["at"][method], A].sum()), n + int(m.sum())
    return dict(caught=hit, of=n, share=hit / max(n, 1), p_below=float(binomtest(hit, n, 0.90, alternative="less").pvalue) if n else 1.0)


def curve(d: dict, size: int, a: str, b: str) -> dict:
    """Random histories with this many closed kinds: ratio of the mean lines. Interval: 2,000 draws of kinds, the same draw in all histories."""
    m = np.flatnonzero(d["curve_at"][:, 0] == size) if "curve_at" in d else []
    if not len(m):
        return dict(histories=0)
    page, x, y = d["curve_page"][m], d["curve_page_lines"][m][:, :, d["at"][a]].astype(float), d["curve_page_lines"][m][:, :, d["at"][b]].astype(float)
    kind, there, n = np.where(page >= 0, d["kind"][page], 0), page >= 0, len(d["kinds"])
    rng, out = np.random.default_rng(0), np.empty(DRAWS)
    mean = lambda w, v: ((w * v).sum(1) / np.maximum(w.sum(1), 1e-9))[w.sum(1) > 0].mean()                                        # noqa: E731
    for i in range(DRAWS):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[kind] * there
        out[i] = mean(w, x) / mean(w, y)
    return dict(value=float(mean(there * 1.0, x) / mean(there * 1.0, y)), low=float(np.quantile(out, 0.025)), high=float(np.quantile(out, 0.975)), histories=len(m), a=float(mean(there * 1.0, x)), b=float(mean(there * 1.0, y)))


def expected(d: dict, least: int = 20) -> dict:
    """Lines that came / length expected from the closed kinds of the same history, own points."""
    if "curve_at" not in d:
        return dict(histories=0)
    at, sizes = d["curve_at"], d["sizes"].tolist()
    m = np.flatnonzero(at[:, 0] >= least)
    x = np.array([d["curve_lines"][i, 0, A] / d["curve_ahead"][i, 0, sizes.index(at[i, 0])] for i in m])
    return dict(histories=len(x), mean=float(np.exp(np.log(x).mean())), low=float(np.quantile(x, 0.05)), high=float(np.quantile(x, 0.95))) if len(x) else dict(histories=0)


def left(d: dict) -> dict:
    if "left_at" not in d:
        return {}
    at = d["left_at"]
    j = {w: at[:, 1] == w for w in ("service", "service control", "type", "type control")}
    out = {}
    for w in ("service", "type"):
        if not j[w].any():
            continue
        a, b = d["left_lines"][j[w], 0, A].astype(float), d["left_lines"][j[f"{w} control"], 0, A].astype(float)
        out[w] = dict(ratio=float(a.mean() / b.mean()), caught=float(d["left_caught"][j[w], 0, A].mean()), caught_control=float(d["left_caught"][j[f"{w} control"], 0, A].mean()), pages=int(j[w].sum()))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder"), p.add_argument("--main", default="net26"), p.add_argument("--others", default="rca100,sock23"), p.add_argument("--out", default="")
    a = p.parse_args()
    names = [x for x in (a.main, *a.others.split(",")) if x and any(os.path.exists(f"{f}/{x}.npz") for f in a.folder.split(","))]       # a system with fewer than ten speaking kinds has no file
    three = [load(a.folder, x) for x in names]
    d = three[0] if names[0] == a.main else None                                               # None: the main system is too small, what needs it cannot be read
    few = d is None or int(d["first"].sum()) < 30
    out = {"systems": {n: dict(zip(("incidents", "asked", "spoke"), map(int, x["counts"])), kinds=len(x["kinds"]), lines_on_a_page=float(x["lines"].mean()), own=float(x["kind_lines"][x["first"], 0, A].mean()), part_read=float(x["kind_lines"][x["first"], 0, A].sum() / x["lines"][x["first"]].sum()),
                            missed_first=float(1 - x["kind_caught"][x["first"], 0, A].mean()), caught_all_pages=float(x["kind_caught"][:, 0, A].mean())) for n, x in zip(names, three)}}
    r = ratio(three if few else [d], OWN, LDF)
    out["P"] = r | dict(read_on=names if few else [a.main], holds=r["high"] < 1)
    c = caught(three, "A", True)
    out["G1"] = c | dict(holds=c["p_below"] >= 0.05 if c["of"] else None)
    b, u = caught(three, "B", False), caught(three, "both", False)
    out["G2"] = dict(list_B=b, both=u, both_new=caught(three, "both", True), holds=b["p_below"] >= 0.05 and u["share"] >= 0.90 if b["of"] else None)
    r = ratio(three, OWN, LDF)
    out["G3"] = r | dict(holds=r["value"] <= 0.85 and sum(x < 1 for x in r["each"]) >= min(2, len(three)))
    for g, m, most in (("G4", EQUAL, 1.0), ("G5", ELSE, 1.0), ("G6", FUSION, 0.90)):
        r = ratio(three, OWN, m)
        out[g] = r | dict(against=m, holds=r["value"] <= most and r["high"] < 1)
    r = ratio(three, OWN, OWN18)
    out["G7"] = r | dict(holds=r["value"] < 1)
    r = curve(d, 9, OWN, LDF) if d else dict(histories=0)
    out["G8"] = r | dict(holds=r["high"] < 1 if r["histories"] else None)
    e = expected(d) if d else dict(histories=0)
    out["G9"] = e | dict(holds=0.90 <= e["mean"] <= 1.10 and e["low"] >= 0.70 and e["high"] <= 1.45 if e["histories"] else None)
    e = left(d) if d else {}
    out["G10"] = e | dict(holds=e["service"]["ratio"] <= 1.15 and e["service"]["caught"] >= 0.85 if "service" in e else None)
    r = ratio([d], OWN, ASK) if d else {}
    out["G11"] = r | dict(holds=r["value"] < 1 if r else None)
    rules = [m for m in three[0]["methods"].tolist() if m.startswith("rule")]
    best = [min(rules, key=lambda m: kind_lines(x, m)[0].sum()) for x in three]
    v = [kind_lines(x, OWN)[0].sum() / kind_lines(x, m)[0].sum() for x, m in zip(three, best)]
    out["G13"] = dict(value=float(np.exp(np.mean(np.log(v)))), each=[round(float(x), 4) for x in v], rules=best, holds=float(np.exp(np.mean(np.log(v)))) < 1)
    ranked = [m for m in three[0]["methods"].tolist() if m.startswith("ranker")]
    out["rankers"] = {m: ratio(three, OWN, m) for m in ranked}
    out["main table"] = {n: {m: [round(float(x["kind_lines"][x["first"], j, A].mean()), 3), round(float(x["kind_caught"][x["first"], j, A].mean()), 4)] for m, j in x["at"].items()} for n, x in zip(names, three)}
    text = json.dumps(out, indent=1)
    if a.out:
        open(a.out, "w").write(text)
    for k in ("systems", "P", *[f"G{i}" for i in range(1, 14) if i != 12]):
        print(k, json.dumps(out[k])[:900])


if __name__ == "__main__":
    main()

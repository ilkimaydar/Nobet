"""Scores the answers of the reading model (plan F3).   python3 score.py RESULT.json TRUTH.csv OUT.csv"""
import base64
import gzip
import json
import re
import sys
import numpy as np
import pandas as pd

PAIRS = (("reading list", "everything", "F1"), ("reading list", "as many by deviation", "F2"), ("everything", "as many by deviation", ""))


def first_name(text: str, services: list[str]) -> str:
    """The service that the answer names first; '' if none. Longer names win over names that they contain."""
    low = str(text).lower()
    found = [(m.start(), -len(s), s) for s in services for m in re.finditer(r"(?<![\w-])" + re.escape(s.lower()) + r"(?![\w-])", low)]
    return min(found)[2] if found else ""


def limits(v: np.ndarray, kind: np.ndarray, draws: int = 2000) -> tuple[float, float]:
    ids, inv = np.unique(kind, return_inverse=True)
    w = np.random.default_rng(0).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws)[:, inv]
    d = (w @ v) / w.sum(1)
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def main() -> None:
    r = json.load(open(sys.argv[1]))
    r = r.get("result", r)
    if r.get("encoding") == "gzip+base64":
        r = json.loads(gzip.decompress(base64.b64decode(r["data"])))
    T = pd.read_csv(sys.argv[2], keep_default_na=False)
    T = T[T.id.isin(r["answers"])].copy()
    T["said"] = [first_name(r["answers"][i], n.split("|")) for i, n in zip(T.id, T.names)]
    T["right"] = [float(s in a.split("|")) for s, a in zip(T.said, T.answer)]
    T["page"], T["kind_id"] = T.system + " " + T.question.astype(str), T.system + " " + T.kind.astype(str)
    T.drop(columns=["names"]).to_csv(sys.argv[3], index=False)
    print(r.get("model"), r.get("blocks_done"), "of", r.get("blocks"), "pages;", round((T.said == "").mean(), 3), "of the answers name no service")
    full = {}
    for system in ("all", *sorted(T.system.unique())):
        x = T if system == "all" else T[T.system == system]
        t = x.groupby("condition").agg(pages=("id", "size"), services=("services", "mean"), log_characters=("log", "mean"), holds_cause=("holds_cause", "mean"), right=("right", "mean"))
        if system == "all":
            t["low"], t["high"] = zip(*[limits(g.right.to_numpy(), g.kind_id.to_numpy()) for _, g in x.groupby("condition")])
        print(f"\n{system}\n{t.round(3).to_string()}")
        p = x.pivot(index="page", columns="condition", values="right")
        k = x.drop_duplicates("page").set_index("page").kind_id.reindex(p.index).to_numpy()
        for a, b, name in PAIRS if system == "all" else PAIRS[:2]:
            d = p[a] - p[b]
            lo, hi = limits(d.dropna().to_numpy(), k[d.notna()])
            full[system, a, b] = (float(d.mean()), lo, hi)
            print(f"  {a} minus {b}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], {int(d.notna().sum())} pages {name}")
    m, lo, _ = full["all", "reading list", "everything"]
    m2, lo2, _ = full["all", "reading list", "as many by deviation"]
    size = T.groupby("condition").log.mean()
    print("\nF1 not worse than everything (low end above -0.10):", "HOLDS" if lo > -0.10 else "FAILS", "| F2 better than as many by deviation (0.10 or more, low end above 0):", "HOLDS" if m2 >= 0.10 and lo2 > 0 else "FAILS",
          "| F3 alarm text at most 0.35 of everything:", "HOLDS" if size["reading list"] <= 0.35 * size["everything"] else "FAILS")


if __name__ == "__main__":
    main()

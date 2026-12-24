"""Tables from the files of run_final.py.  python3 read_final.py OUT_FOLDER[,OUT_FOLDER] CSV_FOLDER"""
from __future__ import annotations
import glob
import os
import sys
import numpy as np
import pandas as pd
import report_final as R

A = R.A
SHOW = [R.OWN, R.OWN18, R.EQUAL, R.ELSE, R.LDF, R.ASK, "ranker: BARO, 300 s, value", "ranker: N-Sigma, 300 s, value", "ranker: CIE, 300 s, value", R.FUSION]


def groups(d: dict[str, dict]) -> dict[str, list[str]]:
    dev = [k for k in d if k.split("_")[0] in ("re1", "re2", "re3", "inesc", "ops")]
    five, last = [k for k in ("a25", "bank", "isp", "market1", "market2") if k in d], [k for k in ("net26", "rca100", "sock23") if k in d]
    return {g: v for g, v in (("development", dev), ("plan E", five), ("plan G", last), ("all", list(d))) if v}


def main() -> None:
    d = {}
    for f in sorted({os.path.basename(f) for folder in sys.argv[1].split(",") for f in glob.glob(f"{folder}/*.npz")}):
        d[f[:-4]] = R.load(sys.argv[1], f[:-4])
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rows = []
    for k, x in d.items():
        f = x["first"]
        for m, j in x["at"].items():
            L, C = x["kind_lines"][:, j, A].astype(float), x["kind_caught"][:, j, A]
            r = R.ratio([x], R.OWN, m)
            rows.append(dict(system=k, method=m, kinds=int(f.sum()), pages=len(L), offered=x["lines"][f].mean(), lines_first=L[f].mean(), caught_first=C[f].mean(), lines_all=L.mean(), caught_all=C.mean(), own_over_this=r["value"], low=r["low"], high=r["high"], own_over_this_all_pages=R.ratio([x], R.OWN, m, False)["value"]))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(f"{out}/main.csv", index=False)
    print("Own points divided by the other method, first pages\n", T[T.method.isin(SHOW)].pivot(index="system", columns="method", values="own_over_this")[SHOW[1:]].round(3).to_string())
    print("\nLines on first pages\n", T[T.method.isin(SHOW)].pivot(index="system", columns="method", values="lines_first")[SHOW].round(2).assign(offered=T.groupby("system").offered.first().round(1), kinds=T.groupby("system").kinds.first()).to_string())
    rows = []
    for g, names in groups(d).items():
        for m in d[names[0]]["at"]:
            r, a = R.ratio([d[k] for k in names], R.OWN, m), R.ratio([d[k] for k in names], R.OWN, m, False)
            rows.append(dict(group=g, systems=len(names), method=m, own_over_this=r["value"], low=r["low"], high=r["high"], all_pages=a["value"], below_1=sum(v < 1 for v in r["each"])))
    G = pd.DataFrame(rows)
    G.round(4).to_csv(f"{out}/groups.csv", index=False)
    print("\nGeometric means over systems\n", G[G.method.isin(SHOW)].round(3).to_string(index=False))
    rows = []
    for k, x in d.items():
        if "time_at" in x:
            new = (x["time_more"][:, 2] == 0) & x["first"][x["time_at"][:, 0]]
            for m, j in x["at"].items():
                rows.append(dict(system=k, method=m, pages=len(new), new=int(new.sum()), **{f"{w}_{n}": float(v) for w in ("A", "B", "both") for n, v in (("lines", x[f"time_lines_{w}"][:, j, A].mean()), ("caught", x[f"time_caught_{w}"][:, j, A].sum()), ("caught_new", x[f"time_caught_{w}"][new, j, A].sum()))}))
    if rows:
        t = pd.DataFrame(rows)
        t.round(4).to_csv(f"{out}/time.csv", index=False)
        print("\nOrder of time, own points\n", t[t.method == R.OWN].drop(columns="method").round(2).to_string(index=False))
        for g, names in groups({k: d[k] for k in d if "time_at" in d[k]}).items():
            y = t[(t.method == R.OWN) & t.system.isin(names)].drop(columns=["system", "method"])
            s = y[[c for c in y if "lines" not in c]].sum().astype(int)
            print(g, dict(s), "| shares A new", round(s.A_caught_new / s.new, 4), "B all", round(s.B_caught / s.pages, 4), "both", round(s.both_caught / s.pages, 4), "both new", round(s.both_caught_new / s.new, 4))
    rows = []
    for k, x in d.items():
        if "curve_at" in x:
            at, sizes = x["curve_at"], x["sizes"].tolist()
            for K in np.unique(at[:, 0]):
                r = np.flatnonzero(at[:, 0] == K)
                for m, j in x["at"].items():
                    i, none = 0 if j == 0 else j - 1, np.full(len(r), np.nan)                 # the forecast is made for own points with 27 facts and for the fixed methods
                    came, told, hid = x["curve_lines"][r, j, A], none if m == R.OWN18 else x["curve_ahead"][r, i, sizes.index(K)], none if m == R.OWN18 else x["curve_hidden"][r, i]
                    q = np.log(np.maximum(came, 0.01) / told)
                    rows.append(dict(system=k, kinds=int(K), method=m, histories=len(r), lines=came.mean(), caught=x["curve_caught"][r, j, A].mean(), offered=x["curve_offered"][r].mean(), expected=told.mean(), came_over_expected=np.exp(q.mean()), low=np.exp(np.quantile(q, 0.05)), high=np.exp(np.quantile(q, 0.95)), hidden=hid.mean()))
    if rows:
        c = pd.DataFrame(rows)
        c.round(4).to_csv(f"{out}/curve.csv", index=False)
        print("\nRandom histories: lines of own points / largest deviation first\n", (c[c.method == R.OWN].pivot(index="system", columns="kinds", values="lines") / c[c.method == R.LDF].pivot(index="system", columns="kinds", values="lines")).round(2).to_string())
        print("\nCame / expected, own points\n", c[c.method == R.OWN].pivot(index="system", columns="kinds", values="came_over_expected").round(2).to_string())
    rows = []
    for k, x in d.items():
        if "left_at" in x:
            for w, r in R.left(x).items():
                rows.append(dict(system=k, left_out=w, **r))
        if "noise_at" in x:
            i, j = x["noise_at"][:, 0], x["at"][R.OWN]
            rows.append(dict(system=k, left_out="wrong causes (a tenth)", ratio=x["noise_lines"][:, j, A].mean() / x["kind_lines"][i, j, A].mean(), caught=x["noise_caught"][:, j, A].mean(), caught_control=x["kind_caught"][i, j, A].mean(), pages=len(i)))
    if rows:
        L = pd.DataFrame(rows)
        L.round(4).to_csv(f"{out}/left.csv", index=False)
        print("\nLeft out and wrong causes\n", L.round(3).to_string(index=False))
    if all("kind_seconds" in x for x in d.values()):
        print("\nProcessor seconds for the list of one page, learning included\n", pd.DataFrame({k: dict(units=int(x["first"].sum()) - 1, median=np.median(x["kind_seconds"]), p95=np.quantile(x["kind_seconds"], 0.95)) for k, x in d.items()}).T.round(3).to_string())


if __name__ == "__main__":
    main()

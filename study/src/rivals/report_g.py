"""Learned rivals against the own points of the plan of the last test: my rows (rivals_g.py) joined with the design step's rows (run_final.py) by the incident's name.
python3 report_g.py LEAD_FOLDER MINE.csv.xz[,MORE] OUT_FOLDER [net26,rca100,sock23]
First page of every kind, promise 0.90. Ratio = sum of lines of the rival / sum of lines of the own points on the same pages; interval: 2,000 draws of kinds with
replacement, 2.5 and 97.5 percent; over the systems the geometric mean, every system one, with one draw per system. G12: ratio of the named rival at least 0.95."""
import json, os, sys
import numpy as np, pandas as pd
NAMED, OWN = "logistic regression | 27", "own points"
KNOWS = "(knows who failed)"


def lead(folder: str, name: str) -> pd.DataFrame:
    for f in folder.split(","):
        p = f"{f}/{name}.npz"
        if os.path.exists(p) and "kind_lines" in np.load(p).files: break
    z = np.load(p); a = int(np.flatnonzero(np.isclose(z["alphas"], 0.10))[0]); at = z["kind_at"][:, 0]; out = []
    for j, m in enumerate(z["methods"]): out.append(pd.DataFrame(dict(method=str(m), case=z["case"][at].astype(str), kind=z["kind"][at], first=z["first"][at], lines=z["kind_lines"][:, j, a].astype(float), caught=z["kind_caught"][:, j, a])))
    d = pd.concat(out); return d[d["first"]]


def exact(k: int, n: int) -> tuple[float, float]:
    from scipy.stats import beta
    return (0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))), (1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)))


def main() -> None:
    mine = pd.concat([pd.read_csv(f) for f in sys.argv[2].split(",")], ignore_index=True).drop_duplicates(["system", "case", "method"]); mine = mine[mine.method != "equal points"]; systems = sys.argv[4].split(",") if len(sys.argv) > 4 else ["net26", "rca100", "sock23"]; rows, draws, N = [], {}, {}
    for i, s in enumerate(systems):
        m = mine[(mine.system == s) & mine["first"]]
        if not len(m): print(s, "no rows of the rivals"); continue
        h = lead(sys.argv[1], s); ref = h[h.method == OWN].set_index("case"); both = pd.concat([m[["method", "case", "lines", "caught", "offered"]], h[["method", "case", "lines", "caught"]]])
        for name, x in both.groupby("method"):
            x = x.set_index("case"); c = x.index.intersection(ref.index)
            if name in m.method.unique(): assert len(c) == len(x), (s, name, "pages that the study does not have", len(x) - len(c))
            elif not set(m.case).issubset(set(x.index)): continue
            else: c = pd.Index(sorted(set(m.case)))
            A, B = x.lines[c].to_numpy(float), ref.lines[c].to_numpy(float); pick = np.random.default_rng([12, i]).integers(0, len(c), (2000, len(c))); r = A[pick].sum(1) / B[pick].sum(1); k = int(x.caught[c].sum()); lo, hi = exact(k, len(c)); draws[s, name] = np.log(np.maximum(r, 1e-9))
            rows.append(dict(system=s, method=name, pages=len(c), lines=A.mean(), own=B.mean(), ratio=A.sum() / B.sum(), low=np.quantile(r, .025), high=np.quantile(r, .975), caught=k, caught_share=k / len(c), caught_low=lo, caught_high=hi))
    d = pd.DataFrame(rows); os.makedirs(sys.argv[3], exist_ok=True); d.round(5).to_csv(f"{sys.argv[3]}/rivals_g_by_system.csv", index=False); done = list(dict.fromkeys(d.system)); out = []
    for name in d.method.unique():
        x = d[d.method == name]
        if len(x) < len(done): continue
        v = np.exp(np.mean([draws[s, name] for s in done], 0)); out.append(dict(method=name, ratio=float(np.exp(np.log(x.ratio).mean())), low=float(np.quantile(v, .025)), high=float(np.quantile(v, .975)), shorter=int((x.ratio < 1).sum()), systems=len(x), caught=int(x.caught.sum()), pages=int(x.pages.sum())))
    t = pd.DataFrame(out).sort_values("ratio"); t.round(5).to_csv(f"{sys.argv[3]}/rivals_g_together.csv", index=False); pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    learned = [m for m in mine.method.unique() if m in set(t.method) and not m.startswith("points |") and m != "equal points" and KNOWS not in m]; print(t.round(3).to_string(index=False)); p = d.pivot(index="method", columns="system", values="lines"); print("\nlines per page, first page of every kind\n" + p.loc[t.method].round(2).to_string())
    if NAMED in set(t.method): x = t.set_index("method").loc[NAMED]; N |= dict(G12=dict(rival=NAMED, ratio=x.ratio, low=x.low, high=x.high, holds=bool(x.ratio >= 0.95), systems=done))
    if learned: b = t[t.method.isin(learned)].iloc[0]; N |= {"G-R2": dict(rival=b.method, ratio=b.ratio, low=b.low, high=b.high, of=len(learned))}
    k = t[t.method.str.contains(KNOWS, regex=False)]
    if len(k): N |= {"G-R3": {r.method: [round(r.ratio, 4), round(r.low, 4), round(r.high, 4)] for r in k.itertuples()}}
    json.dump(N, open(f"{sys.argv[3]}/rivals_g_numbers.json", "w"), indent=1, default=float); print(json.dumps(N, indent=1, default=float))


if __name__ == "__main__":
    main()

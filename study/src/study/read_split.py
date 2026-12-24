"""Reads the rows of split_rival.py as PLAN_R1.md says.   python3 read_split.py OUT_FOLDER     writes split_systems.csv, split_groups.csv, split_growing.csv and split.json into the same folder"""
from __future__ import annotations
import csv
import json
import sys
import numpy as np
import pandas as pd
DRAWS = 2000
gm = lambda v: float(np.exp(np.mean(np.log(v))))                                              # noqa: E731


def main() -> None:
    o = sys.argv[1]
    A, B = pd.read_csv(f"{o}/rows_all_closed.csv"), pd.read_csv(f"{o}/rows_growing.csv")
    systems = []
    for (g, k, f), x in A.groupby(["group", "key", "form"]):
        x = x.sort_values("kind")
        r = np.random.default_rng(0).integers(0, len(x), (DRAWS, len(x)))
        a, b = x.lines.to_numpy(), x.ours.to_numpy(float)
        q = a[r].sum(1) / b[r].sum(1)
        systems.append(dict(group=g, key=k, form=f, kinds=len(x), for_the_cut=int(x.for_the_cut.iloc[0]), lines=a.mean(), ours=b.mean(), ratio=a.sum() / b.sum(), low=np.quantile(q, .025), high=np.quantile(q, .975), missed=1 - x.caught.mean(), ours_missed=1 - x.ours_caught.mean(), draws=np.log(q)))
    S = pd.DataFrame(systems)
    nine = S[S.form.str.endswith("for the cut")]
    best = nine.loc[nine.groupby("key").lines.idxmin()].assign(form="best size in hindsight")
    S = pd.concat([S, best], ignore_index=True)
    out = []
    for f in ("two halves", "size by rule", "best size in hindsight", "9 for the cut"):
        for g, ks in (("five", ["five"]), ("dev", ["dev"]), ("all", ["five", "dev"])):
            x = S[(S.form == f) & S.group.isin(ks)]
            d = np.exp(np.mean(np.stack(x.draws.tolist()), 0))
            out.append(dict(form=f, group=g, systems=len(x), ratio=gm(x.ratio), low=float(np.quantile(d, .025)), high=float(np.quantile(d, .975)), longer=int((x.ratio > 1 + 1e-9).sum()), missed=float(x.missed.mean()), ours_missed=float(x.ours_missed.mean())))
    G = pd.DataFrame(out)
    C = B.groupby(["key", "form", "closed_kinds"])[["lines", "ours", "nothing_learned", "caught"]].mean().reset_index()
    C["ratio"], C["to_nothing_learned"] = C.lines / C.ours, C.lines / C.nothing_learned
    grow = C.groupby(["form", "closed_kinds"]).agg(systems=("key", "size"), ratio=("ratio", gm), to_nothing_learned=("to_nothing_learned", gm), longer=("ratio", lambda v: int((v > 1 + 1e-9).sum())), missed=("caught", lambda v: float(1 - v.mean()))).reset_index()
    S.drop(columns="draws").round(4).to_csv(f"{o}/split_systems.csv", index=False)
    G.round(4).to_csv(f"{o}/split_groups.csv", index=False)
    grow.round(4).to_csv(f"{o}/split_growing.csv", index=False)
    C.round(4).to_csv(f"{o}/split_growing_systems.csv", index=False)
    x = grow[(grow.form == "size by rule") & (grow.systems >= 5)]
    enough = next((int(n) for n in x.closed_kinds if (x[x.closed_kinds >= n].ratio <= 1.10).all()), None)
    v = G[(G.form == "size by rule") & (G.group == "all")].iloc[0]
    word = "as good" if v.ratio <= 1.05 else "nearly as good" if v.ratio <= 1.25 else "clearly longer"
    json.dump(dict(reading=word, ratio=v.ratio, low=v.low, high=v.high, enough_from=enough, groups=out), open(f"{o}/split.json", "w"), indent=1)
    print(S.drop(columns="draws").pivot(index="key", columns="form", values="ratio").round(2).assign(kinds=S.groupby("key").kinds.first(), ours=S.groupby("key").ours.first().round(1)).to_string())
    print(G.round(3).to_string(index=False)), print(grow.round(3).to_string(index=False))
    print("reading:", word, "| enough from", enough, "closed kinds on (at most 1.10 at every size with five or more systems)")


if __name__ == "__main__":
    main()

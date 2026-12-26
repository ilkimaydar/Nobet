"""The table of the test with a small language model (plan F3): what the three extracts of a page hold, from the prompts themselves (truth.csv), and how often the model was right,
from the scored answers as soon as they exist (output of the design step's score.py, named study_final/agent/scored.csv). Writes results/table_agent.csv and results/agent_numbers.csv.
python3 -B scripts/agent_table.py"""
import csv, os
import pandas as pd
import sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
H = sys.argv[1] if len(sys.argv) > 1 else "."
G = os.path.join(R, "agent")
SCORED = os.environ.get("DC_SCORED", f"{G}/scored.csv")
T = pd.read_csv(f"{G}/truth.csv", keep_default_na=False)
if os.path.exists(SCORED):                                                                            # the run ended at its time limit: only pages with all three answers count
    T = T[T.id.isin(set(pd.read_csv(SCORED, keep_default_na=False).id))]
m = T.groupby("condition").agg(pages=("id", "size"), services=("services", "mean"), holds=("holds_cause", "mean"), log=("log", "mean"))
right = pd.read_csv(SCORED, keep_default_na=False).groupby("condition").right.mean() if os.path.exists(SCORED) else {}
NAME = {"everything": ("all", "Everything near the page"), "reading list": ("list", "Our list"), "as many by deviation": ("few", "As many services, loudest first")}
with open(f"{H}/table_agent.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(("extract", "services", "holds", "right"))
    for c, (_, name) in NAME.items():
        w.writerow((name, round(float(m.services[c]), 3), round(100 * float(m.holds[c]), 2), round(100 * float(right[c]), 2) if c in right else "open"))
src = "results/agent/truth.csv"
N = [("agent.pages", int(m.pages["reading list"]), "int", "pages"), ("agent.services_all", float(m.services["everything"]), ".0f", "services"), ("agent.services_list", float(m.services["reading list"]), ".1f", "services"),
     ("agent.text", float(m.log["reading list"] / m.log["everything"]), "pct0", "fraction"), ("agent.table_holds_list", float(m.holds["reading list"]), "pct0", "fraction"), ("agent.table_holds_few", float(m.holds["as many by deviation"]), "pct0", "fraction")] + [(f"agent.{k}", float(right[c]), "pct0", "fraction") for c, (k, _) in NAME.items() if c in right]
with open(f"{H}/agent_numbers.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(("key", "value", "rounding", "unit", "source"))
    w.writerows((*x, "results/table_agent.csv") for x in N)
if len(right):                                                                                        # differences over the same pages, intervals over kinds, as in the design step's score.py
    import json, sys
    sys.path.insert(0, os.path.join(R, "..", "src", "agent"))
    from score import limits
    s = pd.read_csv(SCORED, keep_default_na=False)
    p = s.pivot(index="page", columns="condition", values="right")
    k = s.drop_duplicates("page").set_index("page").kind_id.reindex(p.index).to_numpy()
    out = {"pages": len(p)}
    for name, b in (("F1", "everything"), ("F2", "as many by deviation")):
        d = p["reading list"] - p[b]
        lo, hi = limits(d.to_numpy(), k)
        out[name] = dict(difference=float(d.mean()), low=lo, high=hi, holds=bool(lo > -0.10) if name == "F1" else bool(d.mean() >= 0.10 and lo > 0))
    out["F3"] = dict(share=float(m.log["reading list"] / m.log["everything"]), holds=bool(m.log["reading list"] <= 0.35 * m.log["everything"]))
    json.dump(out, open(f"{H}/agent_verdicts.json", "w"), indent=1)
    with open(f"{H}/agent_numbers.csv", "a", newline="", encoding="utf-8") as f:
        for name in ("F1", "F2"):
            for c, z in (("", "difference"), ("_low", "low"), ("_high", "high")):
                csv.writer(f).writerow((f"agent.{name}{c}", 100 * out[name][z], "+.0f", "points", "results/agent_verdicts.json"))
    print(out)
print(m.round(3).to_string(), "\nanswers:", dict(right) if len(right) else "not yet")

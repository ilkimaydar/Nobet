"""Part E of plans/PLAN_UPG.md, from the stored result arrays in results/systems only (no method runs again). Writes miss_rates.csv and missed_by_fault.csv to the
output folder. In the public copy of net26.npz, kinds, incidents and times of AIOps 2026 are replaced by numbers; whether a kind was new is therefore read from the
stored array time_more (third column: a page of the same kind had been closed), and the table by type of fault cannot be made for that system.
   python3 -B stored.py"""
import csv, os
import numpy as np
from scipy.stats import binomtest
STUDY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STORED = os.path.join(STUDY, "results", "systems")
OUT = os.path.abspath(os.environ.get("NOBET_OUT", os.path.join(STUDY, "out", "checks_upg")))
os.makedirs(OUT, exist_ok=True)
LASTK = ("net26", "rca100", "sock23")
OURS, LOUD = "own points", "rule: largest deviation first"


def load(k):
    return np.load(f"{STORED}/{k}.npz", allow_pickle=False)


keys = [*LASTK, *sorted(f[:-4] for f in os.listdir(STORED) if f.endswith(".npz") and f[:-4] not in LASTK)]
rates, faults = [], []
for k in keys:
    z = load(k)
    if "time_at" not in z.files:
        continue
    m = z["methods"].tolist()
    at, kind, kinds = z["time_at"].ravel(), z["kind"], z["kinds"]
    new = np.array([bool(z["first"][i]) and not z["time_more"][j, 2] for j, i in enumerate(at)])
    for name, col in (("ours", m.index(OURS)), ("loudest", m.index(LOUD))):
        for a, alpha in enumerate(z["alphas"]):
            new_caught, both_caught = z["time_caught_A"][:, col, a].astype(int), z["time_caught_both"][:, col, a].astype(int)
            rates.append((k, "last" if k in LASTK else "seen", name, float(alpha), int(new.sum()), int((1 - new_caught[new]).sum()), len(at), int((1 - both_caught).sum()),
                          round(float(z["time_lines_A"][new, col, a].mean()), 3) if new.any() else "", round(float(z["time_lines_both"][:, col, a].mean()), 3)))
        a = int(np.flatnonzero(np.isclose(z["alphas"], 0.10))[0])
        for j, i in enumerate(at):
            fault = str(kinds[kind[i]]).split("|")[-1]
            faults.append((k, name, str(kinds[kind[i]]), fault, int(1 - z["time_caught_both"][j, col, a]), int(z["time_lines_both"][j, col, a]), int(z["lines"][i])))


def write(name, head, rows):
    with open(f"{OUT}/{name}.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(head)
        w.writerows(rows)


write("miss_rates", ("system", "group", "method", "alpha", "new_pages", "new_missed", "pages", "both_missed", "new_lines", "both_lines"), rates)
write("missed_by_fault", ("system", "method", "kind", "fault", "missed", "lines", "offered"), faults)
for group in ("last", "seen"):
    for method in ("ours", "loudest"):
        for alpha in (0.05, 0.1, 0.15, 0.2, 0.3):
            r = [x for x in rates if x[1] == group and x[2] == method and abs(x[3] - alpha) < 1e-9]
            n1, m1, n2, m2 = (sum(x[c] for x in r) for c in (4, 5, 6, 7))
            p1, p2 = (binomtest(mm, nn, alpha, alternative="greater").pvalue for mm, nn in ((m1, n1), (m2, n2)))
            print(group, method, alpha, f"new {m1}/{n1} = {m1 / n1:.3f} p={p1:.3f}", f"| all, both lists {m2}/{n2} = {m2 / n2:.3f} p={p2:.3f}", len(r), "systems")

"""Chance of a verdict before the run. No model and no answer: (1) for a true difference and a share of pages on which the two lists give different results; (2) for made-up readers on the 150 pages, whose two numbers
are set in the light of the 69 pages of the old test (a small model, lines in the order of time).          python3 -B forecast.py"""
import csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import prompts as P, score as S
PAGES = json.load(open(os.environ["DC50_PAGES"])); SYSTEM = np.array([p["system"] for p in PAGES])


def ends(d):
    """lower and upper end of the interval for many differences at once (normal form of the bootstrap within systems, which agrees with it to a point)"""
    var = sum((SYSTEM == k).sum() * d[:, SYSTEM == k].var(1) for k in np.unique(SYSTEM)) / 150 ** 2
    return d.mean(1) - 1.96 * np.sqrt(var), d.mean(1) + 1.96 * np.sqrt(var)


rng = np.random.default_rng(7)
print("1. chance that the lower end lies above -5 points (in brackets: above 0), by true difference and share of pages that differ")
for delta in (-0.05, 0.0, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20):
    row = []
    for dis in (0.20, 0.30, 0.40, 0.50):
        if dis < abs(delta): row.append("      -     "); continue
        u = rng.random((4000, 150)); a = (dis + delta) / 2; d = np.where(u < a, 1.0, np.where(u < dis, -1.0, 0.0)); lo, _ = ends(d); row.append(f"{(lo > -0.05).mean():.2f} ({(lo > 0).mean():.2f})")
    print(f"   {100 * delta:+5.0f} points", *row, sep="   ")
R = list(csv.DictReader(open(HERE + "/../../results/agent/scored.csv")))
f = lambda c, k: float(np.mean([float(r[k]) if k != "holds_cause" else r[k] == "True" for r in R if r["condition"] == c]))       # noqa: E731
print("\n2. old test:", {c: dict(lines=round(f(c, "services"), 1), right_if_shown=round(f(c, "right") / f(c, "holds_cause"), 2)) for c in ("everything", "reading list", "as many by deviation")})
print("   a reader who weighs a wrong line r times as much as the cause names the cause with 1 / (1 + (n - 1) r): r was", {c: round((f(c, "holds_cause") / f(c, "right") - 1) / (f(c, "services") - 1), 2) for c in ("everything", "reading list", "as many by deviation")})
n = {c: np.array([len(P.shown(p, S.CODE[c])) for p in PAGES]) for c in "ERLOF"}
on = {c: np.array([bool({p["lines"][j][0] for j in P.shown(p, S.CODE[c])} & set(p["cause"])) for p in PAGES]) for c in "ERLOF"}
top = {c: np.array([p["lines"][P.shown(p, S.CODE[c])[0]][0] in p["cause"] for p in PAGES]) for c in "ERLOF"}
print("\n3. made-up readers: with chance f they name the first line of a list sorted by suspicion or size, else they judge by themselves with r. Right answers in percent, chance that H, S1, S2, S3, S4 hold (one asking | two askings)")
for fo in (0.0, 0.3, 0.6):
    for r in (0.05, 0.15, 0.4):
        got = {}
        for ask in (1, 2):
            v = {}
            for c in "ERLOF":
                q = on[c] / (1 + (n[c] - 1) * r); follow = 0.0 if c == "E" else fo
                pr = follow * top[c] + (1 - follow) * q
                v[c] = (rng.random((3000, ask, 150)) < pr).mean(1)
            g = np.array([S.first_line(PAGES, "ours")]); t = {}
            for k, (a, b, lim, least) in {"H": ("L", "R", -.05, None), "S1": ("L", "E", -.05, None), "S2": ("L", "O", -.10, None), "S3": ("L", "F", 0, .10), "S4": ("L", None, -.05, None)}.items():
                d = v[a] - (v[b] if b else g); lo, _ = ends(d); t[k] = ((lo > lim) & ((d.mean(1) >= least) if least else True)).mean()
            got[ask] = (t, {c: 100 * v[c].mean() for c in v})
        print(f"   f {fo:.1f}, r {r:.2f}:", {c: round(x) for c, x in got[1][1].items()}, " ".join(f"{k} {got[1][0][k]:.2f} | {got[2][0][k]:.2f}  " for k in got[1][0]))

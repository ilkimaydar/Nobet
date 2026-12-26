"""Evaluation of the agent test DC-50, written before any answer existed. It needs no model.          python3 -B score.py ANSWERS_FOLDER OUT_FOLDER
ANSWERS_FOLDER: the unpacked out/ of the job (result.json and <model>_<wave>.jsonl).  Truth: the file of pages that the variable DC50_PAGES names.
A model is right if the name behind its 'Answer:' is the faulty part; no name counts as wrong. Only pages with all five answers count. If the strong model has answered every prompt twice, its value on a page is the
mean of both askings, otherwise the first asking alone. Differences are taken page by page (one page per kind); intervals: 95 percent, 10,000 bootstrap samples of kinds, drawn within each of the three systems."""
from __future__ import annotations
import csv
import json
import os
import re
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts as P

ROOT = os.path.dirname(HERE)
CODE = {"E": "everything", "R": "rule list", "L": "our list", "O": "our order, no cut", "F": "as many loudest"}
SAY = {"E": "Everything near the page", "R": "Loudest-first rule's list", "L": "Our list", "O": "Our order without the cut", "F": "As many as on our list, loudest first"}
NEED, DRAWS, SEED = 100, 10_000, 50                                                               # pages needed for a verdict; bootstrap samples
# number: (first, second, wave, model, lowest end allowed, least difference, words)
TESTS = {"H": ("L", "R", "a", "strong", -0.05, None, "with our list at least as often right as with the rule's list"),
         "S1": ("L", "E", "a", "strong", -0.05, None, "with our list at least as often right as with everything"),
         "S2": ("L", "O", "a", "strong", -0.10, None, "the cut costs at most ten points: our list against our order without the cut"),
         "S3": ("L", "F", "a", "strong", 0.0, 0.10, "the choice counts: our list at least ten points better than as many loudest"),
         "S4": ("L", "first", "a", "strong", -0.05, None, "the model with our list at least as often right as the first line of our order alone"),
         "S5": ("L", "R", "a", "second", -0.05, None, "the main statement for the second model"),
         "S6": ("L", "R", "n", "strong", -0.05, None, "the main statement with neutral names")}


def load_answers(folder: str) -> tuple[dict, dict]:
    s = json.load(open(f"{folder}/result.json"))
    s = s.get("result", s)
    got: dict = {}
    for role in ("strong", "second"):
        name = s.get(role)
        if name:
            for w in "abn":
                f = f"{folder}/{re.sub('[^a-z0-9]+', '_', name)}_{w}.jsonl"
                if os.path.exists(f):
                    for x in open(f, encoding="utf-8"):
                        r = json.loads(x)
                        got.setdefault((role, w), {}).setdefault(r["id"], r)                       # the first answer to a prompt counts
    return s, got


def right(page: dict, r: dict, neutral: bool) -> float:
    say = P.labels(page, neutral)
    return float(r["name"] in {say[c] for c in page["cause"]})


def table(pages: list[dict], got: dict, role: str, wave: str) -> tuple[np.ndarray, np.ndarray, bool]:
    """(pages, extracts) of values, which pages are complete, were both askings used"""
    codes = "RL" if wave == "n" else "".join(CODE)
    take = [got.get((role, wave), {})]
    if wave == "a" and len(got.get((role, "b"), {})) == len(pages) * len(codes):
        take.append(got[role, "b"])
    v = np.full((len(pages), len(codes)), np.nan)
    for i, p in enumerate(pages):
        ids = [f"{p['id']}/{c}/" for c in codes]
        if all(x + wave in take[0] for x in ids):
            v[i] = np.mean([[right(p, t[x + ("b" if k else wave)], wave == "n") for x in ids] for k, t in enumerate(take)], axis=0)
    return v, ~np.isnan(v[:, 0]), len(take) == 2


def first_line(pages: list[dict], order: str) -> np.ndarray:
    return np.array([float(p["lines"][p[order][0]][0] in p["cause"]) for p in pages])


def interval(d: np.ndarray, system: np.ndarray, draws: int = DRAWS, seed: int = SEED) -> tuple[float, float]:
    """kinds drawn with replacement within each system; one page per kind"""
    rng, total = np.random.default_rng(seed), np.zeros(draws)
    for k in np.unique(system):
        x = d[system == k]
        total += rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=draws) @ x
    return tuple(float(q) for q in np.quantile(total / len(d), [0.025, 0.975]))


def shares(pages, got, role, wave="a"):
    """how the model answers: no name, reasoning closed at the cap, a name that is not in the extract, the first line of the extract, tokens"""
    out = {}
    for c in ("RL" if wave == "n" else CODE):
        rows = [(p, got[role, wave][f"{p['id']}/{c}/{wave}"]) for p in pages if f"{p['id']}/{c}/{wave}" in got.get((role, wave), {})]
        if rows:
            lab = [P.labels(p, wave == "n") for p, _ in rows]
            say = [[l[p["lines"][j][0]] for j in P.shown(p, CODE[c])] for (p, _), l in zip(rows, lab)]
            f = lambda g: float(np.mean([g(r, s) for (_, r), s in zip(rows, say)]))                  # noqa: E731
            out[c] = dict(answers=len(rows), no_name=f(lambda r, s: not r["name"]), cut=f(lambda r, s: r["cut"]), closed=f(lambda r, s: r["closed"]), not_shown=f(lambda r, s: bool(r["name"]) and r["name"] not in s), first=f(lambda r, s: r["name"] == s[0]),
                          read=f(lambda r, s: r["prompt"]), written=f(lambda r, s: r["written"]))
    return out


def evaluate(pages: list[dict], status: dict, got: dict) -> dict:
    system = np.array([p["system"] for p in pages])
    names = lambda p, c: {p["lines"][j][0] for j in P.shown(p, CODE[c])}                              # noqa: E731
    chars = lambda p, c: sum(len(p["lines"][j][0]) + len(p["lines"][j][1]) + 5 for j in P.shown(p, CODE[c]))      # noqa: E731
    res = dict(models={r: status.get(r) for r in ("strong", "second")}, extracts={}, tests={}, model_free={}, systems={}, manner={}, pages={})
    for c in CODE:
        res["extracts"][c] = dict(say=SAY[c], lines=float(np.mean([len(P.shown(p, CODE[c])) for p in pages])), holds=float(np.mean([bool(names(p, c) & set(p["cause"])) for p in pages])),
                                  text=sum(chars(p, c) for p in pages) / sum(chars(p, "E") for p in pages))
    res["text of our list / rule's list"] = sum(chars(p, "L") for p in pages) / sum(chars(p, "R") for p in pages)
    for k, o in (("our order", "ours"), ("rule", "loud")):
        v = first_line(pages, o)
        res["model_free"][k] = dict(first=float(v.mean()), interval=interval(v, system))
    values = {}
    for role in ("strong", "second"):
        for w in "an":
            if (role, w) in got:
                v, ok, both = table(pages, got, role, w)
                values[role, w] = v, ok
                res["pages"][f"{role} {w}"] = dict(complete=int(ok.sum()), of=len(pages), both_askings=both)
                for i, c in enumerate("RL" if w == "n" else CODE):
                    if ok.any():
                        res["extracts"][c][f"{role} {w}"] = dict(right=float(v[ok, i].mean()), interval=interval(v[ok, i], system[ok]))
                        for k in np.unique(system):
                            m = ok & (system == k)
                            if m.any():
                                res["systems"].setdefault(str(k), {})[f"{role} {w} {c}"] = dict(pages=int(m.sum()), right=float(v[m, i].mean()))
                res["manner"][f"{role} {w}"] = shares(pages, got, role, w)
    if ("strong", "b") in got:
        a, b = got["strong", "a"], got["strong", "b"]
        both = [i for i in b if i[:-1] + "a" in a]
        res["same name twice"] = dict(prompts=len(both), share=float(np.mean([a[i[:-1] + "a"]["name"] == b[i]["name"] for i in both])) if both else None)
    for n, (x, y, w, role, low, least, say) in TESTS.items():
        if (role, w) not in values or not values[role, w][1].any():
            res["tests"][n] = dict(say=say, verdict="not read")
            continue
        v, ok = values[role, w]
        codes = "RL" if w == "n" else "".join(CODE)
        other = first_line(pages, "ours") if y == "first" else v[:, codes.index(y)]
        d = (v[:, codes.index(x)] - other)[ok]
        lo, hi = interval(d, system[ok])
        holds = lo > low and (least is None or d.mean() >= least)
        res["tests"][n] = dict(say=say, difference=float(d.mean()), low=lo, high=hi, first_better=int((d > 0).sum()), second_better=int((d < 0).sum()), pages=int(ok.sum()), limit=low, least=least,
                               verdict="too few pages" if ok.sum() < NEED else "holds" if holds else "fails", clearly_better=bool(lo > 0), clearly_worse=bool(hi < 0))
    # does the limit of length decide? The first asking alone, only pages on which neither of the two answers was cut (a description, no verdict)
    for role in ("strong", "second"):
        g = got.get((role, "a"), {})
        for y in "RE":
            keep = [i for i, p in enumerate(pages) if all(f"{p['id']}/{c}/a" in g and not g[f"{p['id']}/{c}/a"]["cut"] for c in ("L", y))]
            if keep:
                d = np.array([right(pages[i], g[f"{pages[i]['id']}/L/a"], False) - right(pages[i], g[f"{pages[i]['id']}/{y}/a"], False) for i in keep])
                lo, hi = interval(d, system[keep])
                res.setdefault("neither answer cut", {})[f"{role} L-{y}"] = dict(pages=len(keep), difference=float(d.mean()), low=lo, high=hi)
    return res


def write(res: dict, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/verdicts.json"):
        raise SystemExit(f"{out}/verdicts.json exists; nothing is overwritten")
    json.dump(res, open(f"{out}/verdicts.json", "w"), indent=1)
    pct = lambda d, k: "" if k not in d else round(100 * d[k]["right"], 2)                             # noqa: E731
    with open(f"{out}/table_agent_strong.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("extract", "lines", "holds", "text", "strong", "strong_low", "strong_high", "second", "second_low", "second_high", "strong_neutral", "second_neutral"))
        for c in "ERLOF":
            e = res["extracts"][c]
            ends = [x for r in ("strong a", "second a") for x in ([pct(e, r)] + ([round(100 * q, 2) for q in e[r]["interval"]] if r in e else ["", ""]))]
            w.writerow((e["say"], round(e["lines"], 2), round(100 * e["holds"], 2), round(100 * e["text"], 2), *ends, pct(e, "strong n"), pct(e, "second n")))
        for k, say, c in (("our order", "First line of our order, no model", "O"), ("rule", "Loudest line, no model", "R")):
            q = res["model_free"][k]
            w.writerow((say, 1, round(100 * q["first"], 2), "", *([round(100 * x, 2) for x in (q["first"], *q["interval"])] * 2), "", ""))
    with open(f"{out}/tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("number", "statement", "difference", "low", "high", "limit", "first_better", "second_better", "pages", "verdict"))
        for n, t in res["tests"].items():
            w.writerow((n, t["say"], *([round(100 * t[k], 1) for k in ("difference", "low", "high")] if "difference" in t else ["", "", ""]), t.get("limit", ""), t.get("first_better", ""), t.get("second_better", ""), t.get("pages", ""), t["verdict"]))


def main() -> None:
    pages = json.load(open(os.environ["DC50_PAGES"]))
    status, got = load_answers(sys.argv[1])
    res = evaluate(pages, status, got)
    write(res, sys.argv[2])
    print("models", res["models"], "| pages", res["pages"], "| same name twice", res.get("same name twice"))
    print(open(f"{sys.argv[2]}/table_agent_strong.csv").read())
    print(open(f"{sys.argv[2]}/tests.csv").read())
    print("neither answer cut:", json.dumps(res.get("neither answer cut")))
    for k, v in res["manner"].items():
        print(k, json.dumps({c: {a: round(b, 3) for a, b in x.items()} for c, x in v.items()}))


if __name__ == "__main__":
    main()

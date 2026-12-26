"""The test with two larger language models (150 pages of the last test, five extracts, plans/PLAN_AGENT_LARGE.md), counted again from the public rows with code that shares nothing with
src/agent_large/score.py. One line per number: PASS if it equals the stored one.          python3 src/tables/recount_agent_large.py
Rows: results/agent_large/answers.csv (every answer in short form: number of the part that was named, tokens written, limit of length met, right or wrong) and pages.csv (what the extracts of a page hold).
For the 40 pages of RCA100 and Sock Shop the short rows are compared with the full answers beside them. Not counted here, because it needs the alarm lines of AIOps 2026, which we may not pass on: how often a
model named the first line of an extract, and how often a part that the extract does not show (columns *_first and *_absent of table_agent2.csv)."""
import csv
import json
import os
import re
import sys

import numpy as np

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE, PAPER = os.path.join(TOP, "results", "agent_large"), os.path.join(TOP, "results", "paper")
SYSTEMS = {"net26": "AIOps 2026", "rca100": "RCA100", "sock23": "Sock Shop"}
FOLDER = {"rca100": "rca100", "sock23": "sock_shop"}
EXTRACTS = ("everything", "rule", "ours", "ours_uncut", "loudest")          # order of the rows of the table
LETTER = dict(zip(EXTRACTS, "ERLOF"))
MODELS = {"second": "phi-4", "strong": "qwen3-30b-a3b"}
NEED = 100                                                                   # pages with all five answers that a verdict needs
bad = done = 0


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def same(name, value, stored, eps=6e-5):
    """stored tables have four digits"""
    global bad, done
    ok = abs(float(value) - float(stored)) <= eps
    done, bad = done + 1, bad + (not ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name} {float(value):.4f} printed {float(stored):.4f}")


def ends(rows):
    """rows: (system, value of a page). 95 percent interval from 10,000 bootstrap samples of the pages within each system; seed and order of the systems are those of the plan's program"""
    rng, total = np.random.default_rng(50), np.zeros(10_000)
    for k in sorted({s for s, _ in rows}):
        x = np.array([v for s, v in rows if s == k])
        total += rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=10_000) @ x
    return [100 * float(q) for q in np.quantile(total / len(rows), [0.025, 0.975])]


def mean(rows):
    return 100 * sum(v for _, v in rows) / len(rows)


def main():
    pages = read(f"{HERE}/pages.csv")
    system = {p["page"]: p["system"] for p in pages}
    of = {p["page"]: p for p in pages}
    got = {}
    for r in read(f"{HERE}/answers.csv"):
        got.setdefault((r["model"], r["names"]), {}).setdefault(r["page"], {})[r["extract"]] = r
    number = {r["key"].removeprefix("agent2."): float(r["value"]) for r in read(f"{PAPER}/agent2_numbers.csv")}
    whole = {m: [p for p in system if set(EXTRACTS) <= set(got[name, "real"].get(p, {}))] for m, name in MODELS.items()}

    def right(model, extract, names="real", where=None):
        g = got[MODELS[model], names]
        return [(system[p], float(g[p][extract]["right"])) for p in (where or (whole[model] if names == "real" else list(system)))]

    def top(column, where):
        return [(system[p], float(of[p][column])) for p in where]

    def less(a, b):
        return [(s, x - y) for (s, x), (_, y) in zip(a, b)]

    # 1. the table of the extracts
    few = {"everything": "lines_everything", "rule": "lines_rule", "ours": "lines_ours", "ours_uncut": "lines_everything", "loudest": "lines_ours"}
    holds = {"rule": "holds_rule", "ours": "holds_ours", "loudest": "holds_loudest"}
    size = {"everything": "characters_everything", "rule": "characters_rule", "ours": "characters_ours", "ours_uncut": "characters_everything", "loudest": "characters_loudest"}
    characters = {x: sum(int(p[c]) for p in pages) for x, c in size.items()}
    for x, t in zip((*EXTRACTS, "first_of_ours", "loudest_line"), read(f"{PAPER}/table_agent2.csv")):
        if x in EXTRACTS:
            same(f"{x}.lines", sum(int(p[few[x]]) for p in pages) / len(pages), t["lines"])
            same(f"{x}.text", 100 * characters[x] / characters["everything"], t["text"])
            same(f"{x}.holds", 100 * sum(int(p[holds[x]]) for p in pages) / len(pages) if x in holds else 100, t["holds"])
        else:
            same(f"{x}.right_alone", mean(top(x, list(system))), t["holds"])
        for m in MODELS:
            v = right(m, x) if x in EXTRACTS else top(x, whole[m])
            lo, hi = ends(v)
            same(f"{x}.{m}", mean(v), t[m]), same(f"{x}.{m}.low", lo, t[f"{m}_low"]), same(f"{x}.{m}.high", hi, t[f"{m}_high"])
            if x in EXTRACTS:                                                # all answers of the model, also those on pages that are not whole
                g = [p[x]["limit_met"] for p in got[MODELS[m], "real"].values() if x in p]
                same(f"{x}.{m}.limit_met", 100 * sum(map(int, g)) / len(g), t[f"{m}_cut"])

    # 2. the seven statements
    other = {"H": "rule", "S1": "everything", "S2": "ours_uncut", "S3": "loudest", "S4": "first_of_ours", "S5": "rule"}
    for t in read(f"{PAPER}/table_agent2_tests.csv"):
        k = t["plan"]
        if k == "S6":                                                        # neutral names for the larger model: its first asking was cut by the clock, so this was never asked
            same("statement.S6.pages", len(got.get((MODELS["strong"], "neutral"), {})), t["pages"])
            continue
        m = "second" if k == "S5" else "strong"
        d = less(right(m, "ours"), top("first_of_ours", whole[m]) if k == "S4" else right(m, other[k]))
        lo, hi = ends(d)
        same(f"statement.{k}.pages", len(d), t["pages"]), same(f"statement.{k}.difference", mean(d), t["difference"]), same(f"statement.{k}.low", lo, t["low"]), same(f"statement.{k}.high", hi, t["high"])
        same(f"statement.{k}.only_ours", sum(v > 0 for _, v in d), t["better"]), same(f"statement.{k}.only_other", sum(v < 0 for _, v in d), t["worse"])
        low = {"S2": -10, "S3": 0}.get(k, -5)
        word = "no verdict" if len(d) < NEED else "holds" if lo > low and (k != "S3" or mean(d) >= 10) else "fails"
        same(f"statement.{k}.verdict_is_{word.replace(' ', '_')}", word == t["verdict"], 1)

    # 3. system by system
    for t in read(f"{PAPER}/table_agent2_systems.csv"):
        m, k = ("second" if t["model"] == "phi-4" else "strong"), next(a for a, b in SYSTEMS.items() if b == t["system"])
        here = [p for p in whole[m] if system[p] == k]
        same(f"{k}.{m}.pages", len(here), t["pages"]), same(f"{k}.{m}.first_of_ours", mean(top("first_of_ours", here)), t["first"])
        for x in EXTRACTS:
            same(f"{k}.{m}.{x}", mean(right(m, x, where=here)), t[LETTER[x]])

    # 4. numbers that stand only in the text
    def three(key, v):
        for end, x in zip(("", "_low", "_high"), (mean(v), *ends(v))):
            same(f"number.{key}{end}", x, number[key + end])

    same("number.text", characters["ours"] / characters["rule"], number["text"])
    same("number.strong_answers", sum(len(p) for p in got[MODELS["strong"], "real"].values()), number["strong_answers"])
    same("number.holds", sum(int(p["holds_ours"]) for p in pages), number["holds"]), same("number.holds_rule", sum(int(p["holds_rule"]) for p in pages), number["holds"])
    for x, key in (("ours", "list"), ("rule", "rule")):
        same(f"number.second_neutral_{key}", mean(right("second", x, "neutral")) / 100, number[f"second_neutral_{key}"])
    three("second_diff", less(right("second", "ours"), right("second", "rule")))
    three("second_neutral_diff", less(right("second", "ours", "neutral"), right("second", "rule", "neutral")))
    three("second_to_first", less(right("second", "ours"), top("first_of_ours", whole["second"])))
    for m in MODELS:                                                         # pages on which neither of the two answers met the limit of length
        g = got[MODELS[m], "real"]
        for x, key in (("rule", "rule"), ("everything", "all")):
            here = [p for p in system if all(e in g.get(p, {}) and g[p][e]["limit_met"] == "0" for e in ("ours", x))]
            same(f"number.{m}_ended_{key}_pages", len(here), number[f"{m}_ended_{key}_pages"])
            three(f"{m}_ended_{key}", less(right(m, "ours", where=here), right(m, x, where=here)))

    # 5. the full answers of the 40 pages against the short rows
    n = off = 0
    for k, folder in FOLDER.items():
        page = {p["id"]: p for p in json.load(open(f"{HERE}/{folder}/pages.json", encoding="utf-8"))}
        for f, m, names in (("phi_4_a", "phi-4", "real"), ("phi_4_n", "phi-4", "neutral"), ("qwen3_30b_a3b_a", "qwen3-30b-a3b", "real")):
            for line in open(f"{HERE}/{folder}/{f}.jsonl", encoding="utf-8"):
                r = json.loads(line)
                p, letter, _ = r["id"].split("/")
                short = got[m, names][p][next(x for x, y in LETTER.items() if y == letter)]
                parts = page[p]["names"]
                helpers = [q for q in parts if re.search("chaos|stress|generator-mesh-demo", q)]      # they are called helper-1, helper-2, ... in the prompt
                said = [f"part-{i:02d}" if names == "neutral" else f"helper-{helpers.index(q) + 1}" if q in helpers else q for i, q in enumerate(parts, 1)]
                last = re.search(r"[A-Za-z0-9_.-]*[A-Za-z0-9]", r["text"][r["text"].rindex("nswer:") + 6:])      # the name behind the last "Answer:" of the text itself; an answer that was ended has it, too
                i = said.index(r["name"])
                n += 1
                off += not (last and last[0] == r["name"] and short["part"] == f"part-{i + 1:02d}" and int(short["right"]) == (parts[i] in page[p]["cause"]) and int(short["tokens_written"]) == r["written"] and int(short["limit_met"]) == r["cut"])
    same("full_answers.that_differ_from_the_short_rows", off, 0)
    print(f"{n} full answers of {sum(k in FOLDER for k in system.values())} pages compared with the short rows; {done} numbers, {bad} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

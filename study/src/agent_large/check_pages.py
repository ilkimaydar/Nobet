"""Are the extracts of the 150 pages those of the planned comparison? Compares lines and catches page by page with the stored results of the last test (results/systems/*.npz) and prints facts about the orders.
python3 -B check_pages.py data/pages_last.json"""
import json, os, sys
import numpy as np
P = json.load(open(sys.argv[1]))
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "systems", "")
bad = n = 0
for key in [k for k in ("net26", "rca100", "sock23") if any(p["system"] == k for p in P)]:
    z = np.load(D + key + ".npz")
    m, a = list(z["methods"]), int(np.argmin(np.abs(z["alphas"] - 0.10)))
    at = {int(x): j for j, x in enumerate(z["kind_at"][:, 0])}
    here = [p for p in P if p["system"] == key]
    assert sorted(p["page"] for p in here) == sorted(np.flatnonzero(z["first"]).tolist()), key
    for p in here:
        j = at[p["page"]]
        hit = lambda s: bool({p["lines"][x][0] for x in s} & set(p["speaks"]))                    # noqa: E731
        got = (len(p["ours_on"]), hit(p["ours_on"]), p["n_rule"], hit(p["loud"][: p["n_rule"]]), len(p["lines"]))
        want = (int(z["kind_lines"][j, m.index("own points"), a]), bool(z["kind_caught"][j, m.index("own points"), a]), int(z["kind_lines"][j, m.index("rule: largest deviation first"), a]),
                bool(z["kind_caught"][j, m.index("rule: largest deviation first"), a]), int(z["lines"][p["page"]]))
        n += 1
        if got != want:
            bad += 1
            print(p["id"], got, want)
print(n, "pages compared,", bad, "differ")
one = lambda f: [f(p) for p in P]                                                                 # noqa: E731
name = lambda p, j: p["lines"][j][0]                                                              # noqa: E731
print("cause is the first line: ours", sum(one(lambda p: name(p, p["ours"][0]) in p["speaks"])), "| first of our list", sum(one(lambda p: name(p, p["ours_on"][0]) in p["speaks"])), "| rule", sum(one(lambda p: name(p, p["loud"][0]) in p["speaks"])),
      "| time", sum(one(lambda p: name(p, p["time"][0]) in p["speaks"])))
print("our list is a beginning of our order on", sum(one(lambda p: p["ours_on"] == p["ours"][: len(p["ours_on"])])), "pages")
few = one(lambda p: bool({name(p, j) for j in p["loud"][: len(p["ours_on"])]} & set(p["speaks"])))
print("cause among as many loudest as our list has:", sum(few), "| several causes speak:", sum(one(lambda p: len(p["speaks"]) != 1)), "| speaks = cause:", sum(one(lambda p: p["speaks"] == p["cause"])))
chars = lambda p, s: sum(len(p["lines"][j][0]) + len(p["lines"][j][1]) + 5 for j in s)            # noqa: E731
A, B, C = (np.array(one(f), float) for f in (lambda p: chars(p, p["ours_on"]), lambda p: chars(p, p["loud"][: p["n_rule"]]), lambda p: chars(p, p["time"])))
print("characters of the lines: ours / rule", round(A.sum() / B.sum(), 3), "| ours / everything", round(A.sum() / C.sum(), 3), "| rule / everything", round(B.sum() / C.sum(), 3), "| mean", A.mean().round(), B.mean().round(), C.mean().round())
print("ours longer than the rule's on", int((A > B).sum()), "pages, equal on", int((A == B).sum()))

"""Run A of plans/PLAN_REF2.md: the page without the beginning of the fault (last test), and the article's page rule as the reference.   python3 -B r1.py
Needs NOBET_ALL_ALARMS (see common.py).
Writes r1_full.csv, r1_time.csv, r1_false.csv and r1_counts.csv to the output folder. No machine or incident name is written."""
import csv, json, sys, time
from common import *

RULES = (("article", None), ("quiet 300 s", 300), ("quiet 60 s", 60))


def write(name, head, rows):
    with open(f"{OUT}/{name}.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(head)
        w.writerows(rows)


def full_record(s, pages):
    for i in pages:
        closed = R.firsts(s, np.flatnonzero(s.kind != s.kind[i]))
        u, r = units(s, closed)
        new = s.page == i
        a, b = ours(u, s.fact[new]), rule_list(s, u, r, s.val[new])
        z = s.at_fault[new]
        yield i, int(a.sum()), int(a[z].any()), int(b.sum()), int(b[z].any()), int(new.sum())


def order_of_time(s):
    first_of_kind = set(R.firsts(s, np.arange(s.n)).tolist())
    for i in range(s.n):
        old = np.flatnonzero(s.when + DELAY < s.when[i])
        if not len(old) or len(np.unique(s.kind[old])) < LEAST:
            continue
        new, z = s.page == i, s.at_fault[s.page == i]
        got = []
        for pages in (R.firsts(s, old), old):
            u, r = units(s, pages)
            got.append((ours(u, s.fact[new]), rule_list(s, u, r, s.val[new])))
        a, b = got[0][0] | got[1][0], got[0][1] | got[1][1]
        fresh = int(not np.any(s.kind[old] == s.kind[i]) and i in first_of_kind)
        yield (i, fresh, int(got[0][0].sum()), int(got[0][0][z].any()), int(a.sum()), int(a[z].any()), int(got[0][1].sum()), int(got[0][1][z].any()), int(b.sum()), int(b[z].any()), int(new.sum()))


def check_reference(k, s, time_rows):
    d = np.load(f"{SYSTEMS}/{k}.npz", allow_pickle=False)
    at = {m: j for j, m in enumerate(d["methods"].tolist())}
    names = case_names(A[k][0], s.case)
    if d["case"][0].startswith("incident "):                                    # the public copy numbers the incidents of AIOps 2026: only the count can be checked
        assert len(names) == len(d["case"]), (k, "pages differ", len(names), len(d["case"]))
    else:
        assert names.tolist() == d["case"].tolist(), (k, "pages differ", len(names), len(d["case"]))
    mine = {i: r for i, *r in full_record(s, range(s.n))}
    for i in range(s.n):
        o, c, ru, rc, off = mine[i]
        assert o == d["kind_lines"][i, at["own points, 18 facts"], 1] and ru == d["kind_lines"][i, at["rule: largest deviation first"], 1], (k, i, "lines")
        assert c == d["kind_caught"][i, at["own points, 18 facts"], 1] and rc == d["kind_caught"][i, at["rule: largest deviation first"], 1], (k, i, "caught")
    ta = np.ravel(d["time_at"]).tolist()
    assert [t[0] for t in time_rows] == ta, (k, "order pages")
    for j, t in enumerate(time_rows):
        assert t[4] == d["time_lines_both"][j, at["own points, 18 facts"], 1] and t[8] == d["time_lines_both"][j, at["rule: largest deviation first"], 1], (k, j, "time lines")
        assert t[5] == d["time_caught_both"][j, at["own points, 18 facts"], 1] and t[9] == d["time_caught_both"][j, at["rule: largest deviation first"], 1], (k, j, "time caught")
    print("check", k, "reference equals the stored lines on", s.n, "pages and", len(ta), "pages in the order of time", flush=True)
    return mine


A = untrimmed()
full, times, false, counts = [], [], [], []
for k in A:
    a, ids = A[k]
    art = article_pages(a, k, ids)
    for name, q in RULES:
        t0 = time.time()
        if q is None:
            case, tm, asked = art
            paged, wrong = len(case), []
        else:
            got = [(c, quiet_pages(a, k, c, q)) for c in ids]
            true = [(c, next(((t, s_) for t, s_ in p if 0 <= t <= 600), None)) for c, p in got]
            true = [(c, x) for c, x in true if x is not None]
            case, tm, asked = [c for c, _ in true], [x[0] for _, x in true], [x[1] for _, x in true]
            paged, wrong = len(case), [(c, t, s_) for c, p in got for t, s_ in p if t < 0]
        s = table_of(a, k, case, tm, asked)
        trows = list(order_of_time(s))
        if q is None:
            mine = check_reference(k, s, trows)
            fr = {i: mine[i] for i in R.firsts(s, np.arange(s.n))}
        else:
            fr = {i: r for i, *r in full_record(s, R.firsts(s, np.arange(s.n)))}
        full += [(k, name, int(i), int(s.kind[i]), *r, int(s.time[i])) for i, r in sorted(fr.items())]
        times += [(k, name, int(t[0]), int(s.kind[t[0]]), *t[1:]) for t in trows]
        same = sum(1 for c, t, s_ in zip(s.case, s.time, s.asked) if (c, t, s_) in set(zip(*[x.tolist() for x in art])))
        quiet_s = sum(max(0.0, -(stream_begin(a, k, c) + (q or 0))) for c in ids)
        all_s = sum(max(0.0, -stream_begin(a, k, c)) for c in ids)
        raw = sum(int(((a.at[events(a, k, c), 1] >= stream_begin(a, k, c)) & (a.at[events(a, k, c), 1] < 0)).sum()) for c in ids)
        counts.append((k, name, len(ids), paged, s.n, int(s.n_kinds), same, len(wrong), len({c for c, _, _ in wrong}), round(quiet_s, 1), raw, round(all_s, 1)))
        for c, t, s_ in wrong:
            _, f = facts_of(a, Questions(np.array([c]), np.array([t]), np.array([s_])))
            other = np.flatnonzero(s.case != c)
            lists = []
            for pages in (R.firsts(s, other), other):
                u, r = units(s, pages)
                lists.append((ours(u, f.fact), rule_list(s, u, r, f.val)))
            false.append((k, name, int(c), int(t), int((lists[0][0] | lists[1][0]).sum()), int((lists[0][1] | lists[1][1]).sum()), len(f.fact)))
        print(k, name, "incidents", len(ids), "paged", paged, "heard", s.n, "false pages", len(wrong), round(time.time() - t0, 1), "s", flush=True)
write("r1_full", ("system", "rule", "page", "kind", "ours", "ours_caught", "loudest", "loudest_caught", "offered", "second"), full)
write("r1_time", ("system", "rule", "page", "kind", "new", "ours_A", "ours_A_caught", "ours", "ours_caught", "loudest_A", "loudest_A_caught", "loudest", "loudest_caught", "offered"), times)
write("r1_false", ("system", "rule", "recording", "second", "ours", "loudest", "offered"), false)
write("r1_counts", ("system", "rule", "incidents", "paged", "pages", "kinds", "same_page_as_article", "false_pages", "recordings_with_false_page", "watched_quiet_s", "entry_alarms_quiet", "quiet_s"), counts)
print("done", flush=True)

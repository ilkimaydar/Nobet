"""python -m pytest tests: the promise, the alarm rule, the facts of a line, the fixed rules and the fast form of the list against their definitions, on pages and signals that hypothesis draws,
and the public example against stored numbers."""
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nobet import SIGNALS, Alarm, Incident, Page, ReadingList, alarms, chances, example, least, robust_z
from nobet.alarms import AFTER, LEVELS, NEVER
from nobet.facts import FACTS, PULL, START
from nobet.points import Units, learn
from nobet.reading import chances_slow
from nobet.recordings import Alarms, first_alarm, near
from nobet.rivals import percentile, rules
from nobet.table import Table

seeds = st.integers(0, 2**32 - 1)


def incidents(g, n):
    """n incidents of n kinds: up to seven services with one to four alarms each; the faulty one tends to have the larger ones"""
    out = []
    for i in range(n):
        names = [f"s{k}" for k in g.permutation(9)[: g.integers(1, 8)]]
        found = [Alarm(s, SIGNALS[g.integers(len(SIGNALS))], float(g.integers(-60, 600)), float(4 + g.exponential(20 if k == 0 else 6))) for k, s in enumerate(names) for _ in range(g.integers(1, 5))]
        out.append(Incident(Page(names[-1], [found[k] for k in g.permutation(len(found))]), names[0], f"kind {i}"))
    return out


@settings(max_examples=40, deadline=None)
@given(seeds, st.integers(4, 16), st.sampled_from([0.1, 0.2, 0.35]))
def test_promise(seed, n, alpha):
    """n incidents, each once the new one: at most the promised share of the faulty services is left off, whatever the alarms say. For kinds in random order this is the bound on the probability"""
    known, missed = incidents(np.random.default_rng(seed), n), 0
    for new in known:
        r = ReadingList(alpha)
        for i in known:
            if i is not new:
                assert r.close(i)
        lines = r.read(new.page)
        assert {x.service for x in lines} == {a.service for a in new.page.alarms} | {new.page.asked_by}
        assert [x.chance for x in lines] == sorted((x.chance for x in lines), reverse=True)
        assert all(x.read for x in lines) or len(r.closed) >= least(alpha)      # too few closed kinds: everything is read
        missed += not any(x.read and x.service == new.cause for x in lines)
    assert missed <= alpha * n + 1e-9


def units(g, pages, facts):
    size = g.integers(1, 7, pages)
    page, cause = np.repeat(np.arange(pages), size), np.zeros(size.sum(), bool)
    cause[np.r_[0, np.cumsum(size)[:-1]] + g.integers(0, size)] = True
    return Units(g.normal(size=(len(page), facts)) * g.choice([0.5, 2.0]), page, cause)


@settings(max_examples=60, deadline=None)
@given(seeds, st.integers(1, 12), st.integers(1, 5), st.sampled_from([1.0, 3.0]))
def test_the_fast_form_is_the_rule_word_for_word(seed, pages, facts, pull):
    g = np.random.default_rng(seed)
    u, start, new = units(g, pages, facts), g.normal(size=facts), g.normal(size=(g.integers(1, 7), facts))
    np.testing.assert_allclose(chances(u, start, pull, new), chances_slow(u, start, pull, new), atol=1e-9)


@settings(max_examples=60, deadline=None)
@given(seeds, st.integers(1, 12), st.integers(1, 5), st.sampled_from([1.0, 3.0]))
def test_the_weights_are_the_minimum(seed, pages, facts, pull):
    """at the minimum the slope is zero: facts expected under the shares, less the facts of the causes, plus the pull to the start"""
    g = np.random.default_rng(seed)
    u, start = units(g, pages, facts), g.normal(size=facts)
    v = learn(u, start, pull)
    slope = pull * (v - start)
    for k in range(pages):
        x = u.fact[u.page == k]
        p = np.exp(x @ v - (x @ v).max())
        slope += p @ x / p.sum() - x[u.cause[u.page == k]][0]
    assert np.abs(slope).max() < 1e-4


def facts_by_brute_force(raised, asked, who):
    """the 18 facts of every service, one after the other: nine signals, then what facts.py names behind them"""
    first, out = {w: max(age for s, _, age, _ in raised if s == w) for w in who}, []
    for w in who:
        mine = [a for a in raised if a[0] == w]
        _, _, age, _ = max(mine, key=lambda a: (a[3], -abs(a[2])))          # the strongest alarm; of equal ones the nearest
        f = [max([1 + 3 * math.log(min(size, 100) / 4) / math.log(25) for _, s, _, size in mine if s == signal], default=0) for signal in SIGNALS]
        f += [math.exp(-min(abs(a[2]) for a in mine) / 60), math.exp(-abs(age) / 60), math.exp(-abs(age) / 240), min(max(first[w], -60), 600) / 100, first[w] > 120,
              1 / (1 + sum(first[v] > first[w] for v in who)), w == asked, len({a[1] for a in mine}), math.log(1 + len(mine))]
        out.append([x / spread for x, (spread, _) in zip(f, FACTS.values())])
    return out


raised = st.lists(st.tuples(st.sampled_from("abcdef"), st.sampled_from(SIGNALS), st.integers(-60, 700), st.floats(4, 400)), min_size=1, max_size=25, unique_by=lambda a: a[2])


@settings(max_examples=150, deadline=None)
@given(raised, st.sampled_from("abcdefg"))
def test_the_facts_equal_brute_force(raised, asked):
    who, fact = Page(asked, [Alarm(*a) for a in raised]).lines()
    assert who == sorted({a[0] for a in raised})
    np.testing.assert_allclose(fact, np.array(facts_by_brute_force(raised, asked, who), float), rtol=1e-9)


def table(g, questions):
    """alarms of some questions; no two with the same age or size, so that no rule has to choose between equal ones"""
    q = np.sort(g.integers(0, questions, g.integers(1, 40)))
    n, bad = len(q), g.integers(0, 5, questions)
    source, size = g.integers(0, 5, n), 4 + g.permutation(n) + g.random(n)
    return Table(q, g.integers(0, 3, n), np.searchsorted(LEVELS, size, side="right") - 1, (g.permutation(4 * n)[:n] - n).astype(float) + 0.5, source, size, source == bad[q], g.integers(0, 5, questions), 3)


@settings(max_examples=60, deadline=None)
@given(seeds)
def test_the_fixed_rules_equal_brute_force(seed):
    g = np.random.default_rng(seed)
    t, unit = table(g, 6), g.integers(0, 4, 6)
    r, waits = rules(t), percentile(t, unit)
    rows = [dict(q=int(t.question[i]), who=int(t.source[i]), kind=int(t.kind[i]), sev=int(t.severity[i]), age=float(t.age[i]), size=float(t.size[i]), bad=bool(t.cause[i])) for i in range(len(t))]
    near_ = lambda a: abs(a["age"])
    clearly = lambda x, y: x < y if isinstance(x, tuple) else x < y - 1e-9      # an alarm of severity 1 is worth as much as one of severity 3 that is a minute older: rounding must not decide between them
    for i, a in enumerate(rows):
        page = [b for b in rows if b["q"] == a["q"]]
        order = {"look-back window": lambda b: max(b["age"], 0), "window around the question": near_, "most severe first": lambda b: (-b["sev"], near_(b)), "largest deviation first": lambda b: (-b["size"], near_(b)),
                 "severity 2 or more, look-back": lambda b: (b["sev"] < 2, max(b["age"], 0)), "importance x recency, half-life 60 s": lambda b: -(1 + b["sev"]) * 0.5 ** (near_(b) / 60)}
        for name, key in order.items():
            for j, b in enumerate(rows):
                if b["q"] == a["q"] and clearly(key(a), key(b)):
                    assert r[name][i] > r[name][j]
        of = {w: [b for b in page if b["who"] == w] for w in {b["who"] for b in page}}
        top, severe = {w: max(b["size"] for b in v) for w, v in of.items()}, {w: max([b["age"] for b in v if b["sev"] >= 2], default=-math.inf) for w, v in of.items()}
        for name, key in {"largest deviation": lambda w: -top[w], "number of alarms": lambda w: (-len(of[w]), -top[w]), "earliest severe alarm": lambda w: (-severe[w], -top[w])}.items():
            assert r[f"first K services by {name}"][i] == pytest.approx(-(sorted(of, key=key).index(a["who"]) + 1) - 1e-7 * near_(a), abs=1e-12)
        strongest = [min((b for b in rows if b["q"] == q and b["bad"]), key=lambda b: (-b["sev"], near_(b)), default=None) for q in range(6)]
        delays = [b["age"] for b in strongest if b and b["kind"] == a["kind"] and unit[b["q"]] != unit[a["q"]]]      # of this kind, in other incidents
        want = -2.0 if not delays else 0.0 if a["age"] <= 0 else -sum(d < a["age"] for d in delays) / len(delays)
        assert waits[i] == pytest.approx(want - 1e-7 * near_(a), abs=1e-12)


@settings(max_examples=60, deadline=None)
@given(seeds, st.integers(0, 90), st.integers(60, 400))
def test_the_page_near_a_question_equals_brute_force(seed, wait, back):
    """which alarm asks, and what is known of the others when the page is read"""
    import pandas as pd
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 60))
    case, begin = np.sort(g.integers(0, 4, n)), g.integers(-300, 700, n)
    o = np.lexsort((begin, case))
    at = np.cumsum(np.c_[begin[o], g.integers(0, 40, (n, 3))], 1)
    at = np.where(np.arange(4) <= g.integers(0, 4, n)[:, None], at, NEVER)      # severities that are never reached
    a = Alarms(case, g.integers(0, 5, n), g.integers(0, 9, n), at, 4 + np.cumsum(g.random((n, len(AFTER))), 1), pd.DataFrame({"root": ["s1", "s2|s3", "s0", "s4"]}), np.array([f"s{i}" for i in range(5)]))
    q = first_alarm(a, np.array([0, 1, 3]), ("s0", "s1", "s2"))
    want = []
    for c in (0, 1, 3):
        asks = [(at[i, 1], i) for i in range(n) if a.case[i] == c and a.kind[i] in (4, 5) and a.service[i] < 3 and 0 <= at[i, 1] <= 600]
        want += [(c, min(asks)[0])] if asks else []
    assert [(int(c), int(t)) for c, t in zip(q.case, q.time)] == want
    t, rows = near(a, q, wait, back), []
    for k, (c, when) in enumerate(want):
        now = when + wait
        for i in range(n):
            if a.case[i] == c and when - back <= at[i, 0] <= now:
                known = max(j for j, after in enumerate(AFTER) if after <= now - at[i, 0])
                rows.append((k, a.kind[i], sum(at[i] <= now) - 1, when - at[i, 0], a.service[i], a.size[i, known], f"s{a.service[i]}" in a.cases["root"][c].split("|") and at[i, 0] >= 0))
    assert list(zip(t.question, t.kind, t.severity, t.age, t.source, t.size, t.cause)) == rows


def series(seed, n):
    g = np.random.default_rng(seed)
    x = g.choice([0.0, 50.0, 400.0]) + g.normal(0, 1, n) + (g.random(n) < 0.02) * g.normal(0, 30, n)
    for _ in range(g.integers(0, 4)):                                     # jumps that stay for a while
        a = g.integers(60, n)
        x[a: a + g.integers(1, 80)] += g.normal(0, 40)
    return x


@settings(max_examples=25, deadline=None)
@given(seeds)
def test_deviation_looks_at_earlier_samples_only(seed):
    x = series(seed, 420)
    z = robust_z(x)
    assert np.isnan(z[:60]).all()
    for i in range(60, len(x)):
        past = x[max(0, i - 300): i]
        middle, spread = np.median(past), (np.quantile(past, 0.75) - np.quantile(past, 0.25)) / 1.349
        assert z[i] == pytest.approx((x[i] - middle) / max(spread, 0.05 * abs(middle), 1e-9), rel=1e-7, abs=1e-7)


@settings(max_examples=60, deadline=None)
@given(seeds)
def test_alarm_rule_sample_by_sample(seed):
    """an alarm begins with a deviation of 4 or more and ends when ten samples pass without one; a level counts from its third sample on, and without three samples there is no alarm"""
    z = robust_z(series(seed, 700))
    big = [0.0 if np.isnan(v) else abs(v) for v in z]
    groups = []
    for i, v in enumerate(big):
        if v >= LEVELS[0]:
            if groups and i - groups[-1][-1] < 10:
                groups[-1].append(i)
            else:
                groups.append([i])
    expected = []
    for hits in groups:
        third = [[i for i in hits if big[i] >= level][2:3] for level in LEVELS]
        if third[0]:
            t = third[0][0]
            expected.append((tuple(a[0] if a else NEVER for a in third), int(z[t] > 0), tuple(max(big[t: t + after + 1]) for after in AFTER)))
    assert [(a["at"], a["rose"], a["size"]) for a in alarms(z)] == expected


def test_a_page_that_cannot_be_read_is_refused():
    page = Page("cart", [Alarm("cart", "latency", 5, 6)])
    for bad in (lambda: ReadingList(10), lambda: Alarm("cart", "cpu", 5, 6), lambda: Alarm("cart", "latency", 5, 0), lambda: ReadingList().read(Page("cart", [])), lambda: ReadingList().close(page)):
        with pytest.raises((TypeError, ValueError)):
            bad()


def test_the_self_test_passes():
    from nobet import selftest
    assert selftest.main() == 0


def test_the_public_example_gives_the_stored_numbers():
    """86 public pages, the last one is new. A changed constant or formula shows here, even if it is wrong in the same way everywhere"""
    pages, todo = example(), ReadingList(0.1)
    for i in pages[:-1]:
        todo.close(i)
    assert len(pages) == 86 and len(todo.closed) == 24
    weights = [1.5165, 1.1914, 0.6860, 1.4160, 1.4351, 0.7900, -0.0564, 0.3322, 0.6110, -0.4697, 0.2657, 0.3180, 0.0121, 0.0591, -0.1504, -0.4592, -0.0635, 0.0394]
    np.testing.assert_allclose(learn(todo.units(), START, PULL), weights, atol=2e-4)
    np.testing.assert_allclose(todo.outlook([9, 19, 29]), [2.9636, 2.1212, 1.8128], atol=2e-4)
    lines = todo.read(pages[-1].page)
    assert [(x.service, x.read) for x in lines[:2]] == [("productcatalogservice", True), ("adservice", False)] and len(lines) == 11 and lines[1].chance == pytest.approx(0.04)

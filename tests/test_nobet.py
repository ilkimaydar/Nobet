"""python -m pytest tests: the promise, the alarm rule and the fast form of the list against their definitions, on pages and signals that hypothesis draws."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nobet import SIGNALS, Alarm, Incident, Page, ReadingList, alarms, chances, least, robust_z
from nobet.alarms import AFTER, LEVELS, NEVER
from nobet.points import Units, learn
from nobet.reading import chances_slow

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

"""Property-based tests of the reading list against slow counts (oracles with 'slow' and 'brute' in their names)."""
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from homelist.points import Units
from homelist.reading import chances, chances_fixed, chances_slow, least, on_list

LEVEL = st.sampled_from([0.05, 0.1, 0.2, 0.34, 0.5])
FACT = st.sampled_from([0.0, 0.5, 1.0, 2.0])                              # few values, so that ties are frequent
PAGE = st.lists(st.tuples(FACT, FACT, FACT), min_size=2, max_size=6)


def units(pages, causes):
    """incidents with their alarms; the line of the cause is chosen by a number"""
    fact = np.array([x for p in pages for x in p], float)
    page = np.repeat(np.arange(len(pages)), [len(p) for p in pages])
    cause = np.concatenate([np.arange(len(p)) == c % len(p) for p, c in zip(pages, causes)])
    return Units(fact, page, cause)


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(PAGE, st.integers(0, 5)), min_size=2, max_size=9), st.tuples(FACT, FACT, FACT), st.sampled_from([0.3, 1.0, 3.0]))
def test_the_chances_equal_a_slow_count(world, start, pull):
    """all lines at once against one line after the other"""
    u, start = units(*zip(*world)), np.array(start)
    k = np.array([0])
    new, rest = u.take(k), u.take(np.setdiff1d(np.arange(u.n), k))
    assert np.array_equal(chances(rest, start, pull, new.fact), chances_slow(rest, start, pull, new.fact))


def brute_missed(u, start, pull, level):
    """Every incident once the new one, the others are the closed ones: how many causes are left off the list?"""
    out = 0
    for k in range(u.n):
        new, rest = u.take(np.array([k])), u.take(np.setdiff1d(np.arange(u.n), k))
        out += not on_list(chances(rest, start, pull, new.fact), level)[new.cause][0]
    return out


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(PAGE, st.integers(0, 5)), min_size=2, max_size=9), st.tuples(FACT, FACT, FACT), LEVEL)
def test_promise_holds_for_every_small_world_with_ties(world, start, level):
    """equal to the statement for every distribution of exchangeable incidents"""
    u = units(*zip(*world))
    assert brute_missed(u, np.array(start), 1.0, level) <= np.floor(level * u.n + 1e-9)


def brute_chance(reached, value):
    """share of places, the new one counted, at which a score is at most as high"""
    return (sum(r <= value for r in reached) + 1) / (len(reached) + 1)


@settings(max_examples=200, deadline=None)
@given(st.lists(st.integers(0, 9).map(float), min_size=1, max_size=30), st.lists(st.integers(-1, 10).map(float), min_size=1, max_size=6))
def test_fixed_points_equal_a_brute_count(reached, values):
    assert np.allclose(chances_fixed(reached, np.array(values)), [brute_chance(reached, v) for v in values])


@settings(max_examples=50, deadline=None)
@given(st.sampled_from([0.02, 0.05, 0.1, 0.2, 0.25, 0.5]))
def test_fewest_incidents_equal_a_brute_search(level):
    """from this number of closed incidents on a line can be left off at all"""
    assert least(level) == next(n for n in range(1, 1000) if 1 / (n + 1) <= level + 1e-12)

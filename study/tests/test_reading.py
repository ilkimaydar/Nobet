import numpy as np
import pytest
from homelist.facts import PULL, START
from homelist.points import TIE, Units, learn, louder, share, without_itself
from homelist.reading import chances, chances_fixed, chances_slow, expected_length, hidden, known_values, least, on_list

rng = np.random.default_rng(1)


def world(n, d=3, most=6, shift=1.0, ties=False):
    size = rng.integers(2, most + 1, n)
    page = np.repeat(np.arange(n), size)
    fact = rng.choice([0.0, 0.5, 1.0, 2.0], (len(page), d)) if ties else rng.normal(size=(len(page), d))
    cause = np.zeros(len(page), bool)
    cause[np.cumsum(size) - size + (rng.random(n) * size).astype(int)] = True
    fact[cause] += shift
    return Units(fact, page, cause)


def missed(u, start, pull, alpha):
    """Every unit once the new one: how many causes are left off?"""
    out = 0
    for k in range(u.n):
        new, rest = u.take(np.array([k])), u.take(np.setdiff1d(np.arange(u.n), k))
        out += not on_list(chances(rest, start, pull, new.fact), alpha)[new.cause][0]
    return out


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("shift", [-1.0, 0.0, 1.5])
def test_no_world_loses_more_than_it_may(shift, ties):
    for alpha in (0.1, 0.2, 0.34, 0.5):
        for _ in range(4):
            u = world(int(rng.integers(4, 12)), shift=shift, ties=ties)
            assert missed(u, rng.normal(size=3), 1.0, alpha) <= np.floor(alpha * u.n + 1e-9)


def test_the_order_of_the_closed_units_does_not_matter():
    u, new = world(8), world(1)
    o = rng.permutation(8)
    turned = Units(np.concatenate([u.fact[u.page == k] for k in o]), np.repeat(np.arange(8), np.bincount(u.page)[o]), np.concatenate([u.cause[u.page == k] for k in o]))
    assert np.array_equal(chances(u, np.ones(3), 2.0, new.fact), chances(turned, np.ones(3), 2.0, new.fact))


def test_one_step_equals_a_slow_program():
    u, pull = world(7), 1.5
    v = learn(u, np.zeros(3), pull)
    got = without_itself(u, v, pull)
    for k in range(7):
        def slope_and_bend(pages):
            g, h = np.zeros(3), np.zeros((3, 3))
            for j in pages:
                x, c = u.fact[u.page == j], u.cause[u.page == j]
                p = np.exp(x @ v) / np.exp(x @ v).sum()
                g += p @ x - x[c][0]
                h += (x * p[:, None]).T @ x - np.outer(p @ x, p @ x)
            return g, h
        g, h = slope_and_bend([j for j in range(7) if j != k])
        w = v - np.linalg.solve(h + pull * np.eye(3), g + pull * v)
        x = u.fact[u.page == k]
        assert np.allclose(got[u.page == k], np.exp(x @ w) / np.exp(x @ w).sum(), atol=1e-6)


def test_learning_finds_the_minimum():
    u = world(9)
    w = learn(u, np.ones(3), 2.0)
    first = np.flatnonzero(np.r_[True, u.page[1:] != u.page[:-1]])

    def loss(v):
        return -np.log(share(u.fact @ v, u.page, first)[u.cause]).sum() + ((v - 1.0) ** 2).sum()
    assert all(loss(w) <= loss(w + 1e-3 * rng.normal(size=3)) for _ in range(50))


def test_fixed_values():
    assert np.allclose(chances_fixed([3.0, 1.0, 2.0], np.array([0.5, 1.0, 2.5, 9.0])), [1 / 4, 2 / 4, 3 / 4, 1.0])
    assert least(0.10) == 9 and least(0.05) == 19 and least(0.2) == 4


def test_two_places():
    page, cause = np.array([0, 0, 0, 1, 1]), np.array([True, False, True, True, True])
    assert louder(np.array([1.0, 9.0, 2.0, 5.0, 5.0]), page, cause).tolist() == [False, False, True, True, False]
    with pytest.raises(ValueError):
        Units(np.zeros((5, 1)), page, cause)


def test_expected_length_of_made_up_values():
    """Independent values: the formula must meet the mean length of a simulation."""
    n, m, alpha = 400, 10, 0.1
    page, cause = np.repeat(np.arange(n), m), np.tile(np.arange(m) == 0, n)
    value = rng.normal(size=n * m) + 1.5 * cause
    u = Units(value[:, None], page, cause)
    for kinds in (9, 14, 19, 60):
        a, came = int(alpha * (kinds + 1) + 1e-9), []
        for _ in range(4000):
            bar = np.sort(rng.normal(size=kinds) + 1.5)[a - 1]
            came.append((rng.normal(size=m) + 1.5 * (np.arange(m) == 0) >= bar).sum())
        assert abs(expected_length(value, u, alpha, kinds)[0] / np.mean(came) - 1) < 0.08
    assert expected_length(value, u, alpha, 8)[0] == m


def test_hidden():
    u = Units(np.zeros((6, 1)), np.array([0, 0, 0, 1, 1, 1]), np.array([True, False, False, True, False, False]))
    assert hidden(np.array([1.0, 2.0, 3.0, 5.0, 5.0, 1.0]), u).tolist() == [True, False]


def test_start_and_pull_fit_the_facts():
    assert START.shape == (18,) and PULL == 3.0
    u = world(12, d=18)
    assert known_values(u, START, PULL).shape == u.cause.shape and TIE < 1e-6


@pytest.mark.parametrize("ties", [False, True])
def test_all_lines_at_once_equals_one_by_one(ties):
    for d, most in ((3, 6), (27, 30)):
        for n in (1, 2, 9, 25):
            for _ in range(3):
                u, new = world(n, d, most, ties=ties), world(1, d, most, ties=ties)
                start, pull = rng.normal(size=d), float(rng.choice([0.3, 3.0]))
                assert np.array_equal(chances(u, start, pull, new.fact), chances_slow(u, start, pull, new.fact))

"""Check the exact programmes and the SCC diagnostics against brute force."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from linkflow.exact import INF, optimal_matchings, posterior_matchings, sample_gibbs_matching
from linkflow.matching import link_status, solve_assignment


def all_partial_matchings(n1, n2, allowed=None):
    """Yield every partial matching as a tuple ``row -> col or -1``."""

    def rec(i, used, acc):
        if i == n1:
            yield tuple(acc)
            return
        yield from rec(i + 1, used, acc + [-1])
        for j in range(n2):
            if j not in used and (allowed is None or allowed[i, j]):
                yield from rec(i + 1, used | {j}, acc + [j])

    yield from rec(0, frozenset(), [])


def cost_of(m, C, a, b):
    used = {j for j in m if j >= 0}
    total = sum(C[i, j] if j >= 0 else a[i] for i, j in enumerate(m))
    total += sum(b[j] for j in range(C.shape[1]) if j not in used)
    return int(total)


def random_block(rng, n1, n2, spread=3, forbid=0.0):
    C = rng.integers(-spread, spread + 1, size=(n1, n2)).astype(np.int64)
    if forbid:
        C[rng.random((n1, n2)) < forbid] = INF
    a = rng.integers(-1, 2, size=n1).astype(np.int64)
    b = rng.integers(-1, 2, size=n2).astype(np.int64)
    return C, a, b


SHAPES = [(1, 1), (2, 2), (2, 3), (3, 2), (3, 3), (4, 3), (3, 4), (4, 4), (5, 3), (2, 5), (5, 5)]


@pytest.mark.parametrize("shape", SHAPES)
def test_min_plus_matches_brute_force(shape):
    rng = np.random.default_rng(hash(shape) % 2**32)
    n1, n2 = shape
    for _ in range(25):
        C, a, b = random_block(rng, n1, n2, forbid=0.15)
        allowed = C < INF
        ms = list(all_partial_matchings(n1, n2, allowed))
        costs = np.array([cost_of(m, C, a, b) for m in ms])
        opt = costs.min()
        best = [m for m, c in zip(ms, costs) if c == opt]

        res = optimal_matchings(C, a, b)
        assert res.opt == opt
        assert res.count == len(best)

        lc = np.zeros((n1, n2), dtype=int)
        rf = np.zeros(n1, dtype=int)
        cf = np.zeros(n2, dtype=int)
        for m in best:
            for i, j in enumerate(m):
                if j >= 0:
                    lc[i, j] += 1
                else:
                    rf[i] += 1
            used = {j for j in m if j >= 0}
            for j in range(n2):
                cf[j] += j not in used
        np.testing.assert_array_equal(res.link_count, lc)
        np.testing.assert_array_equal(res.row_free_count, rf)
        np.testing.assert_array_equal(res.col_free_count, cf)
        # every row is either linked or free in each optimal matching
        np.testing.assert_array_equal(res.link_count.sum(1) + res.row_free_count, res.count)

        st = link_status(C, a, b)
        assert st.opt == opt
        np.testing.assert_array_equal(st.possible, lc > 0)
        np.testing.assert_array_equal(st.forced, lc == len(best))
        np.testing.assert_array_equal(st.row_free_possible, rf > 0)
        np.testing.assert_array_equal(st.row_free_forced, rf == len(best))
        np.testing.assert_array_equal(st.col_free_possible, cf > 0)
        np.testing.assert_array_equal(st.col_free_forced, cf == len(best))
        assert st.is_unique == (len(best) == 1)

        m = solve_assignment(C, a, b)
        assert cost_of(tuple(m), C, a, b) == opt
        perm = (rng.permutation(n1), rng.permutation(n2))
        m2 = solve_assignment(C, a, b, order=perm)
        assert cost_of(tuple(m2), C, a, b) == opt


@pytest.mark.parametrize("shape", SHAPES)
def test_sum_product_matches_brute_force(shape):
    rng = np.random.default_rng(1 + hash(shape) % 2**32)
    n1, n2 = shape
    for _ in range(15):
        L = rng.normal(0, 3, size=(n1, n2))
        L[rng.random((n1, n2)) < 0.15] = -np.inf
        la = rng.normal(0, 2, size=n1)
        lb = rng.normal(0, 2, size=n2)
        ms = list(all_partial_matchings(n1, n2, np.isfinite(L)))

        def logw(m):
            used = {j for j in m if j >= 0}
            s = sum(L[i, j] if j >= 0 else la[i] for i, j in enumerate(m))
            return s + sum(lb[j] for j in range(n2) if j not in used)

        lw = np.array([logw(m) for m in ms])
        log_z = np.logaddexp.reduce(lw)
        p = np.exp(lw - log_z)
        lp = np.zeros((n1, n2))
        rf = np.zeros(n1)
        cf = np.zeros(n2)
        for m, pm in zip(ms, p):
            used = set()
            for i, j in enumerate(m):
                if j >= 0:
                    lp[i, j] += pm
                    used.add(j)
                else:
                    rf[i] += pm
            for j in range(n2):
                if j not in used:
                    cf[j] += pm

        res = posterior_matchings(L, la, lb)
        assert res.log_z == pytest.approx(log_z, rel=1e-10, abs=1e-10)
        np.testing.assert_allclose(res.link_prob, lp, atol=1e-12)
        np.testing.assert_allclose(res.row_free_prob, rf, atol=1e-12)
        np.testing.assert_allclose(res.col_free_prob, cf, atol=1e-12)


def _chi2_ok(observed, expected, dof_floor=1):
    """Loose chi-square check (p > 1e-4) without needing scipy.stats here."""
    from scipy.stats import chi2

    stat = float(((observed - expected) ** 2 / expected).sum())
    dof = max(len(observed) - 1, dof_floor)
    return chi2.sf(stat, dof) > 1e-4


@pytest.mark.parametrize("shape", [(3, 3), (4, 3), (2, 4), (4, 4)])
def test_uniform_optimal_sampler(shape):
    rng = np.random.default_rng(7)
    n1, n2 = shape
    # costs with many ties
    for _ in range(5):
        C = rng.integers(0, 2, size=(n1, n2)).astype(np.int64) - 1
        a = np.zeros(n1, dtype=np.int64)
        b = np.zeros(n2, dtype=np.int64)
        res = optimal_matchings(C, a, b)
        draws = res.sample(rng, size=4000)
        keys = [tuple(d) for d in draws]
        ms = [m for m in all_partial_matchings(n1, n2) if cost_of(m, C, a, b) == res.opt]
        assert set(keys) <= set(ms)
        counts = np.array([keys.count(m) for m in ms], dtype=float)
        assert _chi2_ok(counts, np.full(len(ms), len(keys) / len(ms)))


@pytest.mark.parametrize("shape", [(3, 3), (3, 2), (2, 4)])
def test_posterior_sampler(shape):
    rng = np.random.default_rng(11)
    n1, n2 = shape
    L = rng.normal(0, 1.5, size=(n1, n2))
    la = rng.normal(0, 1, size=n1)
    lb = rng.normal(0, 1, size=n2)
    res = posterior_matchings(L, la, lb)
    draws = res.sample(rng, size=20000)
    emp = np.zeros((n1, n2))
    for d in draws:
        for i, j in enumerate(d):
            if j >= 0:
                emp[i, j] += 1
    emp /= len(draws)
    np.testing.assert_allclose(emp, res.link_prob, atol=0.02)


@pytest.mark.parametrize("shape", [(3, 3), (4, 2), (2, 4)])
def test_single_draw_sampler_matches_posterior(shape):
    rng = np.random.default_rng(5)
    n1, n2 = shape
    L = rng.normal(0, 1.5, size=(n1, n2))
    L[0, -1] = -np.inf  # a forbidden link
    res = posterior_matchings(L)
    ms = list(all_partial_matchings(n1, n2))
    lw = np.array([sum(L[i, j] for i, j in enumerate(m) if j >= 0) for m in ms])
    p = np.exp(lw - lw.max())
    p /= p.sum()
    keys = [tuple(sample_gibbs_matching(L, rng)) for _ in range(6000)]
    counts = np.array([keys.count(m) for m in ms], dtype=float)
    assert counts[p == 0].sum() == 0
    expected = p * len(keys)
    big = expected >= 5  # pool sparse cells so the chi-square is valid
    obs = np.r_[counts[big], counts[~big].sum()]
    exp_ = np.r_[expected[big], expected[~big].sum()]
    assert _chi2_ok(obs[exp_ > 0], exp_[exp_ > 0])
    emp = np.zeros((n1, n2))
    for d in keys:
        for i, j in enumerate(d):
            if j >= 0:
                emp[i, j] += 1
    np.testing.assert_allclose(emp / len(keys), res.link_prob, atol=0.025)


def test_large_tie_count_is_factorial():
    # n identical people: every bijection is optimal.
    n = 7
    res = optimal_matchings(np.zeros((n, n), dtype=np.int64) - 5)
    assert res.count == math.factorial(n)
    assert res.forced.sum() == 0 and res.possible.all()
    st = link_status(np.zeros((n, n), dtype=np.int64) - 5)
    assert st.possible.all() and not st.forced.any()


def test_unique_diagonal():
    C = np.full((4, 4), 10, dtype=np.int64)
    np.fill_diagonal(C, -10)
    res = optimal_matchings(C)
    assert res.count == 1 and res.forced[np.diag_indices(4)].all()
    assert link_status(C).is_unique


def test_scc_agrees_with_dp_on_bigger_blocks():
    rng = np.random.default_rng(3)
    for _ in range(40):
        n1, n2 = rng.integers(5, 10, size=2)
        C, a, b = random_block(rng, n1, n2, spread=2, forbid=0.1)
        res = optimal_matchings(C, a, b)
        st = link_status(C, a, b)
        assert st.opt == res.opt
        np.testing.assert_array_equal(st.possible, res.possible)
        np.testing.assert_array_equal(st.forced, res.forced)
        np.testing.assert_array_equal(st.row_free_possible, res.row_free_count > 0)
        np.testing.assert_array_equal(st.col_free_forced, res.col_free_count == res.count)

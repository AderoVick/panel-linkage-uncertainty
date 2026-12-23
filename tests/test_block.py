"""The enumeration fast path and the subset programme must agree exactly."""

from __future__ import annotations

import math

import numpy as np
import pytest

from linkflow.exact import INF, analyse_block, n_partial_matchings


def test_partial_matching_counts():
    # known values: sum_k C(n,k)^2 k!
    assert n_partial_matchings(1, 1) == 2
    assert n_partial_matchings(2, 2) == 7
    assert n_partial_matchings(3, 3) == 34
    assert n_partial_matchings(4, 4) == 209
    assert n_partial_matchings(3, 0) == 1


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (3, 2), (4, 4), (5, 3), (3, 6), (6, 6), (1, 0), (2, 0)])
def test_enumeration_equals_dp(shape):
    rng = np.random.default_rng(sum(shape) * 31 + shape[0])
    n1, n2 = shape
    for _ in range(10):
        C = rng.integers(-3000, 3000, size=(n1, n2)).astype(np.int64)
        C[rng.random((n1, n2)) < 0.4] = -2000  # repeated values create ties
        C[rng.random((n1, n2)) < 0.1] = INF
        a = rng.integers(-500, 500, size=n1)
        b = rng.integers(-500, 500, size=n2)
        e = analyse_block(C, a, b, scale=1000.0, rng=rng, n_draws=5, method="enumerate")
        d = analyse_block(C, a, b, scale=1000.0, rng=rng, n_draws=5, method="dp")
        assert e.opt == d.opt and e.count == d.count
        np.testing.assert_array_equal(e.link_count, d.link_count)
        np.testing.assert_array_equal(e.row_free_count, d.row_free_count)
        np.testing.assert_array_equal(e.col_free_count, d.col_free_count)
        np.testing.assert_allclose(e.link_prob, d.link_prob, atol=1e-10)
        np.testing.assert_allclose(e.row_free_prob, d.row_free_prob, atol=1e-10)
        np.testing.assert_allclose(e.col_free_prob, d.col_free_prob, atol=1e-10)
        np.testing.assert_array_equal(e.row_forced, d.row_forced)
        for draws in (e.tie_draws, d.tie_draws, e.post_draws, d.post_draws):
            assert draws.shape == (5, n1)
            for m in draws:
                linked = m[m >= 0]
                assert linked.size == np.unique(linked).size  # injective
        # tie draws are optimal
        for m in np.vstack([e.tie_draws, d.tie_draws]):
            cost = sum(C[i, j] if j >= 0 else a[i] for i, j in enumerate(m))
            cost += sum(b[j] for j in range(n2) if j not in set(m))
            assert cost == e.opt


def test_twins_are_a_two_way_tie():
    # Two indistinguishable twins and a parent.
    C = np.array([[-9000, 4000, 4000], [4000, -7000, -7000], [4000, -7000, -7000]])
    res = analyse_block(C, scale=1000.0, rng=np.random.default_rng(0), n_draws=4)
    assert res.count == 2
    assert res.row_forced.tolist() == [True, False, False]
    # The posterior also puts a little mass on near-optimal matchings (one twin
    # left unlinked), so the twin marginals are just under one half and equal.
    np.testing.assert_allclose(res.link_prob[1:, 1:], 0.5, atol=1e-3)
    assert np.ptp(res.link_prob[1:, 1:]) < 1e-12
    assert math.isclose(res.link_prob[0, 0], 1.0, abs_tol=1e-3)

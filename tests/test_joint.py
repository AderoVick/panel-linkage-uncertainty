"""The joint model's block step must equal the exact conditional posterior."""

from __future__ import annotations

import numpy as np
import pytest

from linkflow.exact import analyse_block
from linkflow.joint import _enumerate, conditional_logweights, joint_gibbs, residual_components

from test_exact import all_partial_matchings

SCALE = 1000.0


def brute_conditional(C, dom, lf1, lf2, group, log_t, log_q):
    """Exact distribution of the domain rows' assignment, by enumeration."""
    n1, n2 = C.shape
    out = {}
    for m in all_partial_matchings(n1, n2):
        lw = 0.0
        for i, j in enumerate(m):
            if j < 0:
                continue
            lw += -C[i, j] / SCALE
            if dom[i] and lf2[j] >= 0:
                lw += log_t[group[i], lf1[i], lf2[j]] - log_q[lf2[j]]
        key = tuple(m[i] for i in range(n1) if dom[i])
        out[key] = np.logaddexp(out.get(key, -np.inf), lw)
    keys = list(out)
    lw = np.array([out[k] for k in keys])
    p = np.exp(lw - lw.max())
    return dict(zip(keys, p / p.sum()))


def test_enumerate_respects_allowed_links():
    allowed = np.array([[True, False, True], [True, True, False]])
    got = {tuple(m) for m in _enumerate(allowed)}
    want = {m for m in all_partial_matchings(2, 3, allowed)}
    assert got == want


@pytest.mark.parametrize("seed", range(6))
def test_component_conditional_is_exact(seed):
    rng = np.random.default_rng(seed)
    n1, n2 = 6, 6
    # Rows 0, 1 certain; rows 2, 3 are near-identical working-age siblings;
    # rows 4, 5 are near-identical children (outside the domain).
    # Costs are milli-nats: a certain link must beat every alternative by far
    # more than -log(eps), and cross-block links must fall below the pruning
    # threshold, for the reductions to apply.
    C = np.full((n1, n2), 30000, dtype=np.int64)
    C[0, 0] = -40000
    C[1, 1] = -40000
    C[2:4, 2:4] = -6000 + rng.integers(0, 2, size=(2, 2)) * 700
    C[4:6, 4:6] = -5000
    dom = np.array([True, True, True, True, False, False])
    lf1 = np.array([0, 2, 0, 1, -1, -1])
    lf2 = np.array([0, 2, 1, 0, -1, -1])
    group = np.zeros(n1, dtype=np.int64)
    log_t = np.log(rng.dirichlet(np.ones(3), size=(1, 3)))
    log_q = np.log(np.array([0.6, 0.1, 0.3]))

    ba = analyse_block(C, scale=SCALE, rng=rng, n_draws=1)
    comps = residual_components(C, ba, 0, 0, dom, scale=SCALE)
    # Rows 0, 1 are fixed; the children's tie forms its own component without
    # domain rows and is skipped.
    assert len(comps) == 1
    assert set(comps[0].rows) == {2, 3}

    exact = brute_conditional(C, dom, lf1, lf2, group, log_t, log_q)
    dom_rows = [i for i in range(n1) if dom[i]]
    for comp in comps:
        lw = conditional_logweights(comp, log_t, log_q, group, lf1, lf2)
        p = np.exp(lw - lw.max())
        p /= p.sum()
        # Components are independent, so each must match the exact marginal
        # of its own rows.
        proj = {}
        for key, pk in exact.items():
            sub = tuple(key[dom_rows.index(i)] for i in comp.rows)
            proj[sub] = proj.get(sub, 0.0) + pk
        got = {tuple(int(x) for x in m): pk for m, pk in zip(comp.M, p)}
        for key, pk in proj.items():
            if pk > 1e-9:
                assert got[key] == pytest.approx(pk, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("force_fallback", [False, True])
def test_gibbs_respects_fixed_links(force_fallback, monkeypatch):
    if force_fallback:
        monkeypatch.setattr("linkflow.joint.MAX_ENUMERATION", 0)
    rng = np.random.default_rng(0)
    C = np.array([[-40000, 30000, 30000], [30000, -6000, -6000], [30000, -6000, -6000]])
    dom = np.array([True, True, True])
    ba = analyse_block(C, scale=SCALE, rng=rng, n_draws=1)
    comps = residual_components(C, ba, 0, 0, dom, scale=SCALE)
    assert (comps[0].M is None) == force_fallback
    lf1 = np.array([0, 0, 1])
    lf2 = np.array([0, 0, 1])
    res = joint_gibbs(np.array([0, 1, 2]), comps, dom, np.zeros(3, dtype=np.int64), lf1, lf2, 1, rng,
                      n_draws=200, burn=5, thin=1)
    assert res.draws.shape == (200, 3)
    assert (res.draws[:, 0] == 0).all()  # a certain link never moves
    pairs = set(map(tuple, res.draws[:, 1:]))
    assert pairs <= {(1, 2), (2, 1), (1, -1), (-1, 2), (2, -1), (-1, 1), (-1, -1)}
    # Linking E->E and U->U is favoured over the swap once theta is learned.
    assert np.mean([tuple(d) == (1, 2) for d in res.draws[:, 1:]]) > 0.5
    assert res.theta.shape == (200, 1, 3, 3)

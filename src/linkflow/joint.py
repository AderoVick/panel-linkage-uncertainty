"""Joint Bayesian model for the linkage and the labour-force transitions.

Linking on identifiers alone treats the wave-2 states of candidate records as
exchangeable.  When a wrong candidate is drawn, a person's wave-1 state is
paired with an unrelated wave-2 state, so averaging over an outcome-blind
linkage posterior pulls every estimated flow toward independence: more churn
and too few people staying in their state.  This is the attenuation result
for linked data (Neter, Maynes and Ramanathan 1965; Scheuren and Winkler
1993) in a form that multiple imputation from the linkage model alone does
not remove.

The remedy here follows the joint-modelling idea of Gutman, Afendulis and
Zaslavsky (2013).  The analysis model (a Markov transition matrix per
domain group) enters the posterior over links.  Given transition matrices
``theta``, the conditional distribution of a block's links is again a Gibbs
distribution over partial matchings, with link log-weight

    -cost(i, j) / scale + log theta_g(i)[s1(i), s2(j)] - log q[s2(j)]

where ``q`` is the distribution of wave-2 states among records that are not
linked (entrants).  Each link's extra factor depends only on that link, so
the exact block samplers still apply.  Given the links, each row of
``theta`` has a conjugate Dirichlet posterior.  Alternating the two steps is
a data-augmentation Gibbs sampler.  The outcome is never used to *choose* a
link; it is used only through a model fitted jointly with the links, so
uncertainty about which link is right flows into the posterior for
``theta``.

Three exact reductions keep each sweep cheap:

1. Rows whose identifier-only posterior is almost certain (one option with
   probability above ``1 - eps``) are fixed.
2. Among the remaining rows, links with identifier-only marginal probability
   below ``prune`` are dropped.  The constraints of a partial matching act
   per row and per column, so the distribution then factorises over the
   connected components of the remaining bipartite graph.  Components that
   contain no working-age person cannot affect the transition model or the
   estimators and are skipped.
3. In each remaining component the candidate matchings are enumerated once,
   merged when they agree on the working-age rows (log-sum-exp of their
   weights), and reweighted at every sweep.  All components are then
   sampled together with the Gumbel-max trick.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .exact import MAX_ENUMERATION, BlockAnalysis, sample_gibbs_matching

#: Largest |log theta - log q| a single link's outcome factor is assumed to
#: reach when truncating candidate sets (quarterly transition probabilities
#: and state shares in this study keep it below about 2.5).
MAX_FACTOR = 3.0


@dataclass
class Component:
    """One independent uncertain piece of a household block."""

    rows: np.ndarray
    """Local wave-1 indices of the component's working-age rows."""
    M: np.ndarray | None
    """``(n_support, len(rows))`` distinct assignments of those rows as local
    wave-2 ids or -1; ``None`` when the component is too large to enumerate."""
    base: np.ndarray | None
    """Identifier-only log-weight of each assignment (max 0)."""
    all_rows: np.ndarray
    """All rows of the component (for the subset-programme fallback)."""
    cols: np.ndarray
    """Local wave-2 indices of the component's columns."""
    L: np.ndarray
    """Identifier log-weights ``all_rows x cols``, ``-inf`` where pruned."""


def _enumerate(allowed: np.ndarray) -> np.ndarray:
    """All partial matchings that use only allowed links (``-1`` = unlinked)."""
    nr, nc = allowed.shape
    opts = [np.flatnonzero(allowed[i]).tolist() for i in range(nr)]
    out = []

    def rec(i, used, acc):
        if i == nr:
            out.append(tuple(acc))
            return
        rec(i + 1, used, acc + [-1])
        for j in opts[i]:
            if not used >> j & 1:
                rec(i + 1, used | (1 << j), acc + [j])

    rec(0, 0, [])
    return np.array(out, dtype=np.int64).reshape(len(out), nr)


def residual_components(C, ba: BlockAnalysis, s1: int, s2: int, dom_rows: np.ndarray, *, scale: float,
                        eps: float = 1e-12, prune: float = 1e-10) -> list[Component]:
    """Independent uncertain components of a block that involve working-age rows."""
    n1, n2 = C.shape
    P = np.hstack([ba.link_prob, ba.row_free_prob[:, None]])
    fixed = P.max(axis=1) > 1 - eps
    if fixed[dom_rows].all():
        return []
    best = P.argmax(axis=1)
    taken = np.zeros(n2, dtype=bool)
    taken[best[fixed & (best < n2)]] = True
    col_ok = ~taken & ~(ba.col_free_prob > 1 - eps)
    r_idx = np.flatnonzero(~fixed)
    c_idx = np.flatnonzero(col_ok)
    nr, nc = r_idx.size, c_idx.size
    allowed = ba.link_prob[np.ix_(r_idx, c_idx)] > prune

    # Connected components of the bipartite graph rows + cols.
    rr, cc = np.nonzero(allowed)
    g = coo_matrix((np.ones(rr.size), (rr, nr + cc)), shape=(nr + nc, nr + nc))
    _, lab = connected_components(g, directed=False)
    comps = []
    for c in np.unique(lab[:nr]):
        rpos = np.flatnonzero(lab[:nr] == c)
        cpos = np.flatnonzero(lab[nr:] == c)
        d = dom_rows[r_idx[rpos]]
        if not d.any():
            continue
        al = allowed[np.ix_(rpos, cpos)]
        Cc = C[np.ix_(r_idx[rpos], c_idx[cpos])]
        L = np.where(al, -Cc / scale, -np.inf)
        rows_all = s1 + r_idx[rpos]
        cols = s2 + c_idx[cpos]
        bound = np.prod(al.sum(axis=1).astype(float) + 1)
        M = base = None
        if bound <= MAX_ENUMERATION:
            Me = _enumerate(al)
            Lext = np.hstack([np.where(al, -Cc / scale, -np.inf), np.zeros((rpos.size, 1))])
            lw = Lext[np.arange(rpos.size)[None, :], np.where(Me >= 0, Me, cpos.size)].sum(axis=1)
            lw -= lw.max()
            proj, inv = np.unique(Me[:, d], axis=0, return_inverse=True)
            w = np.bincount(inv.ravel(), weights=np.exp(lw), minlength=proj.shape[0])
            lwp = np.log(w)
            lwp -= lwp.max()
            # Outcome factors move a candidate by at most MAX_FACTOR per
            # working-age row, so anything this far below the best is irrelevant.
            keep = lwp >= -(15.0 + 2.0 * MAX_FACTOR * d.sum())
            proj = proj[keep]
            # Local column positions -> block column ids (a component may
            # have no columns at all: rows whose every link was pruned).
            M = np.full(proj.shape, -1, dtype=np.int64)
            M[proj >= 0] = cols[proj[proj >= 0]]
            base = lwp[keep]
        comps.append(Component(rows=rows_all[d], M=M, base=base, all_rows=rows_all, cols=cols, L=L))
    return comps


def conditional_logweights(comp: Component, log_t, log_q, group, lf1, lf2) -> np.ndarray:
    """Log-weights of a component's candidate assignments given ``theta``."""
    r = comp.rows
    b = np.where(comp.M >= 0, lf2[np.maximum(comp.M, 0)], -1)
    fac = np.where(
        b >= 0,
        log_t[group[r][None, :], lf1[r][None, :].clip(0), b.clip(0)] - log_q[b.clip(0)],
        0.0,
    ).sum(axis=1)
    return comp.base + fac


@dataclass
class JointResult:
    draws: np.ndarray
    """``(n_draws, n_p1)`` linkages drawn from the joint posterior."""
    theta: np.ndarray
    """``(n_draws, G, 3, 3)`` transition matrices drawn alongside."""


def joint_gibbs(
    link0: np.ndarray,
    comps: list[Component],
    dom: np.ndarray,
    group: np.ndarray,
    lf1: np.ndarray,
    lf2: np.ndarray,
    n_groups: int,
    rng: np.random.Generator,
    *,
    n_draws: int = 20,
    burn: int = 30,
    thin: int = 3,
    prior: float = 1.0,
) -> JointResult:
    """Data-augmentation Gibbs sampler over (links, transition matrices).

    ``link0`` holds the fixed links for certain rows and a starting value for
    the uncertain ones.  Rows outside the analysis domain keep their starting
    value: they enter neither the transition model nor the estimators.
    """
    link = link0.copy()
    q = np.bincount(lf2[lf2 >= 0], minlength=3) + 0.5
    log_q = np.log(q / q.sum())

    # Flatten every enumerated component: one entry per (candidate, row).
    enum = [c for c in comps if c.M is not None]
    big = [c for c in comps if c.M is None]
    if enum:
        n_s = np.array([c.M.shape[0] for c in enum])
        starts = np.r_[0, np.cumsum(n_s)[:-1]]
        comp_of = np.repeat(np.arange(len(enum)), n_s)
        base = np.concatenate([c.base for c in enum])
        e_cand = np.concatenate([
            np.repeat(np.arange(c.M.shape[0]) + s, c.M.shape[1]) for c, s in zip(enum, starts)
        ])
        e_row = np.concatenate([np.tile(c.rows, c.M.shape[0]) for c in enum])
        e_col = np.concatenate([c.M.ravel() for c in enum])
        e_b = np.where(e_col >= 0, lf2[np.maximum(e_col, 0)], -1)
        e_use = e_b >= 0
        e_g, e_a, e_bb = group[e_row], lf1[e_row].clip(0), e_b.clip(0)
        n_cand = base.size

    def counts(lk):
        c = np.zeros((n_groups, 3, 3))
        ok = dom & (lk >= 0)
        b = np.where(ok, lf2[np.maximum(lk, 0)], -1)
        ok &= b >= 0
        np.add.at(c, (group[ok], lf1[ok], b[ok]), 1.0)
        return c

    def draw_theta(c):
        g = rng.gamma(prior + c)
        return g / g.sum(axis=2, keepdims=True)

    out_links, out_theta = [], []
    theta = draw_theta(counts(link))
    for it in range(burn + n_draws * thin):
        log_t = np.log(theta)
        if enum:
            fac = np.where(e_use, log_t[e_g, e_a, e_bb] - log_q[e_bb], 0.0)
            lw = base + np.bincount(e_cand, weights=fac, minlength=n_cand)
            gumbel = lw - np.log(-np.log(rng.random(n_cand)))
            seg_max = np.maximum.reduceat(gumbel, starts)
            win = np.flatnonzero(gumbel == seg_max[comp_of])
            _, first = np.unique(comp_of[win], return_index=True)
            chosen = np.zeros(n_cand, dtype=bool)
            chosen[win[first]] = True
            sel = chosen[e_cand]
            link[e_row[sel]] = e_col[sel]
        for c in big:  # exact subset programme with outcome-modified weights
            b = lf2[c.cols]
            da = dom[c.all_rows]
            use = da[:, None] & (b[None, :] >= 0)
            fac = np.where(
                use,
                log_t[group[c.all_rows][:, None], lf1[c.all_rows][:, None].clip(0), b[None, :].clip(0)]
                - log_q[b.clip(0)][None, :],
                0.0,
            )
            m = sample_gibbs_matching(c.L + fac, rng)
            link[c.all_rows] = np.where(m >= 0, c.cols[np.maximum(m, 0)], -1)
        theta = draw_theta(counts(link))
        if it >= burn and (it - burn) % thin == thin - 1:
            out_links.append(link.copy())
            out_theta.append(theta.copy())
    return JointResult(np.array(out_links), np.array(out_theta))

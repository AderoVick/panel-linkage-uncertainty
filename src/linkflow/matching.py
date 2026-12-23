"""Polynomial-time link diagnostics for minimum-cost partial matchings.

A partial matching problem with link costs ``C`` and unlinked costs ``a``
(rows) and ``b`` (columns) is turned into a square assignment problem of
size ``n1 + n2``:

=================  ==================  ===========================
                   real columns (n2)   dummy columns (n1)
=================  ==================  ===========================
real rows (n1)     ``C``               ``a[i]`` on the diagonal
dummy rows (n2)    ``b[j]`` diagonal   0 everywhere
=================  ==================  ===========================

Every partial matching extends to at least one perfect matching of the
augmented problem with the same cost, and every perfect matching restricts to
a partial matching, so the sets of links that appear in *some* / *every*
optimal solution are the same in both problems.

Given one optimal assignment, optimal dual potentials are recovered by a
Bellman-Ford pass over the residual graph.  The optimal perfect matchings are
then exactly the perfect matchings of the *equality subgraph* (edges with zero
reduced cost), and an edge lies in one of them precisely when it lies on an
alternating cycle, which is decided with strongly connected components
(Régin 1994; Tassa 2012).  The cost is that of one assignment solve plus
``O(n^3)`` for the potentials.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .exact import INF


def augment(C, a=None, b=None):
    """Return the square augmented cost matrix and its feasibility mask."""
    C = np.asarray(C, dtype=np.int64)
    n1, n2 = C.shape
    a = np.zeros(n1, dtype=np.int64) if a is None else np.asarray(a, dtype=np.int64)
    b = np.zeros(n2, dtype=np.int64) if b is None else np.asarray(b, dtype=np.int64)
    n = n1 + n2
    M = np.zeros((n, n), dtype=np.int64)
    allowed = np.zeros((n, n), dtype=bool)
    M[:n1, :n2] = C
    allowed[:n1, :n2] = C < INF
    r = np.arange(n1)
    M[r, n2 + r] = a
    allowed[r, n2 + r] = True
    c = np.arange(n2)
    M[n1 + c, c] = b
    allowed[n1 + c, c] = True
    allowed[n1:, n2:] = True
    return M, allowed


def solve_assignment(C, a=None, b=None, *, order=None):
    """Minimum-cost partial matching with SciPy's assignment solver.

    ``order`` optionally gives ``(row_perm, col_perm)``: the problem is solved
    with rows and columns presented in that order, which changes how ties are
    broken but not the optimal cost.  Returns, for each original row, the
    linked column or ``-1``.
    """
    C = np.asarray(C, dtype=np.int64)
    n1, n2 = C.shape
    if order is not None:
        rp, cp = order
        res = solve_assignment(C[np.ix_(rp, cp)], None if a is None else np.asarray(a)[rp],
                               None if b is None else np.asarray(b)[cp])
        out = np.full(n1, -1, dtype=np.int64)
        for k, j in enumerate(res):
            if j >= 0:
                out[rp[k]] = cp[j]
        return out
    M, allowed = augment(C, a, b)
    big = float(np.abs(M[allowed]).sum() + 1)
    Mf = np.where(allowed, M.astype(float), big)
    rows, cols = linear_sum_assignment(Mf)
    out = np.full(n1, -1, dtype=np.int64)
    for r, c in zip(rows, cols):
        if r < n1 and c < n2:
            out[r] = c
    return out


def _potentials(M, allowed, match):
    """Optimal dual potentials from one optimal perfect matching.

    Residual graph: unmatched feasible edges ``row -> col`` with weight
    ``M[r, c]``; matched edges ``col -> row`` with weight ``-M[r, c]``; a
    virtual source reaches every column at weight 0.  Shortest-path distances
    ``p`` satisfy ``M[r, c] + p_row[r] - p_col[c] >= 0`` on every feasible edge
    with equality on matched edges (a row's only residual in-edge comes from
    its matched column).
    """
    n = M.shape[0]
    rr = np.arange(n)
    fwd = np.where(allowed, M, INF)
    fwd[rr, match] = INF  # matched edges are not forward residual edges
    p_col = np.zeros(n, dtype=np.int64)
    p_row = p_col[match] - M[rr, match]
    for _ in range(2 * n + 2):
        cand = (p_row[:, None] + fwd).min(axis=0)
        new_col = np.minimum(p_col, cand)
        new_row = new_col[match] - M[rr, match]
        if np.array_equal(new_col, p_col) and np.array_equal(new_row, p_row):
            break
        p_col, p_row = new_col, new_row
    else:  # pragma: no cover - would mean the matching was not optimal
        raise RuntimeError("negative cycle: the supplied matching is not optimal")
    return p_row, p_col


@dataclass
class LinkStatus:
    """Forced / possible diagnostics for one block."""

    opt: int
    match: np.ndarray
    """One optimal partial matching (row -> column or -1)."""
    possible: np.ndarray
    """``(n1, n2)`` links in at least one optimal partial matching."""
    forced: np.ndarray
    """``(n1, n2)`` links in every optimal partial matching."""
    row_free_possible: np.ndarray
    row_free_forced: np.ndarray
    col_free_possible: np.ndarray
    col_free_forced: np.ndarray

    @property
    def is_unique(self) -> bool:
        """True when the optimal partial matching is unique."""
        return bool(
            self.forced.sum() == self.possible.sum()
            and np.array_equal(self.row_free_forced, self.row_free_possible)
            and np.array_equal(self.col_free_forced, self.col_free_possible)
        )


def link_status(C, a=None, b=None) -> LinkStatus:
    """Classify every link as forced, possible-but-not-forced, or impossible."""
    C = np.asarray(C, dtype=np.int64)
    n1, n2 = C.shape
    M, allowed = augment(C, a, b)
    n = n1 + n2
    big = float(np.abs(M[allowed]).sum() + 1)
    rows, cols = linear_sum_assignment(np.where(allowed, M.astype(float), big))
    match = np.empty(n, dtype=np.int64)
    match[rows] = cols
    if not allowed[np.arange(n), match].all():  # pragma: no cover
        raise RuntimeError("assignment used a forbidden edge")
    opt = int(M[np.arange(n), match].sum())

    p_row, p_col = _potentials(M, allowed, match)
    reduced = np.where(allowed, M + p_row[:, None] - p_col[None, :], INF)
    eq = allowed & (reduced == 0)

    # Directed graph on 2n nodes: rows 0..n-1, columns n..2n-1.
    # Unmatched equality edges row -> col, matched edges col -> row.
    is_match = np.zeros((n, n), dtype=bool)
    is_match[np.arange(n), match] = True
    r_u, c_u = np.nonzero(eq & ~is_match)
    src = np.concatenate([r_u, n + match])
    dst = np.concatenate([n + c_u, np.arange(n)])
    g = coo_matrix((np.ones(src.size), (src, dst)), shape=(2 * n, 2 * n)).tocsr()
    _, comp = connected_components(g, directed=True, connection="strong")
    same = comp[:n, None] == comp[None, n:]

    possible = is_match | (eq & same)
    forced = is_match & ~same

    r1 = np.arange(n1)
    c2 = np.arange(n2)
    full_match = np.where(match[:n1] < n2, match[:n1], -1)
    return LinkStatus(
        opt=opt,
        match=full_match,
        possible=possible[:n1, :n2].copy(),
        forced=forced[:n1, :n2].copy(),
        row_free_possible=possible[r1, n2 + r1].copy(),
        row_free_forced=forced[r1, n2 + r1].copy(),
        col_free_possible=possible[n1 + c2, c2].copy(),
        col_free_forced=forced[n1 + c2, c2].copy(),
    )

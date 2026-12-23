"""Exact inference over partial matchings inside a small linkage block.

A *block* is one household observed at two survey waves: ``n1`` wave-1
records (rows) and ``n2`` wave-2 records (columns).  A *partial matching*
links each row to at most one column and each column to at most one row.
Unlinked rows are leavers and unlinked columns are entrants.

Two semirings are supported over the same subset dynamic programme:

* **min-plus with counts** (:func:`optimal_matchings`).  Integer costs
  ``C[i, j]`` for a link and ``a[i]`` / ``b[j]`` for leaving a row or column
  unlinked.  Returns the minimum total cost, the exact number of partial
  matchings that attain it and, for every link, how many of those optimal
  matchings contain it.  A link contained in every optimal matching is
  *forced*; one contained in at least one is *possible*.
* **sum-product** (:func:`posterior_matchings`).  Log-weights for links and
  for unlinked rows/columns define a Gibbs distribution over all partial
  matchings, ``P(M) ∝ exp(sum of log-weights)``.  Returns the log partition
  function and exact posterior link marginals.

Both return an object with an exact sampler: uniform over the optimal
matchings in the first case and from the Gibbs distribution in the second.

The state of the programme is the set of columns already used, so the cost
is ``O(n_rows * n_cols * 2**n_cols)``.  The block is transposed internally so
that the subset runs over the smaller side; household blocks of up to about
16 people on the smaller side are handled comfortably.  Larger blocks should
use :mod:`linkflow.matching`, which finds forced and possible links in
polynomial time but cannot count or sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

#: Sentinel for "infeasible" in the min-plus programme.  Chosen so that the sum
#: of two sentinels still fits in int64.
INF = np.iinfo(np.int64).max // 4

#: Largest subset dimension accepted by the exact programme.
MAX_SUBSET = 18


@lru_cache(maxsize=None)
def _tables(k: int):
    """Mask helpers for a subset over ``k`` columns.

    Returns ``(without, bits)`` where ``without[j]`` lists the masks that do
    not contain column ``j`` and ``bits[m, j]`` is ``True`` when column ``j``
    is in mask ``m``.
    """
    masks = np.arange(1 << k, dtype=np.int64)
    without = tuple(masks[((masks >> j) & 1) == 0] for j in range(k))
    bits = ((masks[:, None] >> np.arange(k)[None, :]) & 1).astype(bool)
    return without, bits


@lru_cache(maxsize=None)
def _flat_tables(k: int):
    """``(src, dst)`` of shape ``(k, 2**(k-1))``: masks without column ``j`` and
    the same masks with ``j`` added, for one-shot vectorised transitions."""
    without, _ = _tables(k)
    if k == 0:
        return np.zeros((0, 0), dtype=np.int64), np.zeros((0, 0), dtype=np.int64)
    src = np.stack(without)
    dst = src | (np.int64(1) << np.arange(k, dtype=np.int64))[:, None]
    return src, dst


def _forward_sum(W: np.ndarray, wa: np.ndarray) -> np.ndarray:
    """Forward sum-product pass: ``Z[i, mask]`` sums the weights of every way
    to treat rows ``< i`` using exactly the columns in ``mask``."""
    rows, k = W.shape
    size = 1 << k
    src, dst = _flat_tables(k)
    dst_flat = dst.ravel()
    Z = np.zeros((rows + 1, size))
    Z[0, 0] = 1.0
    for i in range(rows):
        z = Z[i]
        nz = z * wa[i]
        if k:
            nz += np.bincount(dst_flat, weights=(z[src] * W[i][:, None]).ravel(), minlength=size)
        Z[i + 1] = nz
    return Z


def sample_gibbs_matching(L: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One exact draw from ``P(M) ∝ exp(Σ links L)`` (unlinked weight 1).

    A lean version of :func:`posterior_matchings` for repeated single draws
    inside a Gibbs sampler: forward pass and backward sampling only, without
    marginals.  Returns the matched column of each row or ``-1``.
    """
    L = np.asarray(L, dtype=float)
    n1, n2 = L.shape
    transposed = n2 > n1
    if transposed:
        L = L.T
    rows, k = L.shape
    _check_size(k)
    # Shift each row and column so the largest weight is at most 1 (exp-safe).
    rmax = np.maximum(np.max(L, axis=1, initial=-np.inf), 0.0)
    wa = np.exp(-rmax)
    L = L - rmax[:, None]
    cmax = np.maximum(np.max(L, axis=0, initial=-np.inf), 0.0)
    L = L - cmax[None, :]
    wb = np.exp(-cmax)
    W = np.exp(L)
    Z = _forward_sum(W, wa)
    _, bits = _tables(k)
    final_w = Z[rows] * np.where(bits, 1.0, wb[None, :]).prod(axis=1)
    mask = int(sample_index(rng, final_w, 1)[0])
    match = np.full(rows, -1, dtype=np.int64)
    cols = np.arange(k)
    for i in range(rows - 1, -1, -1):
        js = cols[(mask >> cols) & 1 == 1]
        w = np.empty(js.size + 1)
        w[:-1] = Z[i, mask ^ (1 << js)] * W[i, js]
        w[-1] = Z[i, mask] * wa[i]
        p = int(sample_index(rng, w, 1)[0])
        if p < js.size:
            match[i] = js[p]
            mask ^= 1 << int(js[p])
    return _untranspose_match(match, transposed, n1, n2)


def sample_index(rng: np.random.Generator, w: np.ndarray, size: int) -> np.ndarray:
    """Draw ``size`` indices with probabilities proportional to ``w`` (>= 0)."""
    c = np.cumsum(w)
    idx = np.searchsorted(c, rng.random(size) * c[-1], side="right")
    return np.minimum(idx, w.size - 1)


def sample_rows(rng: np.random.Generator, w: np.ndarray) -> np.ndarray:
    """For each row of ``w`` draw a column index with probability proportional to it."""
    c = np.cumsum(w, axis=1)
    u = rng.random(w.shape[0]) * c[:, -1]
    idx = (c <= u[:, None]).sum(axis=1)
    return np.minimum(idx, w.shape[1] - 1)


def _as_int_costs(C, a, b):
    C = np.asarray(C, dtype=np.int64)
    n1, n2 = C.shape
    a = np.zeros(n1, dtype=np.int64) if a is None else np.asarray(a, dtype=np.int64)
    b = np.zeros(n2, dtype=np.int64) if b is None else np.asarray(b, dtype=np.int64)
    if a.shape != (n1,) or b.shape != (n2,):
        raise ValueError("a must have length n1 and b length n2")
    C = np.where(C >= INF, INF, C)
    return C, a, b


def _check_size(k: int) -> None:
    if k > MAX_SUBSET:
        raise ValueError(
            f"block too large for exact subset programme (smaller side {k} > {MAX_SUBSET}); "
            "use linkflow.matching.link_status for forced/possible links"
        )


# --------------------------------------------------------------------------
# Min-plus programme with counts
# --------------------------------------------------------------------------


@dataclass
class OptimalMatchings:
    """Exact summary of the minimum-cost partial matchings of one block."""

    opt: int
    """Minimum total cost."""
    count: int
    """Number of partial matchings attaining ``opt``."""
    link_count: np.ndarray
    """``(n1, n2)`` number of optimal matchings that contain each link."""
    row_free_count: np.ndarray
    """``(n1,)`` number of optimal matchings leaving each row unlinked."""
    col_free_count: np.ndarray
    """``(n2,)`` number of optimal matchings leaving each column unlinked."""
    _sampler: "_MinPlusSampler"

    @property
    def possible(self) -> np.ndarray:
        """Links that occur in at least one optimal matching."""
        return self.link_count > 0

    @property
    def forced(self) -> np.ndarray:
        """Links that occur in every optimal matching."""
        return self.link_count == self.count

    @property
    def link_share(self) -> np.ndarray:
        """Share of optimal matchings containing each link."""
        return self.link_count / self.count

    @property
    def is_unique(self) -> bool:
        return self.count == 1

    def sample(self, rng: np.random.Generator, size: int = 1) -> np.ndarray:
        """Draw optimal matchings uniformly at random.

        Returns an ``(size, n1)`` integer array giving, for each row, the
        linked column or ``-1``.
        """
        return self._sampler.sample(rng, size)


class _MinPlusSampler:
    def __init__(self, F, N, C, a, final_ok, k, transposed, n1, n2):
        self.F, self.N, self.C, self.a = F, N, C, a
        self.final_ok = final_ok
        self.k, self.transposed, self.n1, self.n2 = k, transposed, n1, n2

    def sample(self, rng, size):
        """Backward sampling, vectorised over draws."""
        F, N, C, a, k = self.F, self.N, self.C, self.a, self.k
        rows = C.shape[0]
        final_masks = np.flatnonzero(self.final_ok)
        mask = final_masks[sample_index(rng, N[rows][final_masks].astype(float), size)]
        match = np.full((size, rows), -1, dtype=np.int64)
        for i in range(rows - 1, -1, -1):
            target = F[i + 1, mask]
            w = np.zeros((size, k + 1))
            fi = F[i, mask]
            w[:, k] = np.where((fi < INF) & (fi + a[i] == target), N[i, mask], 0)
            for j in range(k):
                if C[i, j] >= INF:
                    continue
                has = ((mask >> j) & 1).astype(bool)
                prev = mask & ~(1 << j)
                fp = F[i, prev]
                ok = has & (fp < INF) & (fp + C[i, j] == target)
                w[:, j] = np.where(ok, N[i, prev], 0)
            pick = sample_rows(rng, w)
            linked = pick < k
            match[:, i] = np.where(linked, pick, -1)
            mask = np.where(linked, mask & ~(1 << np.where(linked, pick, 0)), mask)
        return np.stack([_untranspose_match(m, self.transposed, self.n1, self.n2) for m in match])


def _untranspose_match(match, transposed, n1, n2):
    """Convert a row->col match of the internal orientation to original rows."""
    if not transposed:
        return match
    # Internally the rows are the original columns and vice versa, so
    # ``match[orig_col] = orig_row``.  Invert it.
    res = np.full(n1, -1, dtype=np.int64)
    for orig_col, orig_row in enumerate(match):
        if orig_row >= 0:
            res[orig_row] = orig_col
    return res


def optimal_matchings(C, a=None, b=None) -> OptimalMatchings:
    """Exact minimum-cost partial matchings of a block, with counts.

    Parameters
    ----------
    C : (n1, n2) int array
        Cost of linking row ``i`` to column ``j``.  Values ``>= INF`` forbid
        the link.
    a : (n1,) int array, optional
        Cost of leaving row ``i`` unlinked (default 0).
    b : (n2,) int array, optional
        Cost of leaving column ``j`` unlinked (default 0).
    """
    C, a, b = _as_int_costs(C, a, b)
    n1, n2 = C.shape
    transposed = n2 > n1
    if transposed:
        C, a, b = C.T.copy(), b, a
    rows, k = C.shape
    _check_size(k)
    without, bits = _tables(k)
    size = 1 << k

    # Forward pass: F[i, m] = min cost of rows < i using exactly columns m.
    F = np.full((rows + 1, size), INF, dtype=np.int64)
    N = np.zeros((rows + 1, size), dtype=np.int64)
    F[0, 0] = 0
    N[0, 0] = 1
    for i in range(rows):
        f, nf = F[i], N[i]
        g = np.where(f < INF, f + a[i], INF)
        ng = np.where(f < INF, nf, 0)
        for j in range(k):
            if C[i, j] >= INF:
                continue
            src = without[j]
            dst = src | (1 << j)
            fs = f[src]
            cand = np.where(fs < INF, fs + C[i, j], INF)
            cur = g[dst]
            better = cand < cur
            equal = (cand == cur) & (cand < INF)
            g[dst] = np.where(better, cand, cur)
            ng[dst] = np.where(better, nf[src], np.where(equal, ng[dst] + nf[src], ng[dst]))
        F[i + 1], N[i + 1] = g, ng

    # Cost of leaving the unused columns unlinked.
    Bc = np.where(bits, 0, b[None, :]).sum(axis=1).astype(np.int64)
    total = np.where(F[rows] < INF, F[rows] + Bc, INF)
    opt = int(total.min())
    final_ok = total == opt
    count = int(N[rows][final_ok].sum())

    # Backward pass: G[i, m] = min cost of rows >= i given columns m used,
    # including the unlinked-column costs at the end.
    G = np.full((rows + 1, size), INF, dtype=np.int64)
    NG = np.zeros((rows + 1, size), dtype=np.int64)
    G[rows] = Bc
    NG[rows] = 1
    for i in range(rows - 1, -1, -1):
        gn, ngn = G[i + 1], NG[i + 1]
        g = np.where(gn < INF, gn + a[i], INF)
        ng = np.where(gn < INF, ngn, 0)
        for j in range(k):
            if C[i, j] >= INF:
                continue
            src = without[j]
            dst = src | (1 << j)
            gd = gn[dst]
            cand = np.where(gd < INF, gd + C[i, j], INF)
            cur = g[src]
            better = cand < cur
            equal = (cand == cur) & (cand < INF)
            g[src] = np.where(better, cand, cur)
            ng[src] = np.where(better, ngn[dst], np.where(equal, ng[src] + ngn[dst], ng[src]))
        G[i], NG[i] = g, ng

    link_count = np.zeros((rows, k), dtype=np.int64)
    row_free = np.zeros(rows, dtype=np.int64)
    for i in range(rows):
        f, nf, gn, ngn = F[i], N[i], G[i + 1], NG[i + 1]
        ok = (f < INF) & (gn < INF) & (f + a[i] + gn == opt)
        row_free[i] = int((nf[ok] * ngn[ok]).sum())
        for j in range(k):
            if C[i, j] >= INF:
                continue
            src = without[j]
            dst = src | (1 << j)
            fs, gd = f[src], gn[dst]
            ok = (fs < INF) & (gd < INF) & (fs + C[i, j] + gd == opt)
            link_count[i, j] = int((nf[src][ok] * ngn[dst][ok]).sum())
    col_free = np.array(
        [int(N[rows][final_ok & ~bits[:, j]].sum()) for j in range(k)], dtype=np.int64
    )

    sampler = _MinPlusSampler(F, N, C, a, final_ok, k, transposed, n1, n2)
    if transposed:
        return OptimalMatchings(opt, count, link_count.T.copy(), col_free, row_free, sampler)
    return OptimalMatchings(opt, count, link_count, row_free, col_free, sampler)


# --------------------------------------------------------------------------
# Sum-product programme
# --------------------------------------------------------------------------


@dataclass
class PosteriorMatchings:
    """Exact Gibbs distribution over the partial matchings of one block."""

    log_z: float
    """Log partition function (in the caller's log-weight units)."""
    link_prob: np.ndarray
    """``(n1, n2)`` marginal probability of each link."""
    row_free_prob: np.ndarray
    """``(n1,)`` probability that each row is unlinked."""
    col_free_prob: np.ndarray
    """``(n2,)`` probability that each column is unlinked."""
    _sampler: "_SumSampler"

    def sample(self, rng: np.random.Generator, size: int = 1) -> np.ndarray:
        """Exact draws from the Gibbs distribution (``(size, n1)`` array)."""
        return self._sampler.sample(rng, size)


class _SumSampler:
    def __init__(self, Z, W, wa, final_w, k, transposed, n1, n2):
        self.Z, self.W, self.wa, self.final_w = Z, W, wa, final_w
        self.k, self.transposed, self.n1, self.n2 = k, transposed, n1, n2

    def sample(self, rng, size):
        """Backward sampling, vectorised over draws."""
        Z, W, wa, k = self.Z, self.W, self.wa, self.k
        rows = W.shape[0]
        mask = sample_index(rng, self.final_w, size).astype(np.int64)
        match = np.full((size, rows), -1, dtype=np.int64)
        for i in range(rows - 1, -1, -1):
            w = np.zeros((size, k + 1))
            w[:, k] = Z[i, mask] * wa[i]
            for j in range(k):
                has = ((mask >> j) & 1).astype(bool)
                w[:, j] = np.where(has, Z[i, mask & ~(1 << j)] * W[i, j], 0.0)
            pick = sample_rows(rng, w)
            linked = pick < k
            match[:, i] = np.where(linked, pick, -1)
            mask = np.where(linked, mask & ~(1 << np.where(linked, pick, 0)), mask)
        return np.stack([_untranspose_match(m, self.transposed, self.n1, self.n2) for m in match])


def posterior_matchings(L, la=None, lb=None) -> PosteriorMatchings:
    """Exact Gibbs distribution ``P(M) ∝ exp(Σ links L + Σ free rows la + Σ free cols lb)``.

    Parameters
    ----------
    L : (n1, n2) float array
        Log-weight of each link; ``-inf`` forbids it.
    la, lb : float arrays, optional
        Log-weights of leaving a row / column unlinked (default 0).
    """
    L = np.asarray(L, dtype=float)
    n1, n2 = L.shape
    la = np.zeros(n1) if la is None else np.asarray(la, dtype=float)
    lb = np.zeros(n2) if lb is None else np.asarray(lb, dtype=float)
    transposed = n2 > n1
    if transposed:
        L, la, lb = L.T.copy(), lb, la
    rows, k = L.shape
    _check_size(k)
    _, bits = _tables(k)
    size = 1 << k

    # Every row chooses exactly one option (a link or "unlinked"), and so does
    # every column, so shifting a row's or a column's log-weights by a
    # constant leaves the distribution unchanged.  Normalise to avoid
    # overflow and remember the shift for log_z.
    shift = 0.0
    rmax = np.maximum(np.max(L, axis=1, initial=-np.inf), la)
    L = L - rmax[:, None]
    la = la - rmax
    shift += rmax.sum()
    cmax = np.maximum(np.max(L, axis=0, initial=-np.inf), lb)
    L = L - cmax[None, :]
    lb = lb - cmax
    shift += cmax.sum()
    W, wa, wb = np.exp(L), np.exp(la), np.exp(lb)

    Z = _forward_sum(W, wa)

    Bw = np.where(bits, 1.0, wb[None, :]).prod(axis=1)
    final_w = Z[rows] * Bw
    zt = final_w.sum()
    if not zt > 0:
        raise ValueError("no feasible matching (all weights zero)")

    src, dst = _flat_tables(k)
    src_flat = src.ravel()
    Y = np.zeros((rows + 1, size))
    Y[rows] = Bw
    for i in range(rows - 1, -1, -1):
        yn = Y[i + 1]
        y = yn * wa[i]
        if k:
            y += np.bincount(src_flat, weights=(yn[dst] * W[i][:, None]).ravel(), minlength=size)
        Y[i] = y

    link_prob = np.zeros((rows, k))
    row_free = np.zeros(rows)
    for i in range(rows):
        z, yn = Z[i], Y[i + 1]
        row_free[i] = (z * yn).sum() * wa[i] / zt
        if k:
            link_prob[i] = (z[src] * yn[dst]).sum(axis=1) * W[i] / zt
    col_free = np.array([final_w[~bits[:, j]].sum() / zt for j in range(k)])

    log_z = float(np.log(zt) + shift)
    sampler = _SumSampler(Z, W, wa, final_w, k, transposed, n1, n2)
    if transposed:
        return PosteriorMatchings(log_z, link_prob.T.copy(), col_free, row_free, sampler)
    return PosteriorMatchings(log_z, link_prob, row_free, col_free, sampler)


# --------------------------------------------------------------------------
# Combined block analysis with an enumeration fast path
# --------------------------------------------------------------------------

#: Blocks with at most this many partial matchings are enumerated outright.
MAX_ENUMERATION = 150_000


def n_partial_matchings(n1: int, n2: int) -> int:
    """Number of partial matchings of an ``n1 x n2`` block."""
    return sum(math.comb(n1, k) * math.comb(n2, k) * math.factorial(k) for k in range(min(n1, n2) + 1))


@lru_cache(maxsize=128)
def _all_matchings(n1: int, n2: int):
    """Every partial matching as ``(count, n1)`` with ``n2`` meaning "unlinked"."""
    out = []

    def rec(i, used, acc):
        if i == n1:
            out.append(tuple(acc))
            return
        rec(i + 1, used, acc + [n2])
        for j in range(n2):
            if not used >> j & 1:
                rec(i + 1, used | (1 << j), acc + [j])

    rec(0, 0, [])
    M = np.array(out, dtype=np.int64).reshape(len(out), n1)
    used = np.zeros((M.shape[0], n2), dtype=bool)
    for i in range(n1):
        r = M[:, i] < n2
        used[np.flatnonzero(r), M[r, i]] = True
    return M, used


@dataclass
class BlockAnalysis:
    """Everything the study needs from one household block."""

    opt: int
    count: int
    link_count: np.ndarray
    row_free_count: np.ndarray
    col_free_count: np.ndarray
    link_prob: np.ndarray
    row_free_prob: np.ndarray
    col_free_prob: np.ndarray
    tie_draws: np.ndarray
    """``(n_draws, n1)`` uniform draws from the optimal matchings."""
    post_draws: np.ndarray
    """``(n_draws, n1)`` draws from the Gibbs posterior."""

    @property
    def row_forced(self) -> np.ndarray:
        """Rows whose status (linked to a given column, or unlinked) is the same in every optimal matching."""
        return (self.link_count == self.count).any(axis=1) | (self.row_free_count == self.count)


def analyse_block(C, a=None, b=None, *, scale: float, rng: np.random.Generator, n_draws: int,
                  method: str = "auto") -> BlockAnalysis:
    """Optimal-matching counts, Gibbs marginals and draws for one block.

    The Gibbs distribution uses log-weights ``-C/scale`` for links and
    ``-a/scale``, ``-b/scale`` for unlinked rows and columns, so its mode is the
    minimum-cost matching.  ``method`` is ``"enumerate"``, ``"dp"`` or ``"auto"``.
    """
    C, a, b = _as_int_costs(C, a, b)
    n1, n2 = C.shape
    if method == "auto":
        method = "enumerate" if n_partial_matchings(n1, n2) <= MAX_ENUMERATION else "dp"
    if method == "dp":
        om = optimal_matchings(C, a, b)
        Lw = np.where(C >= INF, -np.inf, -C / scale)
        pm = posterior_matchings(Lw, -a / scale, -b / scale)
        return BlockAnalysis(
            om.opt, om.count, om.link_count, om.row_free_count, om.col_free_count,
            pm.link_prob, pm.row_free_prob, pm.col_free_prob,
            om.sample(rng, n_draws), pm.sample(rng, n_draws),
        )

    M, used = _all_matchings(n1, n2)
    Cext = np.hstack([C, a[:, None]])
    vals = Cext[np.arange(n1)[None, :], M]
    feasible = (vals < INF).all(axis=1)
    costs = np.where(
        feasible,
        np.where(vals < INF, vals, 0).sum(axis=1) + (~used).astype(np.int64) @ b,
        INF,
    )
    opt = int(costs[feasible].min())
    is_opt = costs == opt
    count = int(is_opt.sum())
    lc = np.zeros((n1, n2 + 1), dtype=np.int64)
    Mo = M[is_opt]
    for i in range(n1):
        lc[i] = np.bincount(Mo[:, i], minlength=n2 + 1)
    col_free_count = (~used[is_opt]).sum(axis=0).astype(np.int64)

    lw = np.where(feasible, -(costs - opt) / scale, -np.inf)
    p = np.exp(lw)
    p /= p.sum()
    lp = np.zeros((n1, n2 + 1))
    for i in range(n1):
        lp[i] = np.bincount(M[:, i], weights=p, minlength=n2 + 1)
    col_free_prob = p @ (~used)

    opt_idx = np.flatnonzero(is_opt)
    tie = M[opt_idx[rng.integers(count, size=n_draws)]]
    post = M[sample_index(rng, p, n_draws)]
    tie = np.where(tie == n2, -1, tie)
    post = np.where(post == n2, -1, post)
    return BlockAnalysis(
        opt, count, lc[:, :n2], lc[:, n2], col_free_count,
        lp[:, :n2], lp[:, n2], col_free_prob, tie, post,
    )

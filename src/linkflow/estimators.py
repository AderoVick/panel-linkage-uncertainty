"""Gross-flow estimators, design-based variances and multiple-imputation combining.

Every parameter is a ratio of weighted totals over linked working-age persons,
for example the quarterly exit rate from employment to unemployment

    p_EU = sum_i w_i 1[E at wave 1, U at wave 2] / sum_i w_i 1[E at wave 1]

where the wave-2 state is read from the record the person is linked to.
Variances use Taylor linearisation with the ultimate-cluster (with-
replacement) approximation within strata (Wolter 2007, ch. 6).  Several
plausible linkages are combined with Rubin's rules and the Barnard-Rubin
small-sample degrees of freedom.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .population import E, N, U, Population
from .survey import Sample

#: Parameters reported by the study.
PARAMS = ("p_EU", "p_UE", "p_EN", "p_NE", "churn")
_PAIRS = {"p_EU": (E, U), "p_UE": (U, E), "p_EN": (E, N), "p_NE": (N, E)}


@dataclass
class FlowData:
    """Everything the estimator needs about one sample, independent of linkage."""

    dom: np.ndarray
    lf1: np.ndarray
    lf2: np.ndarray
    w: np.ndarray
    cluster: np.ndarray
    """Dense cluster index (0..C-1) of each wave-1 person."""
    cluster_stratum: np.ndarray
    n_strata: int
    df_com: int
    """Complete-data degrees of freedom: clusters minus strata."""

    @classmethod
    def from_sample(cls, pop: Population, sample: Sample) -> "FlowData":
        age1 = pop.p1_age[sample.p1]
        dom = (age1 >= 15) & (age1 <= 64)
        _, cl_hh = np.unique(sample.hh_cluster, return_inverse=True)
        cluster = cl_hh[sample.p1_hh]
        n_cl = int(cl_hh.max()) + 1
        cluster_stratum = np.zeros(n_cl, dtype=np.int64)
        cluster_stratum[cl_hh] = sample.hh_stratum
        _, cluster_stratum = np.unique(cluster_stratum, return_inverse=True)
        n_strata = int(cluster_stratum.max()) + 1
        return cls(
            dom=dom,
            lf1=pop.p1_lf[sample.p1].astype(np.int64),
            lf2=pop.p2_lf[sample.p2].astype(np.int64),
            w=sample.hh_weight[sample.p1_hh].astype(float),
            cluster=cluster,
            cluster_stratum=cluster_stratum,
            n_strata=n_strata,
            df_com=n_cl - n_strata,
        )


def _indicators(fd: FlowData, link: np.ndarray):
    """Numerator and denominator indicators ``(n, K)`` for one linkage."""
    linked = link >= 0
    b = np.where(linked, fd.lf2[np.maximum(link, 0)], -1)
    valid = fd.dom & linked & (b >= 0)
    n = link.size
    Y = np.zeros((n, len(PARAMS)))
    X = np.zeros((n, len(PARAMS)))
    for k, p in enumerate(PARAMS):
        if p == "churn":
            X[:, k] = valid
            Y[:, k] = valid & (b != fd.lf1)
        else:
            a, bb = _PAIRS[p]
            X[:, k] = valid & (fd.lf1 == a)
            Y[:, k] = valid & (fd.lf1 == a) & (b == bb)
    return Y, X


def estimate(fd: FlowData, links: np.ndarray, keep: np.ndarray | None = None):
    """Point estimates and linearised variances.

    ``links`` is ``(L, n)`` (or ``(n,)``): for each wave-1 person the local
    wave-2 index or ``-1``.  ``keep`` optionally restricts the persons used.
    Returns ``(q, u)`` arrays of shape ``(L, K)``.
    """
    links = np.atleast_2d(links)
    L = links.shape[0]
    K = len(PARAMS)
    q = np.full((L, K), np.nan)
    u = np.full((L, K), np.nan)
    n_cl = fd.cluster_stratum.size
    for l in range(L):
        Y, X = _indicators(fd, links[l])
        if keep is not None:
            Y = Y * keep[:, None]
            X = X * keep[:, None]
        Yt = fd.w @ Y
        Xt = fd.w @ X
        with np.errstate(invalid="ignore", divide="ignore"):
            R = Yt / Xt
        for k in range(K):
            if not Xt[k] > 0:
                continue
            z = fd.w * (Y[:, k] - R[k] * X[:, k]) / Xt[k]
            t = np.bincount(fd.cluster, weights=z, minlength=n_cl)
            v = 0.0
            for h in range(fd.n_strata):
                th = t[fd.cluster_stratum == h]
                nh = th.size
                if nh > 1:
                    v += nh / (nh - 1) * ((th - th.mean()) ** 2).sum()
            q[l, k] = R[k]
            u[l, k] = v
    return q, u


@dataclass
class Combined:
    est: np.ndarray
    se: np.ndarray
    df: np.ndarray
    between: np.ndarray
    """Between-imputation variance (0 for a single linkage)."""

    def ci(self, level: float = 0.95):
        t = stats.t.ppf(0.5 + level / 2, self.df)
        return self.est - t * self.se, self.est + t * self.se


def single(q, u, df_com) -> Combined:
    q = np.atleast_2d(q)[0]
    u = np.atleast_2d(u)[0]
    return Combined(q, np.sqrt(u), np.full(q.shape, float(df_com)), np.zeros_like(q))


def rubin(q, u, df_com) -> Combined:
    """Rubin's rules with Barnard & Rubin (1999) degrees of freedom."""
    q = np.atleast_2d(q)
    u = np.atleast_2d(u)
    L = q.shape[0]
    qbar = q.mean(axis=0)
    ubar = u.mean(axis=0)
    b = q.var(axis=0, ddof=1) if L > 1 else np.zeros_like(qbar)
    T = ubar + (1 + 1 / L) * b
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma = np.where(T > 0, (1 + 1 / L) * b / T, 0.0)
        nu_m = np.where(gamma > 0, (L - 1) / gamma**2, np.inf)
        nu_obs = (df_com + 1) / (df_com + 3) * df_com * (1 - gamma)
        df = np.where(gamma > 0, 1 / (1 / nu_m + 1 / nu_obs), float(df_com))
    return Combined(qbar, np.sqrt(T), df, b)


def true_values(pop: Population) -> np.ndarray:
    f = pop.true_flows().astype(float)
    out = []
    for p in PARAMS:
        if p == "churn":
            out.append((f.sum() - np.trace(f)) / f.sum())
        else:
            a, b = _PAIRS[p]
            out.append(f[a, b] / f[a].sum())
    return np.array(out)

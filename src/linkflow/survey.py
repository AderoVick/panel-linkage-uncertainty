"""Sample design, error-prone identifier reporting and the analyst's linkage score.

Design
    Stratified two-stage sample.  Enumeration areas (EAs) are drawn with
    probability proportional to size by systematic sampling within each
    stratum; a fixed take of households is drawn by simple random sampling
    without replacement inside each selected EA.  The same households are
    interviewed at both waves, which is the overlap that a rotating panel
    provides between consecutive quarters.

Reporting
    Identifiers are proxy-reported on the household roster at each wave with
    independent recording error, except that a person's tendency to have
    their age heaped to a multiple of five is persistent.

Score
    The analyst compares every wave-1 / wave-2 pair inside a household on
    sex, age, relationship to the head and (when released) first name.  The
    Fellegi-Sunter log-likelihood ratios ``log m/u`` of each field level are
    estimated on an independent validation sample with clerically verified
    links.  Under a model in which each wave-1 member stays with probability
    ``pi`` and the household gains a Poisson(``lambda``) number of entrants
    placed at random roster positions, the prior over partial matchings is
    proportional to ``rho ** (number of links)`` with
    ``rho = pi / ((1 - pi) * lambda)``: the factorials cancel.  The posterior
    over partial matchings is therefore a Gibbs distribution whose
    log-weight for a link is ``log rho + sum of field log m/u``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .population import FEMALE, N_REL, Population

MILLI = 1000  # costs are integers in milli-nats


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    names: bool
    """First-name token available to the linker."""
    banded_age: bool
    """Age available only in five-year bands (typical of public-use files)."""
    heap_share: float
    """Share of urban adults whose age is heaped (rural: 1.3 times this)."""
    heap_prob: float = 0.85
    sex_err: float = 0.004
    rel_err: float = 0.02
    name_err: float = 0.04


SCENARIOS = (
    Scenario("internal-light", "Names, single-year age, light heaping", True, False, 0.15),
    Scenario("internal-heavy", "Names, single-year age, heavy heaping", True, False, 0.45),
    Scenario("puf-light", "No names, single-year age, light heaping", False, False, 0.15),
    Scenario("puf-heavy", "No names, single-year age, heavy heaping", False, False, 0.45),
    Scenario("banded-light", "No names, 5-year age bands, light heaping", False, True, 0.15),
    Scenario("banded-heavy", "No names, 5-year age bands, heavy heaping", False, True, 0.45),
)
SCENARIO_BY_KEY = {s.key: s for s in SCENARIOS}


# --------------------------------------------------------------------------
# Sample
# --------------------------------------------------------------------------


@dataclass
class Sample:
    hh: np.ndarray
    """Population household ids, in sample order."""
    hh_stratum: np.ndarray
    hh_cluster: np.ndarray
    hh_weight: np.ndarray
    s1_start: np.ndarray
    s1_n: np.ndarray
    s2_start: np.ndarray
    s2_n: np.ndarray
    p1: np.ndarray
    """Population wave-1 person ids of the sampled persons (local order)."""
    p2: np.ndarray
    p1_hh: np.ndarray
    """Local household index of each wave-1 person."""
    p2_hh: np.ndarray
    true_link: np.ndarray
    """Local wave-2 index linked to each wave-1 person, or -1."""

    @property
    def n_households(self) -> int:
        return self.hh.size


def draw_sample(pop: Population, rng: np.random.Generator, n_ea: int = 24, take: int = 12) -> Sample:
    """Stratified PPS-systematic sample of EAs, then SRSWOR of households."""
    ea_first = np.r_[0, np.cumsum(pop.ea_size)[:-1]]
    hh_sel, strat, clus, wt = [], [], [], []
    for s in np.unique(pop.ea_stratum):
        eas = np.flatnonzero(pop.ea_stratum == s)
        sizes = pop.ea_size[eas]
        total = sizes.sum()
        interval = total / n_ea
        if sizes.max() >= interval:
            raise ValueError("an EA exceeds the sampling interval; reduce n_ea")
        points = rng.uniform(0, interval) + interval * np.arange(n_ea)
        chosen = eas[np.searchsorted(np.cumsum(sizes), points, side="right")]
        w = total / (n_ea * take)
        for e in chosen:
            hhs = ea_first[e] + rng.choice(pop.ea_size[e], size=take, replace=False)
            hhs.sort()
            hh_sel.append(hhs)
            strat.append(np.full(take, s))
            clus.append(np.full(take, e))
            wt.append(np.full(take, w))
    hh = np.concatenate(hh_sel)
    return _make_sample(pop, hh, np.concatenate(strat), np.concatenate(clus), np.concatenate(wt))


def _make_sample(pop, hh, strat, clus, wt) -> Sample:
    s1_n = pop.hh_n1[hh]
    s2_n = pop.hh_n2[hh]
    s1_start = np.r_[0, np.cumsum(s1_n)[:-1]]
    s2_start = np.r_[0, np.cumsum(s2_n)[:-1]]
    p1 = np.concatenate([np.arange(pop.hh_start1[h], pop.hh_start1[h] + pop.hh_n1[h]) for h in hh])
    p2 = np.concatenate([np.arange(pop.hh_start2[h], pop.hh_start2[h] + pop.hh_n2[h]) for h in hh])
    p1_hh = np.repeat(np.arange(hh.size), s1_n)
    p2_hh = np.repeat(np.arange(hh.size), s2_n)
    # map population wave-2 ids to local ids
    loc2 = {int(g): k for k, g in enumerate(p2)}
    tl = pop.p1_to2[p1]
    true_link = np.array([loc2[int(g)] if g >= 0 else -1 for g in tl], dtype=np.int64)
    return Sample(hh, strat, clus, wt, s1_start, s1_n, s2_start, s2_n, p1, p2, p1_hh, p2_hh, true_link)


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


@dataclass
class Reports:
    sex: np.ndarray
    age: np.ndarray
    """Single-year age, or five-year band index when the scenario bands age."""
    rel: np.ndarray
    name: np.ndarray
    """Name token, or -1 when names are not released."""


def _report_wave(rng, scen: Scenario, sex, age, rel, name, uheap, urban) -> Reports:
    n = sex.size
    flip = rng.random(n) < scen.sex_err
    r_sex = np.where(flip, 1 - sex, sex)

    share = np.minimum(scen.heap_share * np.where(urban, 1.0, 1.3), 0.95)
    heaped = (uheap < share) & (age >= 15) & (rng.random(n) < scen.heap_prob)
    adult = age >= 15
    u = rng.random(n)
    lo = np.where(adult, 0.06, 0.04)
    noise = np.where(u < lo, -1, np.where(u > 1 - lo, 1, 0))
    r_age = np.where(heaped, np.floor(age / 5 + 0.5) * 5, age + noise)
    r_age = np.maximum(r_age, 0).astype(np.int64)
    if scen.banded_age:
        r_age = r_age // 5

    bad = rng.random(n) < scen.rel_err
    shift = rng.integers(1, N_REL, size=n)
    r_rel = np.where(bad, (rel + shift) % N_REL, rel)

    if scen.names:
        typo = rng.random(n) < scen.name_err
        pool = int(name.max()) + 1
        r_name = np.where(typo, (name + rng.integers(1, pool, size=n)) % pool, name)
    else:
        r_name = np.full(n, -1, dtype=np.int64)
    return Reports(r_sex.astype(np.int8), r_age, r_rel.astype(np.int8), r_name.astype(np.int64))


def report(pop: Population, sample: Sample, scen: Scenario, rng: np.random.Generator):
    """Reported identifiers for the sampled persons at waves 1 and 2."""
    urban = pop.hh_urban[sample.hh]
    r1 = _report_wave(
        rng, scen, pop.p1_sex[sample.p1], pop.p1_age[sample.p1], pop.p1_rel[sample.p1],
        pop.p1_name[sample.p1], pop.p1_uheap[sample.p1], urban[sample.p1_hh],
    )
    r2 = _report_wave(
        rng, scen, pop.p2_sex[sample.p2], pop.p2_age[sample.p2], pop.p2_rel[sample.p2],
        pop.p2_name[sample.p2], pop.p2_uheap[sample.p2], urban[sample.p2_hh],
    )
    return r1, r2


# --------------------------------------------------------------------------
# Comparison vectors and the scoring model
# --------------------------------------------------------------------------

FIELDS = ("sex", "age", "rel", "name")


def pair_index(sample: Sample):
    """All within-household (wave-1, wave-2) pairs, block by block.

    Returns ``(i, j, offset)``: local person indices of each pair and the
    offset of each household's block in the pair arrays.  Pairs of household
    ``h`` occupy ``offset[h] : offset[h] + n1 * n2`` in row-major order.
    """
    n1, n2 = sample.s1_n, sample.s2_n
    npairs = n1 * n2
    offset = np.r_[0, np.cumsum(npairs)[:-1]]
    total = int(npairs.sum())
    h = np.repeat(np.arange(n1.size), npairs)
    k = np.arange(total) - offset[h]
    n2h = np.maximum(n2[h], 1)
    i = sample.s1_start[h] + k // n2h
    j = sample.s2_start[h] + k % n2h
    return i, j, offset


def comparison_levels(r1: Reports, r2: Reports, i, j, scen: Scenario) -> dict:
    lv = {"sex": (r1.sex[i] != r2.sex[j]).astype(np.int8)}
    d = r2.age[j] - r1.age[i]
    if scen.banded_age:
        lv["age"] = np.select([d == 0, d == 1, d == -1], [0, 1, 2], 3).astype(np.int8)
    else:
        lv["age"] = np.select(
            [(d == 0) | (d == 1), (d == -1) | (d == 2), (d == -2) | (d == 3), (d >= -6) & (d <= 7)],
            [0, 1, 2, 3],
            4,
        ).astype(np.int8)
    lv["rel"] = (r1.rel[i] != r2.rel[j]).astype(np.int8)
    if scen.names:
        lv["name"] = (r1.name[i] != r2.name[j]).astype(np.int8)
    return lv


@dataclass
class ScoringModel:
    scenario: Scenario
    m: dict
    u: dict
    weight: dict
    """Field -> integer milli-nat ``log(m/u)`` per level."""
    pi: float
    lam: float
    log_rho: int
    """Integer milli-nat log prior link factor."""

    def link_cost(self, levels: dict) -> np.ndarray:
        """Integer cost of each pair: ``-(log rho + sum_f log m_f/u_f)`` in milli-nats."""
        s = np.full(next(iter(levels.values())).shape, self.log_rho, dtype=np.int64)
        for f, lv in levels.items():
            s += self.weight[f][lv]
        return -s

    def describe(self) -> list[dict]:
        rows = []
        for f in self.weight:
            for lvl, w in enumerate(self.weight[f]):
                rows.append(
                    {"field": f, "level": lvl, "m": self.m[f][lvl], "u": self.u[f][lvl], "log_mu_nats": w / MILLI}
                )
        return rows


def train_scoring_model(pop: Population, scen: Scenario, seed: int, n_ea: int = 60, take: int = 12) -> ScoringModel:
    """Estimate m, u, pi and lambda on an independent validation sample."""
    rng = np.random.default_rng(seed)
    sample = draw_sample(pop, rng, n_ea=n_ea, take=take)
    r1, r2 = report(pop, sample, scen, rng)
    i, j, _ = pair_index(sample)
    lv = comparison_levels(r1, r2, i, j, scen)
    is_link = sample.true_link[i] == j
    m, u, weight = {}, {}, {}
    for f, x in lv.items():
        k = int(x.max()) + 1 if f != "age" else (4 if scen.banded_age else 5)
        cm = np.bincount(x[is_link], minlength=k) + 0.5
        cu = np.bincount(x[~is_link], minlength=k) + 0.5
        m[f] = cm / cm.sum()
        u[f] = cu / cu.sum()
        weight[f] = np.round(MILLI * np.log(m[f] / u[f])).astype(np.int64)
    pi = float((sample.true_link >= 0).mean())
    entrants = sample.s2_n.sum() - (sample.true_link >= 0).sum()
    lam = float(entrants / sample.n_households)
    rho = pi / ((1 - pi) * lam)
    return ScoringModel(scen, m, u, weight, pi, lam, int(round(MILLI * np.log(rho))))


__all__ = [
    "FEMALE",
    "MILLI",
    "SCENARIOS",
    "SCENARIO_BY_KEY",
    "Scenario",
    "Sample",
    "Reports",
    "ScoringModel",
    "draw_sample",
    "report",
    "pair_index",
    "comparison_levels",
    "train_scoring_model",
]

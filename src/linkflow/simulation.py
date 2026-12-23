"""Monte Carlo study: seven ways to link a panel, judged against the population.

For each replicate a fresh sample is drawn, identifiers are reported with
fresh error, every household block is linked, and gross-flow parameters are
estimated.  Labour-force states and working-age status are taken as observed
without error, so that every difference between methods is due to linkage.
The linkage strategies, after the oracle benchmark, are

``oracle``
    The true links (benchmark; unavailable in practice).
``lsa_roster``
    One minimum-cost matching from SciPy's assignment solver with records in
    roster order, which is what an analyst gets by default.  Ties are broken
    by the solver's internal order.
``lsa_random``
    The same, after shuffling the records, so ties are broken at random.
``forced_only``
    Keep only persons whose status is identical in *every* minimum-cost
    matching (forced links and forced non-links); drop the ambiguous ones.
``ties_mi``
    Multiple imputation over the minimum-cost matchings, drawn uniformly and
    exactly.  Propagates tie ambiguity only.
``post_mi``
    Multiple imputation from the exact Gibbs posterior over all partial
    matchings implied by the scoring model.  Propagates all linkage
    uncertainty that the identifiers can see.
``joint_mi``
    Multiple imputation from a joint posterior over links and quarterly
    transition matrices by urban/rural and youth/adult
    (:mod:`linkflow.joint`).
``joint_pooled``
    The same with one pooled transition matrix: a deliberately misspecified
    analysis model, to test robustness.

The identifier-based methods never look at labour-force states: using the
outcome to *choose* between candidate links would bias the flows being
measured.  The joint methods use the outcome only through a transition model
estimated together with the links, so that uncertainty about the links is
carried into the transition estimates.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from .estimators import PARAMS, FlowData, estimate, rubin, single
from .exact import analyse_block
from .joint import joint_gibbs, residual_components
from .matching import solve_assignment
from .population import Population, PopulationConfig, build_population
from .survey import MILLI, Scenario, ScoringModel, comparison_levels, draw_sample, pair_index, report

METHODS = (
    "oracle", "lsa_roster", "lsa_random", "forced_only", "ties_mi", "post_mi", "joint_mi", "joint_pooled",
)
CALIB_BINS = np.linspace(0.0, 1.0, 21)


@dataclass
class StudyDesign:
    n_ea: int = 24
    take: int = 12
    n_draws: int = 20
    burn: int = 30
    thin: int = 3


# --------------------------------------------------------------------------
# Population cache
# --------------------------------------------------------------------------


def save_population(pop: Population, path) -> None:
    arrays = {k: v for k, v in pop.__dict__.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(path, config=np.array([json.dumps(asdict(pop.config))]),
                        labels=np.array(pop.strata_labels), **arrays)


def load_population(path) -> Population:
    with np.load(path, allow_pickle=False) as z:
        cfg = PopulationConfig(**json.loads(str(z["config"][0])))
        fields = {k: z[k] for k in z.files if k not in ("config", "labels")}
        return Population(config=cfg, strata_labels=list(z["labels"]), **fields)


def get_population(path, config: PopulationConfig = PopulationConfig()) -> Population:
    from pathlib import Path

    p = Path(path)
    if p.exists():
        pop = load_population(p)
        if pop.config == config:
            return pop
    pop = build_population(config)
    p.parent.mkdir(parents=True, exist_ok=True)
    save_population(pop, p)
    return pop


# --------------------------------------------------------------------------
# One replicate
# --------------------------------------------------------------------------


def link_sample(pop: Population, scen: Scenario, model: ScoringModel, rng: np.random.Generator,
                design: StudyDesign):
    """Draw a sample, report identifiers and link every household with every method."""
    sample = draw_sample(pop, rng, design.n_ea, design.take)
    r1, r2 = report(pop, sample, scen, rng)
    i, j, off = pair_index(sample)
    cost = model.link_cost(comparison_levels(r1, r2, i, j, scen))

    n_p1 = sample.p1.size
    L = design.n_draws
    roster = np.full(n_p1, -1, dtype=np.int64)
    shuffled = np.full(n_p1, -1, dtype=np.int64)
    forced = np.ones(n_p1, dtype=bool)
    ties = np.full((L, n_p1), -1, dtype=np.int64)
    post = np.full((L, n_p1), -1, dtype=np.int64)
    link_prob_true = np.zeros(n_p1)  # posterior prob. of the true status
    block_count = np.ones(sample.n_households, dtype=np.int64)
    calib_pairs = []  # (prob, truth) for domain rows
    residuals = []  # uncertain components of blocks, for the joint model

    age1 = pop.p1_age[sample.p1]
    dom = (age1 >= 15) & (age1 <= 64)

    for h in range(sample.n_households):
        n1, n2 = int(sample.s1_n[h]), int(sample.s2_n[h])
        s1, s2 = int(sample.s1_start[h]), int(sample.s2_start[h])
        rows = slice(s1, s1 + n1)
        if n2 == 0:
            link_prob_true[rows] = 1.0  # everyone left: all rows unlinked in every method
            continue
        C = cost[off[h]: off[h] + n1 * n2].reshape(n1, n2)
        ba = analyse_block(C, scale=MILLI, rng=rng, n_draws=L)
        block_count[h] = ba.count

        if ba.count == 1:
            # The minimum-cost matching is unique, so every solver returns it.
            m = ba.tie_draws[0]
            roster[rows] = shuffled[rows] = np.where(m >= 0, s2 + m, -1)
        else:
            m = solve_assignment(C)
            roster[rows] = np.where(m >= 0, s2 + m, -1)
            perm = (rng.permutation(n1), rng.permutation(n2))
            m = solve_assignment(C, order=perm)
            shuffled[rows] = np.where(m >= 0, s2 + m, -1)
        forced[rows] = ba.row_forced
        ties[:, rows] = np.where(ba.tie_draws >= 0, s2 + ba.tie_draws, -1)
        post[:, rows] = np.where(ba.post_draws >= 0, s2 + ba.post_draws, -1)

        residuals += residual_components(C, ba, s1, s2, dom[rows], scale=MILLI)

        tl = sample.true_link[rows]
        P = np.hstack([ba.link_prob, ba.row_free_prob[:, None]])
        truth = np.zeros_like(P, dtype=bool)
        truth[np.arange(n1), np.where(tl >= 0, tl - s2, n2)] = True
        link_prob_true[rows] = P[truth]
        d = dom[rows]
        if d.any():
            calib_pairs.append((P[d].ravel(), truth[d].ravel()))

    probs = np.concatenate([c[0] for c in calib_pairs])
    truths = np.concatenate([c[1] for c in calib_pairs])
    # Joint linkage-and-transition model, with transitions by (urban, youth)
    # and, as a deliberately coarser alternative, one pooled matrix.
    lf1 = pop.p1_lf[sample.p1].astype(np.int64)
    lf2 = pop.p2_lf[sample.p2].astype(np.int64)
    urban = pop.hh_urban[sample.hh][sample.p1_hh].astype(np.int64)
    group = 2 * urban + (age1 < 25)
    jkw = dict(n_draws=L, burn=design.burn, thin=design.thin)
    joint = joint_gibbs(roster, residuals, dom, group, lf1, lf2, 4, rng, **jkw).draws
    pooled = joint_gibbs(roster, residuals, dom, np.zeros_like(group), lf1, lf2, 1, rng, **jkw).draws

    return dict(
        sample=sample, roster=roster, shuffled=shuffled, forced=forced, ties=ties, post=post,
        joint=joint, joint_pooled=pooled,
        link_prob_true=link_prob_true, block_count=block_count, dom=dom,
        calib=(probs, truths), n_residual=len(residuals),
    )


def run_replicate(pop: Population, scen: Scenario, model: ScoringModel, seed, design: StudyDesign,
                  truth: np.ndarray):
    rng = np.random.default_rng(seed)
    out = link_sample(pop, scen, model, rng, design)
    sample, dom = out["sample"], out["dom"]
    fd = FlowData.from_sample(pop, sample)
    tl = sample.true_link

    combos = {
        "oracle": single(*estimate(fd, tl), fd.df_com),
        "lsa_roster": single(*estimate(fd, out["roster"]), fd.df_com),
        "lsa_random": single(*estimate(fd, out["shuffled"]), fd.df_com),
        "forced_only": single(*estimate(fd, out["roster"], keep=out["forced"]), fd.df_com),
        "ties_mi": rubin(*estimate(fd, out["ties"]), fd.df_com),
        "post_mi": rubin(*estimate(fd, out["post"]), fd.df_com),
        "joint_mi": rubin(*estimate(fd, out["joint"]), fd.df_com),
        "joint_pooled": rubin(*estimate(fd, out["joint_pooled"]), fd.df_com),
    }
    rows = []
    for meth, cb in combos.items():
        lo, hi = cb.ci()
        for k, p in enumerate(PARAMS):
            rows.append(dict(
                scenario=scen.key, method=meth, param=p, est=cb.est[k], se=cb.se[k], df=cb.df[k],
                lo=lo[k], hi=hi[k], truth=truth[k], between=cb.between[k],
            ))

    # Diagnostics on working-age persons.
    def acc(links):
        links = np.atleast_2d(links)
        return float((links[:, dom] == tl[dom]).mean())

    bc = out["block_count"]
    diag = dict(
        scenario=scen.key,
        n_households=int(sample.n_households),
        n_domain=int(dom.sum()),
        share_blocks_tied=float((bc > 1).mean()),
        log10_optimal_matchings=float(np.log10(bc).sum()),
        share_domain_ambiguous=float((~out["forced"][dom]).mean()),
        acc_lsa_roster=acc(out["roster"]),
        acc_lsa_random=acc(out["shuffled"]),
        acc_forced_kept=float((out["roster"][dom & out["forced"]] == tl[dom & out["forced"]]).mean()),
        acc_ties=acc(out["ties"]),
        acc_post=acc(out["post"]),
        acc_joint=acc(out["joint"]),
        acc_joint_pooled=acc(out["joint_pooled"]),
        mean_post_prob_true=float(out["link_prob_true"][dom].mean()),
        n_residual_blocks=out["n_residual"],
    )
    probs, truths = out["calib"]
    b = np.clip(np.digitize(probs, CALIB_BINS) - 1, 0, CALIB_BINS.size - 2)
    calib = np.stack([
        np.bincount(b, minlength=CALIB_BINS.size - 1),
        np.bincount(b, weights=probs, minlength=CALIB_BINS.size - 1),
        np.bincount(b, weights=truths.astype(float), minlength=CALIB_BINS.size - 1),
    ])
    return rows, diag, calib


# --------------------------------------------------------------------------
# Anatomy of ambiguity: who ends up with a non-forced link?
# --------------------------------------------------------------------------


def anatomy(pop: Population, scen: Scenario, model: ScoringModel, seed, design: StudyDesign):
    """Per-person records for one large sample: characteristics and link status."""
    rng = np.random.default_rng(seed)
    out = link_sample(pop, scen, model, rng, design)
    s = out["sample"]
    p1 = s.p1
    dom = out["dom"]
    age = pop.p1_age[p1]
    sex = pop.p1_sex[p1]
    rel = pop.p1_rel[p1]
    hhl = s.p1_hh
    # same-sex co-resident within two years of age (excluding self)
    near = np.zeros(p1.size, dtype=bool)
    for h in range(s.n_households):
        idx = np.arange(s.s1_start[h], s.s1_start[h] + s.s1_n[h])
        if idx.size < 2:
            continue
        a, x = age[idx], sex[idx]
        close = (np.abs(a[:, None] - a[None, :]) <= 2) & (x[:, None] == x[None, :])
        np.fill_diagonal(close, False)
        near[idx] = close.any(axis=1)
    share = np.minimum(scen.heap_share * np.where(pop.hh_urban[s.hh][hhl], 1.0, 1.3), 0.95)
    return dict(
        scenario=scen.key,
        domain=dom,
        ambiguous=~out["forced"],
        twin=pop.p1_twin[p1] >= 0,
        near_same_sex=near,
        heaper=(pop.p1_uheap[p1] < share) & (age >= 15),
        rel=rel,
        age=age,
        hh_size=s.s1_n[hhl],
        stays=s.true_link >= 0,
        lsa_correct=out["roster"] == s.true_link,
        post_prob_true=out["link_prob_true"],
    )

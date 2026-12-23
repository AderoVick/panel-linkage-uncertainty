"""A synthetic finite population observed at two survey waves one quarter apart.

The population is stylised, not calibrated to any country.  It is built to
reproduce the household structures that make within-household linkage hard:
same-sex siblings close in age, twins, grandchildren, co-resident relatives,
births, deaths, moves and a change of household head.

Every person carries a true labour-force state (E employed, U unemployed,
N outside the labour force) at each wave; transitions follow quarterly
Markov matrices that differ for youth and for urban/rural areas.  Nothing in
this module is observed by the analyst: reported identifiers with error are
produced by :mod:`linkflow.survey`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HEAD, SPOUSE, CHILD, GRANDCHILD, PARENT, OTHER, NONREL = range(7)
N_REL = 7
E, U, N = 0, 1, 2
STATE_NAMES = ("E", "U", "N")
MALE, FEMALE = 0, 1

# Quarterly transition matrices, rows = state at wave 1 (E, U, N).
_TRANSITIONS = {
    ("urban", "youth"): [[0.86, 0.07, 0.07], [0.22, 0.55, 0.23], [0.06, 0.06, 0.88]],
    ("urban", "adult"): [[0.94, 0.03, 0.03], [0.24, 0.58, 0.18], [0.05, 0.04, 0.91]],
    ("rural", "youth"): [[0.88, 0.05, 0.07], [0.26, 0.50, 0.24], [0.07, 0.04, 0.89]],
    ("rural", "adult"): [[0.95, 0.02, 0.03], [0.30, 0.48, 0.22], [0.06, 0.03, 0.91]],
}


@dataclass(frozen=True)
class PopulationConfig:
    n_counties: int = 4
    eas_urban: int = 120
    eas_rural: int = 180
    hh_per_ea_urban: float = 110.0
    hh_per_ea_rural: float = 85.0
    name_pool: int = 250
    seed: int = 20261223


@dataclass
class Population:
    """Column store of households and of persons at each wave.

    Wave-1 persons are stored household by household in wave-1 roster order,
    wave-2 persons in wave-2 roster order.  ``p1_to2`` / ``p2_to1`` give the
    true cross-wave correspondence (``-1`` for leavers / entrants).
    """

    config: PopulationConfig
    # enumeration areas
    ea_stratum: np.ndarray
    ea_urban: np.ndarray
    ea_size: np.ndarray
    # households
    hh_ea: np.ndarray
    hh_start1: np.ndarray
    hh_n1: np.ndarray
    hh_start2: np.ndarray
    hh_n2: np.ndarray
    # wave-1 persons
    p1_hh: np.ndarray
    p1_sex: np.ndarray
    p1_age: np.ndarray
    p1_rel: np.ndarray
    p1_name: np.ndarray
    p1_uheap: np.ndarray
    p1_lf: np.ndarray
    p1_twin: np.ndarray
    p1_to2: np.ndarray
    # wave-2 persons
    p2_hh: np.ndarray
    p2_sex: np.ndarray
    p2_age: np.ndarray
    p2_rel: np.ndarray
    p2_name: np.ndarray
    p2_uheap: np.ndarray
    p2_lf: np.ndarray
    p2_to1: np.ndarray
    strata_labels: list = field(default_factory=list)

    @property
    def n_households(self) -> int:
        return self.hh_ea.size

    @property
    def hh_urban(self) -> np.ndarray:
        return self.ea_urban[self.hh_ea]

    def domain1(self) -> np.ndarray:
        """Working-age (15-64 at wave 1) persons."""
        return (self.p1_age >= 15) & (self.p1_age <= 64)

    def true_flows(self) -> np.ndarray:
        """3x3 population counts of (wave-1 state, wave-2 state) for stayers in the domain."""
        sel = self.domain1() & (self.p1_to2 >= 0)
        a = self.p1_lf[sel]
        b = self.p2_lf[self.p1_to2[sel]]
        flows = np.zeros((3, 3), dtype=np.int64)
        np.add.at(flows, (a, b), 1)
        return flows


# --------------------------------------------------------------------------
# Household composition
# --------------------------------------------------------------------------


def _clip_age(x):
    return int(min(max(round(x), 0), 95))


def _make_household(rng: np.random.Generator, urban: bool):
    """Return lists (sex, age, rel, twin_group) for one household at wave 1."""
    sex, age, rel, twin = [], [], [], []

    def add(s, a, r, t=-1):
        sex.append(s)
        age.append(_clip_age(a))
        rel.append(r)
        twin.append(t)

    head_female = rng.random() < (0.30 if urban else 0.38)
    head_age = 18 + rng.gamma(4.0, 6.0)
    add(FEMALE if head_female else MALE, head_age, HEAD)

    mother_age = head_age if head_female else None
    if rng.random() < (0.15 if head_female else 0.66):
        sp_age = head_age + rng.normal(5.0 if head_female else -5.0, 4.0)
        sp_age = max(sp_age, 16)
        add(MALE if head_female else FEMALE, sp_age, SPOUSE)
        if not head_female:
            mother_age = sp_age
    if mother_age is None:
        mother_age = head_age - 3

    # Children: births spaced through the mother's reproductive years.
    n_births = rng.poisson(2.1 if urban else 3.1)
    t = 18 + rng.gamma(2.0, 2.0)
    twin_id = 0
    for _ in range(n_births):
        child_age = mother_age - t
        if child_age < 0:
            break
        is_twin = rng.random() < 0.02
        n = 2 if is_twin else 1
        first_sex = MALE if rng.random() < 0.5 else FEMALE
        for k in range(n):
            if k == 1 and rng.random() < 0.35:
                s = first_sex  # identical twins share sex
            else:
                s = MALE if rng.random() < 0.5 else FEMALE
            if k == 0:
                first_sex = s
            stays_home = child_age < 18 or (child_age < 30 and rng.random() < 0.45) or rng.random() < 0.08
            if stays_home:
                add(s, child_age, CHILD, twin_id if is_twin else -1)
        if is_twin:
            twin_id += 1
        t += 1.4 + rng.gamma(2.0, 0.8)

    adult_children = sum(1 for a, r in zip(age, rel) if r == CHILD and a >= 18)
    if adult_children and rng.random() < 0.30:
        for _ in range(1 + (rng.random() < 0.4)):
            add(MALE if rng.random() < 0.5 else FEMALE, rng.uniform(0, 7), GRANDCHILD)

    if head_age < 52 and rng.random() < 0.06:
        add(FEMALE if rng.random() < 0.7 else MALE, head_age + 22 + rng.gamma(2.0, 3.0), PARENT)

    if rng.random() < 0.22:
        for _ in range(1 + (rng.random() < 0.35)):
            add(MALE if rng.random() < 0.5 else FEMALE, rng.uniform(6, 32), OTHER)

    if rng.random() < (0.06 if urban else 0.02):
        add(FEMALE if rng.random() < 0.8 else MALE, rng.uniform(16, 30), NONREL)

    if len(sex) > 14:  # cap very large households
        keep = sorted(range(len(sex)), key=lambda i: (rel[i] in (GRANDCHILD, OTHER, NONREL), i))[:14]
        keep.sort()
        sex, age, rel, twin = ([v[i] for i in keep] for v in (sex, age, rel, twin))
    return sex, age, rel, twin


def lf_probabilities(age, sex, urban, rel) -> np.ndarray:
    """Cross-sectional probabilities of (E, U, N) for working-age persons."""
    age = np.asarray(age)
    e = np.select(
        [age < 20, age < 25, age < 35, age < 55],
        [0.18, 0.48, 0.72, 0.80],
        0.66,
    ).astype(float)
    e = e * np.where(sex == FEMALE, np.where(urban, 0.82, 0.90), 1.0)
    e = e + np.where(urban, 0.0, 0.05) + np.where(rel == HEAD, 0.08, 0.0)
    e = np.clip(e, 0.02, 0.95)
    youth = age < 25
    u_share = np.where(urban, np.where(youth, 0.28, 0.12), np.where(youth, 0.12, 0.05))
    u = e * u_share / (1 - u_share)
    n = 1.0 - e - u
    short = n < 0.02
    if np.any(short):
        scale = (1.0 - 0.02) / (e + u)
        e = np.where(short, e * scale, e)
        u = np.where(short, u * scale, u)
        n = 1.0 - e - u
    return np.stack([e, u, n], axis=1)


def _draw_categorical(rng, probs):
    cum = probs.cumsum(axis=1)
    r = rng.random(probs.shape[0])[:, None]
    return (r > cum[:, :-1]).sum(axis=1)


def _roster_key(rng, rel, age, noise_p=0.2, noise_sd=2.5):
    """Roster position: head, spouse, children by descending age, ... with enumerator noise."""
    jitter = np.where(rng.random(age.size) < noise_p, rng.normal(0.0, noise_sd, age.size), 0.0)
    return rel * 1000.0 - (age + jitter)


# --------------------------------------------------------------------------
# Population builder
# --------------------------------------------------------------------------


def build_population(config: PopulationConfig = PopulationConfig()) -> Population:
    rng = np.random.default_rng(config.seed)

    # Enumeration areas and strata (county x urban/rural).
    ea_stratum, ea_urban, labels = [], [], []
    for c in range(config.n_counties):
        for urban in (True, False):
            s = len(labels)
            labels.append(f"county{c + 1}-{'urban' if urban else 'rural'}")
            n = config.eas_urban if urban else config.eas_rural
            ea_stratum += [s] * n
            ea_urban += [urban] * n
    ea_stratum = np.array(ea_stratum)
    ea_urban = np.array(ea_urban)
    mean_size = np.where(ea_urban, config.hh_per_ea_urban, config.hh_per_ea_rural)
    ea_size = np.maximum(rng.poisson(mean_size), 30)

    hh_ea = np.repeat(np.arange(ea_size.size), ea_size)
    n_hh = hh_ea.size
    hh_is_urban = ea_urban[hh_ea]

    # Wave-1 composition.
    sex, age, rel, twin, hh = [], [], [], [], []
    twin_offset = 0
    for h in range(n_hh):
        s, a, r, t = _make_household(rng, bool(hh_is_urban[h]))
        sex += s
        age += a
        rel += r
        twin += [(x + twin_offset) if x >= 0 else -1 for x in t]
        twin_offset += 1 + max(t) if max(t) >= 0 else 0
        hh += [h] * len(s)
    sex = np.array(sex, dtype=np.int8)
    age = np.array(age, dtype=np.int16)
    rel = np.array(rel, dtype=np.int8)
    twin = np.array(twin, dtype=np.int64)
    hh = np.array(hh, dtype=np.int64)
    n1 = sex.size
    urban1 = hh_is_urban[hh]

    # Names: Zipf-distributed tokens from sex-specific pools, distinct within household.
    pool = config.name_pool
    zipf = 1.0 / np.arange(1, pool + 1)
    zipf /= zipf.sum()
    name = _assign_names(rng, hh, sex, pool, zipf)

    uheap = rng.random(n1)

    lf1 = np.full(n1, -1, dtype=np.int8)
    wa = (age >= 15) & (age <= 64)
    lf1[wa] = _draw_categorical(rng, lf_probabilities(age[wa], sex[wa], urban1[wa], rel[wa]))

    # ---- Dynamics over one quarter ------------------------------------
    leave_p = np.select(
        [age < 15, age < 18, age < 30, age < 60], [0.008, 0.015, 0.045, 0.015], 0.02
    )
    leave_p = np.where(rel == HEAD, 0.01, leave_p)
    stays = rng.random(n1) >= leave_p
    age2_stay = age + (rng.random(n1) < 0.25)
    rel2_stay = rel.copy()

    # Head replacement where the head left.  Persons are generated household
    # by household, so ``hh`` is sorted and each household is a slice.
    cnt = np.bincount(hh, minlength=n_hh)
    first = np.r_[0, np.cumsum(cnt)[:-1]]
    for hp in np.flatnonzero((rel == HEAD) & ~stays):
        s0 = first[hh[hp]]
        idx = np.arange(s0, s0 + cnt[hh[hp]])
        remaining = idx[stays[idx]]
        if remaining.size == 0:
            continue
        sp = remaining[rel[remaining] == SPOUSE]
        if sp.size:
            new = sp[0]
        else:
            adults = remaining[age2_stay[remaining] >= 15]
            pick = adults if adults.size else remaining
            new = pick[np.argmax(age2_stay[pick])]
        new_was_child = rel[new] == CHILD
        rel2_stay[new] = HEAD
        for p in remaining:
            if p == new:
                continue
            if rel[p] == PARENT:
                rel2_stay[p] = OTHER
            elif new_was_child:
                if rel[p] == SPOUSE:
                    rel2_stay[p] = PARENT
                elif rel[p] == CHILD:
                    rel2_stay[p] = OTHER

    lf2_stay = np.full(n1, -1, dtype=np.int8)
    youth = age < 25
    for (area, grp), mat in _TRANSITIONS.items():
        sel = wa & stays & (urban1 == (area == "urban")) & (youth == (grp == "youth"))
        if sel.any():
            P = np.asarray(mat)[lf1[sel]]
            lf2_stay[sel] = _draw_categorical(rng, P)
    # Stayers who were outside the domain but are 15+ at wave 2.
    other = stays & ~wa & (age2_stay >= 15)
    if other.any():
        lf2_stay[other] = _draw_categorical(
            rng, lf_probabilities(np.minimum(age2_stay[other], 64), sex[other], urban1[other], rel2_stay[other])
        )

    # Entrants: births and in-movers.
    e_hh, e_sex, e_age, e_rel, e_name, e_uheap, e_lf = [], [], [], [], [], [], []
    class _UsedNames(dict):
        def __missing__(self, h):
            s0 = first[h]
            sl = slice(s0, s0 + cnt[h])
            val = set(zip(sex[sl].tolist(), name[sl].tolist()))
            self[h] = val
            return val

    used_names = _UsedNames()
    women = np.flatnonzero(stays & (sex == FEMALE) & (age >= 15) & (age <= 44))
    birth = women[rng.random(women.size) < np.where(urban1[women], 0.026, 0.034)]
    for m in birth:
        h = int(hh[m])
        r_mother = rel2_stay[m]
        r = CHILD if r_mother in (HEAD, SPOUSE) else GRANDCHILD if r_mother == CHILD else OTHER
        s = MALE if rng.random() < 0.5 else FEMALE
        e_hh.append(h), e_sex.append(s), e_age.append(0), e_rel.append(r)
        e_name.append(_fresh_name(rng, used_names[h], s, pool, zipf))
        e_uheap.append(rng.random()), e_lf.append(-1)
    has_stayer = np.zeros(n_hh, dtype=bool)
    has_stayer[hh[stays]] = True
    head_has_spouse = np.zeros(n_hh, dtype=bool)
    head_has_spouse[hh[stays & (rel2_stay == SPOUSE)]] = True
    head_sex = np.zeros(n_hh, dtype=np.int8)
    head_sex[hh[stays & (rel2_stay == HEAD)]] = sex[stays & (rel2_stay == HEAD)]
    movers = np.flatnonzero(has_stayer & (rng.random(n_hh) < 0.03))
    for h in movers:
        a = _clip_age(15 + rng.gamma(2.0, 6.0))
        if not head_has_spouse[h] and rng.random() < 0.4:
            r, s = SPOUSE, 1 - head_sex[h]
        else:
            r = OTHER if rng.random() < 0.6 else NONREL
            s = MALE if rng.random() < 0.5 else FEMALE
        e_hh.append(int(h)), e_sex.append(int(s)), e_age.append(a), e_rel.append(r)
        e_name.append(_fresh_name(rng, used_names[int(h)], int(s), pool, zipf))
        e_uheap.append(rng.random())
        e_lf.append(-2)  # filled below
    e_hh = np.array(e_hh, dtype=np.int64)
    e_sex = np.array(e_sex, dtype=np.int8)
    e_age = np.array(e_age, dtype=np.int16)
    e_rel = np.array(e_rel, dtype=np.int8)
    e_lf = np.array(e_lf, dtype=np.int8)
    fill = e_lf == -2
    if fill.any():
        e_lf[fill] = _draw_categorical(
            rng, lf_probabilities(np.minimum(e_age[fill], 64), e_sex[fill], hh_is_urban[e_hh[fill]], e_rel[fill])
        )
    e_lf[(e_age < 15)] = -1

    # ---- Wave rosters ----------------------------------------------------
    order1 = np.lexsort((_roster_key(rng, rel, age), hh))
    inv1 = np.empty(n1, dtype=np.int64)
    inv1[order1] = np.arange(n1)

    stay_idx = np.flatnonzero(stays)  # original wave-1 ids of stayers
    w2_hh = np.r_[hh[stay_idx], e_hh]
    w2_sex = np.r_[sex[stay_idx], e_sex]
    w2_age = np.r_[age2_stay[stay_idx], e_age].astype(np.int16)
    w2_rel = np.r_[rel2_stay[stay_idx], e_rel].astype(np.int8)
    w2_name = np.r_[name[stay_idx], np.array(e_name, dtype=np.int64)]
    w2_uheap = np.r_[uheap[stay_idx], np.array(e_uheap)]
    w2_lf = np.r_[lf2_stay[stay_idx], e_lf].astype(np.int8)
    w2_src = np.r_[stay_idx, np.full(e_hh.size, -1)]  # original wave-1 id
    order2 = np.lexsort((_roster_key(rng, w2_rel, w2_age), w2_hh))

    p2_src = w2_src[order2]
    p2_to1 = np.where(p2_src >= 0, inv1[np.maximum(p2_src, 0)], -1)
    p1_to2 = np.full(n1, -1, dtype=np.int64)
    p1_to2[p2_to1[p2_to1 >= 0]] = np.flatnonzero(p2_to1 >= 0)

    hh_n1 = np.bincount(hh, minlength=n_hh)
    hh_n2 = np.bincount(w2_hh, minlength=n_hh)
    hh_start1 = np.r_[0, np.cumsum(hh_n1)[:-1]]
    hh_start2 = np.r_[0, np.cumsum(hh_n2)[:-1]]

    return Population(
        config=config,
        ea_stratum=ea_stratum,
        ea_urban=ea_urban,
        ea_size=ea_size,
        hh_ea=hh_ea,
        hh_start1=hh_start1,
        hh_n1=hh_n1,
        hh_start2=hh_start2,
        hh_n2=hh_n2,
        p1_hh=hh[order1],
        p1_sex=sex[order1],
        p1_age=age[order1],
        p1_rel=rel[order1],
        p1_name=name[order1],
        p1_uheap=uheap[order1],
        p1_lf=lf1[order1],
        p1_twin=twin[order1],
        p1_to2=p1_to2,
        p2_hh=w2_hh[order2],
        p2_sex=w2_sex[order2],
        p2_age=w2_age[order2],
        p2_rel=w2_rel[order2],
        p2_name=w2_name[order2],
        p2_uheap=w2_uheap[order2],
        p2_lf=w2_lf[order2],
        p2_to1=p2_to1,
        strata_labels=labels,
    )


def _assign_names(rng, hh, sex, pool, zipf):
    """Zipf name tokens, redrawn until no two same-sex members of a household share one."""
    name = rng.choice(pool, size=hh.size, p=zipf)
    for _ in range(100):
        order = np.lexsort((name, sex, hh))
        dup_sorted = np.r_[
            False,
            (hh[order][1:] == hh[order][:-1])
            & (sex[order][1:] == sex[order][:-1])
            & (name[order][1:] == name[order][:-1]),
        ]
        dup = order[dup_sorted]
        if dup.size == 0:
            break
        name[dup] = rng.choice(pool, size=dup.size, p=zipf)
    return name


def _fresh_name(rng, used, s, pool, zipf):
    for _ in range(50):
        t = int(rng.choice(pool, p=zipf))
        if (s, t) not in used:
            used.add((s, t))
            return t
    return int(rng.integers(pool))

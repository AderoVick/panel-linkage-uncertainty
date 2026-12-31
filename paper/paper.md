---
title: "When the best match is not unique: record-linkage ambiguity and labour-force gross flows in panel household surveys"
author:
  - "Victor Odhiambo Adero"
  - "Happiness Atieno Otieno"
date: "23 December 2026"
---

# When the best match is not unique: record-linkage ambiguity and labour-force gross flows in panel household surveys

**Victor Odhiambo Adero** and **Happiness Atieno Otieno** · working paper, 23 December 2026

[Preprint DOI 10.13140/RG.2.2.11250.13760](https://doi.org/10.13140/RG.2.2.11250.13760) · [Zenodo archive](https://zenodo.org/records/25577861)

[Victor Odhiambo Adero](https://aderovick.github.io/portfolio/) · independent statistician

Code, data-generating process and every number in this paper: <https://github.com/AderoVick/panel-linkage-uncertainty>

## Abstract

Rotating panel household surveys estimate gross labour-force flows by linking each person's record at one quarter to the same person's record at the next. When names are withheld or ages are released only in bands, the link has to be made from sex, age and relationship to the household head. Inside one household these fields often fail to tell people apart: twins, brothers in the same five-year age band and heaped ages all create several equally good matchings. Standard practice keeps one minimum-cost matching and breaks ties silently.

This paper treats each household as a small linkage block and characterises its ambiguity exactly. Forced and possible links are found in polynomial time from the dual of the assignment problem and the strongly connected components of its equality subgraph. A subset dynamic programme counts every optimal matching, draws from them uniformly, and gives the exact Gibbs posterior over all partial matchings implied by a Fellegi–Sunter score.

In a simulation with 300 replicates of each of six identifier scenarios, each a two-stage sample of 2,304 households, about 23% of households have more than one minimum-cost matching when ages are released in five-year bands, and 5.4–5.8% of working-age people have a link that differs between them. Breaking these ties at random overstates churn by 9.5–9.9%, and nominal 95% intervals cover the truth in 39–40% of replicates. Multiple imputation of the links from the identifier-only posterior widens the intervals but leaves the bias almost unchanged (+9.8% to +10.0%, coverage 42%). A joint model that draws the links together with the transition matrices removes the bias (+0.1% to +0.3%) and restores nominal coverage (95–96%), and it does so even with a single pooled transition matrix.

**Keywords:** record linkage; panel surveys; gross flows; assignment problem; Bayesian data augmentation; multiple imputation; survey sampling.

## 1. Introduction

Quarterly labour-force surveys in many countries interview the same dwellings in consecutive quarters. The overlap gives gross flows: the share of employed people who become unemployed (the exit rate $p_{EU}$), the share of unemployed people who find work ($p_{UE}$), and the share of the working-age population whose state changes (churn). Gross flows are among the most informative labour-market statistics, and among the most fragile. Abowd and Zellner (1985) showed how classification error in the survey response inflates measured churn. This paper studies a second, less visible source of error, the link between the two records of the same person.

Inside a dwelling the link is usually made from roster information: sex, age, relationship to the head and, in internal files, first name. Public-use files often drop names and band ages into five-year groups to protect respondents. The information then often fails to separate people. Two brothers aged 21 and 23 fall in the same band with the same sex and relationship, and so do twins, and so do two adults whose ages are both reported as 30. A minimum-cost assignment still returns one answer, but which brother is linked to which record is decided by the solver's internal order. Nothing in the output says that the choice was arbitrary.

Linkage error biases analyses of linked data, typically toward independence between the linked variables (Neter, Maynes and Ramanathan 1965; Scheuren and Winkler 1993; Lahiri and Larsen 2005; Chambers 2009). For gross flows the consequence is concrete. Linking a person to the wrong household member pairs their wave-1 state with someone else's wave-2 state, so measured churn rises and staying rates fall. Bayesian approaches treat the links as unknown parameters (Tancredi and Liseo 2011; Sadinle 2017; Steorts, Hall and Fienberg 2016), and Gutman, Afendulis and Zaslavsky (2013) model the links jointly with the outcome of interest.

This paper makes four contributions.

1. **Exact characterisation of within-household ambiguity.** For each household block it computes the set of *forced* links (present in every minimum-cost matching) and *possible* links (present in at least one) in polynomial time. It also counts the optimal matchings exactly and samples them uniformly.
2. **Exact posterior sampling for small blocks.** A sum-product version of the same subset programme gives the exact Gibbs posterior over partial matchings implied by a Fellegi–Sunter score, its link marginals and an exact sampler.
3. **Evidence on what multiple imputation of the links can and cannot do.** Propagating linkage uncertainty with draws from the identifier-only posterior widens intervals but leaves the attenuation bias in place.
4. **A joint model that removes the bias.** Drawing links and transition matrices together removes the bias, and an open, tested implementation is provided.

## 2. Setting and notation

A household $h$ has $n_1$ roster records at wave 1 (rows $i$) and $n_2$ at wave 2 (columns $j$). Because people leave and enter, the true correspondence is a *partial matching* $M$: a set of row–column pairs in which every row and every column appears at most once. Unmatched rows are leavers and unmatched columns are entrants. Linkage is done household by household, because the panel follows dwellings and households are small.

For each pair the analyst observes a comparison vector $\gamma_{ij}$ with a level for each field:

- sex: agree or disagree;
- age: five levels for single-year age, four for five-year bands, from exact agreement allowing one birthday up to a large discrepancy;
- relationship to the head: agree or disagree;
- first name, when released: agree or disagree.

Under conditional independence the Fellegi–Sunter (1969) log-likelihood ratio of a pair is $\sum_f \log\{m_f(\gamma_{ijf})/u_f(\gamma_{ijf})\}$, with $m$ and $u$ the level probabilities among true links and among non-links.

**Prior over partial matchings.** Suppose each wave-1 member stays with probability $\pi$, independently, and the household gains a Poisson($\lambda$) number of entrants, placed at random positions in the wave-2 roster. For a matching with $k$ links,

$$
P(M, n_2 \mid n_1) = \pi^{k}(1-\pi)^{n_1-k}\, e^{-\lambda}\frac{\lambda^{n_2-k}}{(n_2-k)!}\cdot\frac{(n_2-k)!}{n_2!}
\;\propto\; \rho^{k}, \qquad \rho = \frac{\pi}{(1-\pi)\lambda},
$$

because the factorials cancel. The posterior over partial matchings is therefore a Gibbs distribution,

$$
P(M \mid \gamma) \propto \prod_{(i,j)\in M} \exp\{-c_{ij}\}, \qquad
c_{ij} = -\Big[\log\rho + \sum_f \log\frac{m_f(\gamma_{ijf})}{u_f(\gamma_{ijf})}\Big],
$$

and the maximum a posteriori linkage is a minimum-cost partial matching. Costs are stored as integers in milli-nats, so that ties are exact rather than an artefact of floating-point rounding.

## 3. Exact characterisation of ambiguity

**Forced and possible links in polynomial time.** Add a dummy column for each row and a dummy row for each column, so that "unlinked" becomes an assignment to a dummy. The minimum-cost partial matching is then a square assignment problem, solved with the shortest-augmenting-path algorithm (Kuhn 1955; Crouse 2016). Optimal dual potentials are obtained from Bellman–Ford shortest paths on the residual graph. The *equality subgraph* keeps the edges whose reduced cost is zero. An edge belongs to some minimum-cost matching exactly when it is in the computed matching or lies on an alternating cycle of the equality subgraph. Orienting matched edges one way and unmatched edges the other, this means the edge joins two vertices of the same strongly connected component (Régin 1994; Tassa 2012). A link is *forced* when it is the only possible edge at its row. The procedure is polynomial and works for blocks of any size.

**Counting and sampling.** Counting all perfect matchings is #P-complete in general (Valiant 1979), but household blocks are small. A dynamic programme over rows whose state is the set of columns already used computes the minimum total cost and, in the $(\min,+)$ semiring with multiplicities, the exact number of optimal matchings. It runs in $O(n_1 n_2 2^{\min(n_1,n_2)})$ time. A backward pass gives, for every link, the number of optimal matchings that contain it, and backward sampling draws optimal matchings uniformly. Replacing $(\min,+)$ by $(+,\times)$ on the weights $e^{-c_{ij}}$ gives the partition function, exact link marginals and an exact sampler for the Gibbs posterior above. Households with up to 150,000 partial matchings are enumerated directly. Both routes are checked against brute-force enumeration in the test suite.

![Figure 1. Forced and possible links in an illustrative household with ages in five-year bands. The two sons fall in the same band, so two minimum-cost matchings exist and each son's link has posterior probability 0.50. The exit of the head's mother and the birth of a grandchild are forced.](../figures/fig1_example_household.png)

## 4. Estimating gross flows

Every parameter is a ratio of weighted totals over linked working-age persons (aged 15–64 at wave 1). For example,

$$
\hat p_{EU} = \frac{\sum_i w_i\,\mathbb{1}[s_{1i}=E,\ s_{2,M(i)}=U]}{\sum_i w_i\,\mathbb{1}[s_{1i}=E]},
$$

where $M(i)$ is the record linked to $i$ and $w_i$ the design weight. Churn is the weighted share of linked working-age persons whose state differs between waves. Variances use Taylor linearisation with the ultimate-cluster approximation within strata (Wolter 2007). When a method produces $L$ plausible linkages, the estimates are combined with Rubin's (1987) rules and the Barnard and Rubin (1999) small-sample degrees of freedom.

## 5. Linkage methods compared

| Method | What it does |
|---|---|
| Oracle | True links: the benchmark, unavailable in practice. |
| Assignment, roster order | One minimum-cost matching from the assignment solver with records in roster order: the default an analyst gets. |
| Assignment, random tie-break | The same after shuffling the records, so that ties are broken at random. |
| Forced links only | Keeps only persons whose status (link or non-link) is the same in every minimum-cost matching. |
| MI over tied optima | $L=20$ minimum-cost matchings drawn uniformly and exactly. Propagates tie ambiguity only. |
| MI, identifier posterior | $L=20$ draws from the exact Gibbs posterior over all partial matchings. Propagates all uncertainty the identifiers can see. |
| MI, joint model | $L=20$ draws of the links from the joint model of Section 6. |
| MI, joint model (pooled) | The same with one transition matrix for everyone: a deliberately misspecified analysis model. |

None of the identifier-based methods looks at labour-force states. Choosing between candidate links *because* they produce a plausible transition would bias the flows being measured.

## 6. A joint model for links and transitions

Why does multiple imputation from the identifier posterior not remove the bias? It averages over plausible linkages but treats the wave-2 states of competing candidates as exchangeable. Each draw that picks the wrong brother pairs one brother's wave-1 state with the other brother's wave-2 state, and averaging such draws still pulls the estimated transition matrix toward independence. The remedy, following Gutman, Afendulis and Zaslavsky (2013), is to let the analysis model enter the posterior for the links.

Let $\theta_g$ be a $3\times 3$ quarterly transition matrix for domain group $g$ (urban or rural, by age under or over 25), and let $q$ be the distribution of wave-2 states among entrants. For a household,

$$
p(M, s_2 \mid s_1, \theta) \propto \prod_{j} q_{s_{2j}} \prod_{(i,j)\in M} \rho\,\frac{m(\gamma_{ij})}{u(\gamma_{ij})}\cdot\frac{\theta_{g(i)}[s_{1i}, s_{2j}]}{q_{s_{2j}}},
$$

so given $\theta$ the links are again a Gibbs distribution over partial matchings. Each link's log-weight gains $\log\theta_{g(i)}[s_{1i},s_{2j}] - \log q_{s_{2j}}$, which depends on that link only. The exact block samplers therefore still apply. Given the links, each row of $\theta_g$ has a conjugate Dirichlet posterior (uniform prior). Alternating the two steps is a data-augmentation Gibbs sampler (Tanner and Wong 1987). The outcome never *chooses* a link. It enters only through a model fitted jointly with the links, so uncertainty about the links propagates into the posterior for $\theta$.

Three exact reductions keep each sweep cheap.

1. Records whose identifier-only posterior puts more than $1-10^{-12}$ on one option are fixed.
2. Links with identifier-only marginal probability below $10^{-10}$ are pruned. The matching constraints act per row and per column, so the remaining distribution factorises over the connected components of the bipartite graph. Components without a working-age person are skipped.
3. In each remaining component the candidate matchings are enumerated once and merged when they agree on the working-age rows. They are then re-weighted at every sweep and sampled together with the Gumbel-max trick. Larger components fall back to the exact subset programme.

The sampler runs 30 burn-in sweeps and keeps every third of the next 60, giving $L=20$ linkages per sample.

## 7. Simulation design

**Population.** A synthetic population of 114,297 households and 422,771 persons (mean household size 3.70, of whom 255,749 are aged 15–64) in 1,200 enumeration areas, eight strata (four counties by urban and rural), observed at two waves one quarter apart. Households are generated with heads, spouses, children (2% twin births), grandchildren, parents, other relatives and non-relatives. Between waves people leave, die and are born, in-movers arrive, and heads are replaced when they leave: 98.4% of wave-1 members stay, and a household gains 0.059 entrants on average. Rosters list the head, the spouse, then children from oldest to youngest; at each wave the listing position of a fifth of people is perturbed, as when an interviewer lists a household in a different order. Labour-force states follow quarterly Markov matrices that differ for urban and rural areas and for people under 25. The population is stylised, not calibrated to any country. Its gross flows among the 250,475 working-age stayers are $p_{EU} = 0.0297$, $p_{UE} = 0.2494$ and churn $0.1055$.

**Sample.** In each stratum, 24 enumeration areas are drawn with probability proportional to size by systematic sampling, and 12 households by simple random sampling within each: 2,304 households per replicate, interviewed at both waves.

**Reporting error.** Identifiers are reported independently at each wave, as follows.

- Sex is misrecorded with probability 0.004.
- Relationship is misrecorded with probability 0.02.
- First names, when released, are misrecorded with probability 0.04.
- Single-year ages are off by one year, in either direction, with probability 0.12 for adults and 0.08 for children. A quarter of people also have a birthday between the waves.
- Age heaping is persistent: a person prone to heaping (15% of urban adults under *light* heaping, 45% under *heavy*, 1.3 times as many in rural areas) reports the nearest multiple of five with probability 0.85 at each wave.

The six scenarios cross three identifier sets with the two heaping levels:

- names with single-year age (an internal file);
- no names with single-year age;
- no names with five-year age bands (a typical public-use file).

The $m$ and $u$ probabilities, $\pi$ and $\lambda$ are estimated on an independent validation sample with known links.

**Replicates and measures.** 300 independent replicates per scenario. Relative bias, root mean squared error relative to the oracle, coverage of nominal 95% intervals and the ratio of the mean estimated standard error to the empirical standard deviation are reported, each with its Monte Carlo standard error (Morris, White and Crowther 2019). Labour-force states and working-age status are treated as observed without error, so every difference between methods is due to linkage.

## 8. Results

Monte Carlo standard errors are 0.22–0.26 percentage points for the relative bias of churn, about 0.5–0.6 points for the relative bias of $p_{EU}$ and $p_{UE}$, and 1.3 points for coverage near 95%. Figures 3 and 4 show them as bars.

### 8.1 How often the best match is not unique

**Table 1.** Linkage ambiguity among working-age people, mean over 300 replicates. The count of optimal linkages of a sample is the product of the household counts.

| Scenario | Households with tied optima | Working-age people with ambiguous status | Optimal linkages of one sample ($\log_{10}$) | Wrong link, random tie-break |
|---|---:|---:|---:|---:|
| Names · light heaping | 0.04% | 0.01% | 0.3 | 0.03% |
| Names · heavy heaping | 0.05% | 0.03% | 0.4 | 0.04% |
| No names · light heaping | 3.6% | 1.07% | 25.8 | 0.69% |
| No names · heavy heaping | 4.7% | 2.01% | 34.0 | 1.20% |
| Age bands · light heaping | 22.9% | 5.75% | 197.4 | 3.08% |
| Age bands · heavy heaping | 22.7% | 5.43% | 195.4 | 2.93% |

With names, ties are negligible: at most one household in 1,800 has more than one minimum-cost matching. Without names but with single-year ages, 3.6% of households (light heaping) and 4.7% (heavy heaping) have tied optima, and 1.1% and 2.0% of working-age people have a link that changes between them. With five-year age bands the share of households with ties rises to about 23%, and 5.4–5.8% of working-age people are ambiguous. A single sample of 2,304 households then has about $10^{196}$ equally good linkages. Heavy heaping adds ambiguity when single-year ages are released but makes little difference once ages are banded.

The ambiguous people are not a random subset. With age bands, 89–91% of them are children of the household head and most of the rest are other relatives; 82–84% are under 25, against 29–30% of all working-age people; one in ten is a twin; and they live in households of 5.7–5.8 people on average, against 4.3. A single assignment with random tie-breaks links 3.1% and 2.9% of working-age people to the wrong record (Figure 2).

![Figure 2. Left: share of working-age people whose link differs between minimum-cost matchings. Right: share given the wrong link by one assignment with random tie-breaks.](../figures/fig2_ambiguity.png)

### 8.2 What ties do to gross flows

**Table 2.** Churn: relative bias, root mean squared error relative to the oracle, and coverage of nominal 95% intervals.

| Method | No names, heavy heaping: bias | RMSE ÷ oracle | Coverage | Age bands, heavy heaping: bias | RMSE ÷ oracle | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Oracle (true links) | −0.3% | 1.00 | 92.3% | +0.4% | 1.00 | 96.0% |
| Assignment, roster order | +2.3% | 1.17 | 91.3% | +5.9% | 1.77 | 75.7% |
| Assignment, random tie-break | +3.6% | 1.33 | 88.0% | +9.9% | 2.63 | 39.3% |
| Forced links only | −0.3% | 1.01 | 93.3% | −0.7% | 1.06 | 94.0% |
| MI over tied optima | +3.6% | 1.33 | 89.0% | +9.8% | 2.59 | 42.7% |
| MI, identifier posterior | +3.8% | 1.37 | 87.7% | +10.0% | 2.63 | 42.3% |
| MI, joint model | −0.4% | 1.01 | 92.7% | +0.3% | 1.01 | 96.0% |
| MI, joint model (pooled) | −0.5% | 1.01 | 92.3% | +0.1% | 1.01 | 96.0% |

Churn is the most precisely estimated of the flows, so it shows linkage bias most clearly (Figure 3 and Table 2). With five-year bands and heavy heaping, a single assignment with random tie-breaks overstates churn by 9.9% of its true value. Its root mean squared error is 2.6 times the oracle's, and its 95% intervals cover the truth in 39% of replicates. The direction is the one the linkage literature predicts. A person's labour-force state is far more persistent from one quarter to the next than it is shared between two members of a household, so a wrong link manufactures a change of state much more often than it hides one. Without names but with single-year ages the same comparison gives +3.6% and 88% coverage. With names, every method is indistinguishable from the oracle.

The rates $p_{EU}$ and $p_{UE}$ are biased in the same direction, by 1–2% with age bands. They are estimated from smaller groups (the unemployed are a small share of the working-age population), so their sampling error is larger, and coverage stays near 95% for every method (Figure 4). Linkage bias is a problem first for the most precise estimates.

![Figure 3. Relative bias of the gross-flow estimates by linkage method and scenario. Dots: mean over 300 replicates; bars: ±2 Monte Carlo standard errors. Note the wider axis for churn.](../figures/fig3_bias.png)

![Figure 4. Coverage of nominal 95% intervals. The dashed line marks 95%.](../figures/fig4_coverage.png)

### 8.3 Propagating linkage uncertainty is not enough

Multiple imputation over the tied optima, and multiple imputation from the identifier-only posterior, do what they promise: they carry the linkage uncertainty into the variance. With age bands and heavy heaping, their intervals for churn are 13% wider than the oracle's (mean width 0.0192 against 0.0171). But they leave the bias in place (+9.8% and +10.0%), so coverage is only 42–44% across the two age-band scenarios.

The posterior itself is not at fault. Its link probabilities are close to calibrated (Figure 5). Most uncertain links are exact two-way or three-way ties with probability 1/2 or 1/3, and in the age-band scenarios 49.9% and 33.1–33.3% of them are the true link. Sparser probability bins depart from the diagonal by up to about 0.25 in either direction. The problem is structural. Each imputed linkage pairs records without regard to the states they carry, so every imputation, and therefore their average, is pulled toward independence between the two waves.

![Figure 5. Calibration of the identifier-only posterior link probabilities: candidate links of working-age people, binned in steps of 0.05 (bins with at least 30 links). Exact ties at 1/2 and 1/3 hold most of the uncertain links and lie on the diagonal; sparse bins are noisier.](../figures/fig5_calibration.png)

### 8.4 Roster order and forced links

Breaking ties in roster order does better than breaking them at random (+5.6% and +5.9%, coverage 75–76%) because rosters list children from oldest to youngest at both waves, which carries age information that the released bands do not. How well this works in a real survey depends on how consistently interviewers list household members, and that cannot be checked from the released data.

Keeping only people whose status is the same in every minimum-cost matching removes the bias in churn (−1.0% and −0.7% with age bands) and gives nominal coverage, at a small cost in precision (root mean squared error 1.04–1.06 times the oracle's). Dropping the ambiguous people is not free, though. They are mostly young adult children, who lose jobs more often than older adults. Without them $p_{EU}$ is understated by 1.7–1.8% with age bands, and by 1.9% with single-year ages under heavy heaping. The selection bias is small here because ambiguity is only weakly related to the transitions being measured. It would be larger in a population where it is not.

### 8.5 The joint model removes the bias

Drawing the links together with the transition matrices removes the bias in every scenario. For churn the joint model's estimates are within 0.2 percentage points of the oracle's relative bias (+0.1% and +0.3% with age bands, −0.1% and −0.4% without names), with root mean squared error 0.99–1.01 times the oracle's. Coverage is 92.7–96.3%, matching the oracle's 92.3–96.0% in the same scenarios. The intervals are almost exactly as wide as the oracle's (0.0171), because once the transition model has resolved the ambiguity that matters for the flows, little between-imputation variance remains. Replacing the four transition matrices by a single pooled one gives the same results (−0.5% to +0.1%), so the correction does not depend on getting the transition model exactly right, at least for misspecification of this kind.

The joint model's links are not more accurate than roster order. A joint-model draw links 97.8% and 98.0% of working-age people correctly with age bands, against 98.3% for roster order, yet roster order leaves a 6% bias and the joint model none. What differs is where the errors fall. When two candidates carry the same states in both waves, the transition model cannot separate them and the draw is a coin flip, but whichever is chosen, the flows are unchanged. When their states differ, the transition matrix favours the pairing that implies the more common transition, which is usually the true one. Link accuracy is therefore a poor guide to the accuracy of the flows estimated from the links.

**Variance estimation.** Across all methods and scenarios the mean estimated standard error is 0.90–1.14 times the empirical standard deviation of the estimates. The oracle's own coverage ranges from 91% to 97%. Departures of that size come from the linearised variance estimator with 24 clusters per stratum and from Monte Carlo error, not from linkage.

## 9. Discussion

The first lesson is diagnostic. Whether a linked panel has a linkage problem can be read off the data before any flow is estimated. Forced and possible links take polynomial time to compute, and the share of people with ambiguous status is a one-line summary that could be published alongside every linked estimate. In this study that share ranged from 0.01% with names to 5.8% with age bands, and the bias in churn tracked it closely.

The second lesson is that propagating linkage uncertainty is not the same as removing linkage bias. Multiple imputation from a well-calibrated linkage posterior is the standard recommendation, and it does widen the intervals. But for statistics that compare two records of the same person, the imputed links are wrong in a systematic direction, and averaging over them keeps the bias. The joint model works because the analysis model is allowed to inform the links, with uncertainty about both carried through one posterior. The outcome never picks a link after the fact. Restricting the analysis to forced links is a useful sensitivity check, but it selects the sample, here toward older people in smaller households.

Third, the problem largely disappears when the data carry enough to tell household members apart. Releasing a person line number that persists across waves, or even a coded indicator of first-name agreement between waves, would remove almost all of the ambiguity studied here at little disclosure cost. Five-year age bands without such an indicator are the worst case.

The study has limitations. The population is synthetic and stylised. Identifier errors are independent between waves except for age heaping, while real proxy reports are likely to be correlated. Labour-force states are taken as observed without error, although classification error is a well-documented source of spurious flows (Abowd and Zellner 1985); a misclassification layer could be added to the joint model's transition step. The joint model assumes transitions are independent across household members given the group-specific matrices. The pooled analysis shows robustness to one kind of misspecification, but a model that ignores strong within-household correlation in transitions has not been tested. Finally, exact enumeration is feasible because households are small; larger blocks would need the subset programme or approximate samplers.

Natural extensions are chains of links over several waves, in which a tie in one quarter interacts with ties in the next, and linkage that combines roster information with callback or re-contact data to resolve the hardest cases.

## Reproducibility

Everything in this paper is produced by the code in the repository:

```bash
pip install -e ".[test]"
pytest                                   # exact algorithms checked against brute force
python experiments/run_study.py --reps 300 --workers 8
python experiments/build_site.py         # this paper and the website, from results/
```

The published run took 107 minutes on nine worker processes. It writes `results/summary.csv`, `results/summary_tables.md`, `results/key_numbers.json` and the figures. Random seeds are fixed (`numpy.random.SeedSequence`), and the population is rebuilt deterministically from its configuration.

## References

- Abowd, J. M., & Zellner, A. (1985). Estimating gross labor-force flows. *Journal of Business & Economic Statistics*, 3(3), 254–283.
- Barnard, J., & Rubin, D. B. (1999). Small-sample degrees of freedom with multiple imputation. *Biometrika*, 86(4), 948–955.
- Chambers, R. (2009). Regression analysis of probability-linked data. *Official Statistics Research Series*, 4. Statistics New Zealand.
- Crouse, D. F. (2016). On implementing 2D rectangular assignment algorithms. *IEEE Transactions on Aerospace and Electronic Systems*, 52(4), 1679–1696.
- Fellegi, I. P., & Sunter, A. B. (1969). A theory for record linkage. *Journal of the American Statistical Association*, 64(328), 1183–1210.
- Gutman, R., Afendulis, C. C., & Zaslavsky, A. M. (2013). A Bayesian procedure for file linking to analyze end-of-life medical costs. *Journal of the American Statistical Association*, 108(501), 34–47.
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, 2(1–2), 83–97.
- Lahiri, P., & Larsen, M. D. (2005). Regression analysis with linked data. *Journal of the American Statistical Association*, 100(469), 222–230.
- Morris, T. P., White, I. R., & Crowther, M. J. (2019). Using simulation studies to evaluate statistical methods. *Statistics in Medicine*, 38(11), 2074–2102.
- Neter, J., Maynes, E. S., & Ramanathan, R. (1965). The effect of mismatching on the measurement of response errors. *Journal of the American Statistical Association*, 60(312), 1005–1027.
- Régin, J.-C. (1994). A filtering algorithm for constraints of difference in CSPs. *Proceedings of the Twelfth National Conference on Artificial Intelligence (AAAI-94)*, 362–367.
- Rubin, D. B. (1987). *Multiple Imputation for Nonresponse in Surveys*. Wiley.
- Sadinle, M. (2017). Bayesian estimation of bipartite matchings for record linkage. *Journal of the American Statistical Association*, 112(518), 600–612.
- Scheuren, F., & Winkler, W. E. (1993). Regression analysis of data files that are computer matched. *Survey Methodology*, 19(1), 39–58.
- Steorts, R. C., Hall, R., & Fienberg, S. E. (2016). A Bayesian approach to graphical record linkage and deduplication. *Journal of the American Statistical Association*, 111(516), 1660–1672.
- Tancredi, A., & Liseo, B. (2011). A hierarchical Bayesian approach to record linkage and population size problems. *The Annals of Applied Statistics*, 5(2B), 1553–1585.
- Tanner, M. A., & Wong, W. H. (1987). The calculation of posterior distributions by data augmentation. *Journal of the American Statistical Association*, 82(398), 528–540.
- Tassa, T. (2012). Finding all maximally-matchable edges in a bipartite graph. *Theoretical Computer Science*, 423, 50–58.
- Valiant, L. G. (1979). The complexity of computing the permanent. *Theoretical Computer Science*, 8(2), 189–201.
- Wolter, K. M. (2007). *Introduction to Variance Estimation* (2nd ed.). Springer.

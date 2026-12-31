# When the best match is not unique

**Record-linkage ambiguity and labour-force gross flows in panel household surveys**

[![tests](https://github.com/AderoVick/panel-linkage-uncertainty/actions/workflows/tests.yml/badge.svg)](https://github.com/AderoVick/panel-linkage-uncertainty/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

[Read the paper](https://aderovick.github.io/panel-linkage-uncertainty/paper.html) · [Overview and interactive demo](https://aderovick.github.io/panel-linkage-uncertainty/) · [PDF](https://aderovick.github.io/panel-linkage-uncertainty/paper.pdf)

**Victor Odhiambo Adero** and **Happiness Atieno Otieno** · working paper, 23 December 2026

[Preprint DOI 10.13140/RG.2.2.11250.13760](https://doi.org/10.13140/RG.2.2.11250.13760) · [Zenodo archive](https://zenodo.org/records/25577861) · [Download BibTeX](https://aderovick.github.io/panel-linkage-uncertainty/citation.bib)

[Victor Odhiambo Adero](https://aderovick.github.io/portfolio/) · independent statistician

---

Rotating panel surveys measure labour-market flows (how many employed people lose their job, how many unemployed people find one) by linking each person's record in one quarter to the same person's record in the next. Without names, and with ages released in five-year bands, the link has to come from sex, age and relationship to the household head. Inside a household that often fails to tell people apart: twins, brothers in the same age band and rounded ages all produce several equally good matchings. Standard practice keeps one and breaks the tie silently.

This repository characterises that ambiguity **exactly**, shows what it does to gross-flow estimates, and fixes it.

## Key findings

From 300 Monte Carlo replicates of each of six identifier scenarios, each a stratified two-stage sample of 2,304 households from a synthetic population of 114,297 households:

| | Names, single-year age | No names, single-year age | No names, 5-year age bands |
|---|---:|---:|---:|
| Households with more than one minimum-cost matching | 0.04–0.05% | 3.6–4.7% | 22.7–22.9% |
| Working-age people with ambiguous links | 0.01–0.03% | 1.1–2.0% | 5.4–5.8% |
| Churn bias, one assignment with random tie-breaks | −0.1% to +0.1% | +2.1% to +3.6% | +9.5% to +9.9% |
| Churn bias, multiple imputation from the linkage posterior | −0.1% to +0.1% | +2.2% to +3.8% | +9.8% to +10.0% |
| Churn bias, **joint model** | −0.2% to 0.0% | −0.4% to −0.1% | +0.1% to +0.3% |
| 95% interval coverage: random tie-break → joint model | 95% → 95% | 88–94% → 93–96% | 39–40% → 95–96% |

Ranges span light and heavy age heaping. The oracle with true links has −0.3% to +0.4% bias and 92–96% coverage in the same scenarios.

- **Ties are common and not random.** With five-year age bands, almost a quarter of households have tied optimal matchings. The ambiguous people are mostly young adult children: 82–84% are under 25 and one in ten is a twin.
- **Wrong links inflate churn**, because a person's state is far more persistent than it is shared between household members. With age bands, the random tie-break overstates churn by about 10% and its intervals cover the truth 39–40% of the time.
- **Propagating uncertainty is not enough.** Multiple imputation from a calibrated, identifier-only posterior widens the intervals by 13% but leaves the bias.
- **The joint model fixes it.** Drawing links and transition matrices together removes the bias in every scenario, even with a deliberately misspecified, pooled transition matrix. Its links are *not* more accurate than roster order's (97.8–98.0% against 98.3% correct), but its errors fall where they leave the flows unchanged.

![Figure 3: relative bias of gross-flow estimates by method and scenario](figures/fig3_bias.png)

![Figure 1: forced and possible links in an illustrative household](figures/fig1_example_household.png)

## What is in the package

`linkflow` is a small, tested Python package (NumPy, SciPy, pandas).

| Module | What it does |
|---|---|
| `linkflow.matching` | Minimum-cost partial matching via an augmented square assignment; **forced and possible links in polynomial time** from Bellman–Ford duals, the equality subgraph and its strongly connected components (Régin 1994; Tassa 2012). |
| `linkflow.exact` | Subset dynamic programme in the (min,+) semiring that **counts every optimal matching** and samples them uniformly; the (+,×) version gives the **exact Gibbs posterior** over partial matchings, its link marginals and an exact sampler. |
| `linkflow.joint` | **Joint Bayesian model of links and transitions** (data augmentation after Gutman, Afendulis and Zaslavsky 2013), with exact reductions: fixing near-certain records, pruning, splitting into connected components and Gumbel-max sampling of enumerated components. |
| `linkflow.population`, `survey`, `simulation` | Synthetic two-wave population, stratified PPS cluster sample, identifier reporting error (age heaping, misrecorded fields), Fellegi–Sunter scoring trained on a validation sample. |
| `linkflow.estimators` | Ratio estimators of p_EU, p_UE and churn; ultimate-cluster linearised variances; Rubin's rules with Barnard–Rubin degrees of freedom. |
| `linkflow.report` | Monte Carlo summaries with Monte Carlo standard errors, tables and figures. |

Every exact algorithm is checked against brute-force enumeration in `tests/`.

## Quick start

```bash
git clone https://github.com/AderoVick/panel-linkage-uncertainty.git
cd panel-linkage-uncertainty
python -m pip install -e ".[test]"
python -m pytest -q                 # exact algorithms against brute force
python experiments/smoke_test.py    # one small replicate of every scenario
```

### Ambiguity in one household

```python
import numpy as np
from linkflow.exact import optimal_matchings, posterior_matchings
from linkflow.matching import link_status

# Wave-1 rows: father, son A, son B, grandmother.
# Wave-2 columns: father, son, son, newborn.
# Link costs in milli-nats (negative = evidence for a link); leaving a
# record unlinked costs 0. The two sons share sex, relationship and age band.
C = np.array([
    [-12000,  9000,  9000, 9000],
    [  9000, -7000, -7000, 9000],
    [  9000, -7000, -7000, 9000],
    [  9000,  9000,  9000, 9000],
])

status = link_status(C)                 # polynomial time
status.is_unique                        # False
status.forced                           # only father -> father is forced

om = optimal_matchings(C)               # exact counts
om.count                                # 2
om.sample(np.random.default_rng(1), size=3)   # uniform draws, -1 = unlinked

post = posterior_matchings(-C / 1000)   # exact Gibbs posterior
post.link_prob.round(3)                 # each son 0.5 / 0.5
post.row_free_prob.round(3)             # grandmother left: 1.0
```

## Reproducing the study

```bash
python experiments/run_study.py --reps 300 --workers 8   # resumable checkpoint
python -m pip install -e ".[site]"                       # markdown and pypdf, for the site build
python experiments/build_site.py                         # paper, PDF and website into docs/
```

The PDF (`docs/paper.pdf`) is printed from the paper page by `experiments/build_pdf.py`, which needs Edge or Chrome and a network connection for MathJax. Pass `--no-pdf` to `build_site.py` to skip it.

The study writes `results/summary.csv`, `results/summary_tables.md`, `results/key_numbers.json`, `results/diagnostics_summary.csv`, `results/calibration.csv` and the figures in `figures/`. Seeds are fixed with `numpy.random.SeedSequence` and the population is rebuilt deterministically, so a rerun reproduces every number. The published run (1,800 replicates) took 107 minutes on nine worker processes.

## Repository layout

```
src/linkflow/        the package
tests/               brute-force checks of the exact algorithms and the joint sampler
experiments/         run_study.py (Monte Carlo study), smoke_test.py, build_site.py, build_pdf.py
results/             replicate-level results and summaries from the published run
figures/             figures used in the paper and on the website
paper/paper.md       the working paper (rendered at the project website)
site/                website templates and the in-browser demo
docs/                the built website served by GitHub Pages
```

## Citing

```bibtex
@misc{odhiambo2026linkage,
  author       = {Adero, Victor Odhiambo and Otieno, Happiness Atieno},
  title        = {When the best match is not unique: record-linkage ambiguity and
                  labour-force gross flows in panel household surveys},
  year         = {2026},
  howpublished = {Working paper},
  doi          = {10.13140/RG.2.2.11250.13760},
  url          = {https://aderovick.github.io/panel-linkage-uncertainty/paper.html}
}
```

See also [`CITATION.cff`](CITATION.cff).

## Licence

Code: MIT. Paper text and figures: CC BY 4.0. The population is synthetic and stylised; it is not calibrated to any country and contains no real person's data.

# 05 - Findings, differences from the paper, assumptions

Living document: updated after every phase.

## 1. Replication results so far (real data, seed 0)

Paper-style protocol (features chosen on all drives, then 3-fold CV x 10):

| Features | Model | Accuracy | FPR | FDR |
|---|---|---|---|---|
| all 24 | NB | 82.7% | 10.4% | 64.3% |
| all 24 | SVM | 78.1% | 3.6% | 29.1% |
| GA (1: #187) | NB | 82.0% | 0.8% | 35.8% |
| GA (1: #187) | SVM | 78.6% | 0.4% | 22.2% |
| GA + tier 2 (1) | NB / SVM | same as GA | | |

Paper, for comparison (Table 3): all 42 NB 86.98% / FPR 1.03% / FDR 55.2%; GA (12) NB 92.0% / 0.92% / 72.0%;
GA + tier 2 (9) NB **99.01% / 0.24% / 98.4%**.

What matches: on all features we land in the same place as the paper (NB 83% vs 87% accuracy, FDR 64% vs 55%), and SVM
is worse than NB at catching failures in both. What does not: the GA step.

## 2. Key finding: the paper's fitness picks one feature

Implemented exactly as written (eq. 5-10), the fitness is minimized by **a single attribute, #187 (Reported
Uncorrectable Errors)**, fitness 0.811. This holds for every seed and every variant we tried: raw values, z-scored values,
and Backblaze's normalized values. The paper's own 12 attributes score **0.955**, i.e. worse under the paper's own formula.

Why:
- Adding a feature adds its spread to every within-class distance, but only adds to the between-centre distance if the
  failed and healthy means differ a lot on it. So the ratio rewards small subsets; one very good feature wins.
- Constant columns change nothing: Spin-Up Time (#3) and Spin Retry Count (#10) are 0 on every drive in our data, so a GA
  can keep or drop them at no cost. **The paper's GA kept both, and its tier 2 then removed both, plus #187.** Their 12
  attributes therefore look like an unconverged GA carrying harmless bits, not the minimum of the fitness.

What it means for the slides: we reproduce the paper's data and baseline closely, but its 12 -> 9 features and 99%
accuracy cannot be reproduced with the method as described. This is the honest headline, and we can show why with numbers.

## 3. Tier 2 behaves oddly on SMART counters

Error counters are 0 on most drives, including about half of the failed ones; a few failed drives have huge counts. That
pulls the failed mean far from 0, so a typical failed drive (still at 0) is *closer to the healthy mean*. Result: the most
useful error counters get low significance scores (#187: 0.15, #197: 0.11, #5: 0.14), while #189 and #191 score ~0.95
because failed drives have *lower* values on them. The score follows the paper's definition; this is a property of the
definition on skewed data.

## 4. Where we differ from the paper, and why

| Topic | Paper | Ours | Reason |
|---|---|---|---|
| attributes | 42 | 24 | only 24 are reported by most drives (`04-data.md`) |
| drives | 565 + 1,500 | 561 + 1,500 | same cleaning rules; small difference in details |
| NB | MATLAB `mvmn` | 10 quantile bins + CategoricalNB | closest sklearn equivalent |
| software | MATLAB (implied) | Python / NumPy / scikit-learn | |
| repeats | none reported | extension runs 30 seeds | metaheuristics are random; the GWO paper uses 30 runs |

## 5. Assumptions (details the paper does not give)

| Detail | Our choice |
|---|---|
| feature scaling inside the fitness | z-score by default; raw available (`--raw-fitness`). Does not change the result above. |
| GA crossover | two-point, rate 0.8 |
| GA mutation | bit flip, rate 1 / n_features |
| GA stopping | fixed 80 generations (paper: "up to 80" or until the fitness stops improving) |
| significance threshold | 0.5 |
| which day for a healthy drive | one random usable day |
| which day for a failed drive | the failure day |
| SVM settings | RBF kernel, C = 1, gamma = "scale" |
| PSO | w = 0.7, c1 = c2 = 1.5, velocity clipped to +-4 |
| GWO binarization | sigmoid(10(x - 0.5)) vs a random number, Emary et al. 2016 style |

## 6. Open decision (extension)

Because the paper's fitness collapses to one feature, comparing GA / PSO / GWO on it mostly measures who finds #187
fastest. Proposal: keep that comparison (it is fair and cheap), and add a second, classifier-based fitness from Emary et al.
2016: `0.99 x classification error + 0.01 x (features kept / all features)`, so the optimizers compete on a problem where
the answer is not trivial.

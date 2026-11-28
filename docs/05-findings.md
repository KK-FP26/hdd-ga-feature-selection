# 05 - Findings, differences from the paper, assumptions

Living document: updated after every phase. Every number here comes from a script in `experiments/` and can be
regenerated (see "Reproduce" at the bottom).

## Headlines

1. **Our data matches the paper's**: same period (Jan-Sep 2015), same cleaning rules, 561 + 1,500 drives vs their 565 + 1,500.
2. **The paper's fitness, implemented exactly, does not give the paper's features.** Its minimum is essentially one
   attribute, #187 Reported Uncorrectable Errors. With it, Naive Bayes catches only ~36% of failing drives, against
   ~64% with all 24 attributes. The paper's reported 99% accuracy cannot be reproduced with the method as described.
3. **The paper's own feature lists, applied to our data:** their 12 GA attributes do well (NB 86.8% accuracy, 65% FDR),
   but their final 9 do *worse* (82.4%, 53% FDR), because tier 2 removes #187, the most useful attribute in our data.
4. **Extension: with a classifier-based fitness, GA, PSO and GWO all find ~7-attribute subsets that beat all 24 attributes
   on drives they never saw** (accuracy 82.5% -> 87.4%, false alarms 10.4% -> 5.0%, detection 63.6% -> 67%), with up to
   2.5x faster Naive Bayes predictions.
5. **The choice of fitness matters far more than the choice of optimizer.** On the classifier fitness, GA is the most
   consistent, GWO converges fastest, PSO is slowest; but on unseen drives their masks perform the same.

## 1. Replication (real data, paper-style protocol: features chosen on all drives, then 3-fold CV x 10)

`python experiments/run_replication.py`

| Features | Model | Accuracy | FPR | FDR |
|---|---|---|---|---|
| all 24 | NB | 82.7% | 10.4% | 64.3% |
| all 24 | SVM | 78.1% | 3.6% | 29.1% |
| our GA (1: #187) | NB | 82.0% | 0.8% | 35.8% |
| our GA (1: #187) | SVM | 78.6% | 0.4% | 22.2% |
| our GA + tier 2 (1) | NB / SVM | same as GA | | |
| paper's GA list (12) | NB | **86.8%** | 5.1% | **65.4%** |
| paper's GA list (12) | SVM | 78.5% | 3.7% | 31.0% |
| paper's final list (9) | NB | 82.4% | 6.7% | 53.2% |
| paper's final list (9) | SVM | 77.4% | 3.9% | 27.4% |

Leakage-free version (GA + tier 2 re-run inside each training fold): NB 81.9% / FPR 0.4% / FDR 34.4%, i.e. the same
story; with a one-feature mask there is little room for leakage to inflate anything.

Paper, Table 3, for comparison: all 42 NB 86.98% / FPR 1.03% / FDR 55.2%; GA (12) NB 92.0% / 0.92% / 72.0%;
GA + tier 2 (9) NB **99.01% / 0.24% / 98.4%**.

What matches the paper: the all-features baseline (NB 83% vs their 87% accuracy, FDR 64% vs 55%); the paper's 12 GA
attributes beating all attributes (87% vs 83% here, 92% vs 87% there); SVM detecting failures much worse than NB
(27-31% FDR here, 40-44% there). What does not: our GA's output, and the tier-2 improvement to 99%.

## 2. Why the paper's fitness picks one feature

Implemented exactly as written (eq. 5-10), the fitness is minimized by #187 alone (0.811 on all drives); this holds for
every seed and every variant we tried: raw values, z-scored values, and Backblaze's normalized values. The paper's own 12
attributes score 0.955, worse under the paper's own formula.

- Adding a feature adds its spread to every within-class distance, but only adds to the between-centre distance if the
  failed and healthy means differ a lot on it. So the ratio rewards small subsets; one very good feature wins.
- Constant columns change nothing. Spin-Up Time (#3) and Spin Retry Count (#10) are 0 on every drive in our data, so an
  optimizer can keep or drop them for free. In the extension, GA and GWO keep #187 in 100% of runs and carry #3 / #10 along
  in 60-70% of runs (selection-frequency chart in section 4). **The paper's GA output contains #3, #10 and #187, and its tier 2
  then removed exactly those three.** This is what you would see if their GA found the same #187 optimum plus harmless
  constant bits and stopped early with some other bits still on; we cannot prove it without their code.

## 3. Tier 2 behaves oddly on SMART counters

Error counters are 0 on most drives, including about half of the failed ones; a few failed drives have huge counts. That
pulls the failed mean far from 0, so a typical failed drive (still at 0) is *closer to the healthy mean*. Result: the most
useful error counters get low significance scores (#187: 0.15, #197: 0.11, #5: 0.14), while #189 and #191 score ~0.95
because failed drives have *lower* values on them. The score follows the paper's definition (eq. 11); this is a property
of the definition on skewed data, and it is why tier 2 hurts on our data (finding 3 above).

## 4. Extension: GA vs PSO vs GWO vs random search

`python experiments/run_extension.py` (240 runs, ~1.5 min on 4 cores). Setup: drives split once (stratified, seed 0) into
1,374 "selection" drives, the only ones optimizers see, and 687 "test" drives. Each optimizer x 30 seeds x 8,000 fitness
evaluations. Each final mask is scored on the test drives. "Reached" = mean iteration at which the final best was first found.
p = Mann-Whitney U test of the 30 final fitness values against GA's.

All 24 attributes, NB on the test drives: accuracy 82.5%, FPR 10.4%, FDR 63.6%.

![convergence](figures/convergence.png)

![comparison](figures/comparison.png)

**Paper fitness** (convergence left, comparison top row)

| Optimizer | Fitness mean +- std | Features | Reached (iter) | p vs GA | Test NB acc | FPR | FDR |
|---|---|---|---|---|---|---|---|
| GA | 0.7769 +- 0.0000 | 2.3 | 17.5 | - | 82.1% | 0.6% | 35.8% |
| PSO | 0.7973 +- 0.0375 | 2.1 | 49.3 | 0.001 | 82.4% | 0.5% | 36.8% |
| GWO | 0.7769 +- 0.0000 | 2.4 | **4.8** | 1.0 | 82.1% | 0.6% | 35.8% |
| Random | 1.2800 +- 0.1183 | 5.0 | 38.8 | <0.001 | 84.1% | 0.7% | 43.5% |

GA and GWO find the global optimum in all 30 runs; GWO gets there ~3.6x sooner. PSO misses it in some runs. Random
search is far behind on fitness, yet its masks detect *more* failures (43.5% vs 35.8%): optimizing this fitness better
makes the classifier worse, which is the clearest evidence that it does not measure what we need.

**Classifier fitness** (convergence right, comparison bottom row)

| Optimizer | Fitness mean +- std | Features | Reached (iter) | p vs GA | Test NB acc | FPR | FDR |
|---|---|---|---|---|---|---|---|
| GA | **0.1957 +- 0.0002** | **6.9** | 21.1 | - | 87.4% | 5.2% | 67.3% |
| PSO | 0.1958 +- 0.0005 | 7.9 | 53.9 | 0.18 | 87.1% | 5.4% | 67.2% |
| GWO | 0.1961 +- 0.0008 | 7.1 | **9.6** | 0.004 | 87.4% | 4.9% | 67.0% |
| Random | 0.1978 +- 0.0011 | 9.4 | 35.4 | <0.001 | 87.3% | 5.0% | 66.9% |

- GA has the best mean and by far the smallest spread; PSO is not significantly different from GA; GWO is slightly but
  significantly worse at the end (it converges fast and then stalls), but reaches its plateau in ~10 iterations.
- All four optimizers' *best* run hits the same fitness (0.19537), with different but equivalent masks (#190 = #194 and
  #197 = #198 are identical columns; #10 is constant). Random search needs ~2.5 more features on average.
- **On the test drives, all four are within 0.5 percentage points on every metric.** Fitness differences of 0.0004 are smaller than
  what 687 test drives can resolve. All of them beat using all 24 attributes.

![selection frequency](figures/selection_frequency.png)

Attributes chosen most often (classifier fitness, across all optimizers): #187 Reported Uncorrectable (100%), #4
Start/Stop Count (80-100%), #193 Load/Unload Cycles (80-100%), #188 Command Timeout (50-67%), #197/#198 pending /
uncorrectable sectors (together ~100%), #12 Power Cycle Count, #7 Seek Error Rate, #192 Power-off Retract Count.
Overlap with the paper's final 9: #4, #7, #12, #193, #194, #197, #198. Main difference: #187, which the paper dropped.

Side note: constant columns (#10) still appear in some classifier-fitness masks. Naive Bayes with Laplace smoothing turns
a constant column into a tiny fixed bias toward "healthy" (the smoothing term differs by class size), which can flip a
few borderline drives. It is a real effect of the model, not a bug.

## 5. Inference cost

![timing](figures/timing.png)

Best mask of each optimizer vs all 24 attributes; model fit on all drives, median of 30 `predict` calls, single thread.

| Features | NB us/drive | NB model size | SVM us/drive | SVM model size |
|---|---|---|---|---|
| all 24 | 0.98 | 12.3 KB | 55.7 | 236 KB |
| classifier-fitness masks (8) | 0.39-0.57 | 4.8 KB | 33.9-34.8 | ~91 KB |
| paper-fitness masks (2-3) | 0.18-0.24 | 1.9-2.4 KB | 28.8-30.9 | 37-47 KB |

Fewer features: NB 1.7-2.5x faster and ~2.5x smaller, SVM ~1.6x faster and ~2.6x smaller. In absolute terms Naive Bayes is
already under a microsecond per drive, so speed is not a practical reason to select features for it; accuracy is.
(SVM time depends largely on its number of support vectors, so it shrinks less than the feature count.)

## 6. Where we differ from the paper, and why

| Topic | Paper | Ours | Reason |
|---|---|---|---|
| attributes | 42 | 24 | only 24 are reported by most drives (`04-data.md`) |
| drives | 565 + 1,500 | 561 + 1,500 | same cleaning rules; small difference in details |
| NB | MATLAB `mvmn` | 10 quantile bins + CategoricalNB | closest sklearn equivalent |
| software | MATLAB (implied) | Python / NumPy / scikit-learn | |
| repeats | none reported | extension runs 30 seeds | metaheuristics are random; the GWO paper uses 30 runs |
| held-out test | none | extension keeps 1/3 of drives unseen | honest estimate of how selected features generalize |

## 7. Assumptions (details the paper does not give)

| Detail | Our choice |
|---|---|
| feature scaling inside the fitness | z-score by default; raw available (`--raw-fitness`). Does not change the result. |
| GA crossover | two-point, rate 0.8 |
| GA mutation | bit flip, rate 1 / n_features |
| GA stopping | fixed 80 generations (paper: "up to 80" or until the fitness stops improving) |
| significance threshold | 0.5 |
| which day for a healthy drive | one random usable day |
| which day for a failed drive | the failure day |
| SVM settings | RBF kernel, C = 1, gamma = "scale" |
| PSO | w = 0.7, c1 = c2 = 1.5, velocity clipped to +-4 |
| GWO binarization | sigmoid(10(x - 0.5)) vs a random number, Emary et al. 2016 style |
| classifier fitness | 0.99 x balanced NB error (inner 3-fold CV) + 0.01 x share of features (Emary et al. 2016 weights; balanced error is our choice because of class imbalance) |
| extension split | one stratified 2/3 - 1/3 split, seed 0 |

## Reproduce

```bash
python scripts/build_dataset.py              # data (see 04-data.md for the download)
python experiments/run_replication.py        # section 1-3, writes results/replication_ga_real.json
python experiments/run_extension.py          # sections 4-5, writes results/extension.json + 4 plots
cp results/{convergence,comparison,selection_frequency,timing}.png docs/figures/   # refresh the committed copies
```

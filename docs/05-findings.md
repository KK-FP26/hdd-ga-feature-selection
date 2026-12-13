# 05 - Findings, differences from the paper, assumptions

Living document: updated after every phase. Every number here comes from a script in `experiments/` and can be
regenerated (see "Reproduce" at the bottom).

## Headlines

1. **Our data matches the paper's**: same period (Jan-Sep 2015), same cleaning rules, 561 + 1,500 drives vs their 565 + 1,500.
2. **The paper's fitness, implemented exactly, does not give the paper's features.** Its minimum is essentially one
   attribute, #187 Reported Uncorrectable Errors (on the 1,000-failure table: #197 Pending Sector Count). With it,
   Naive Bayes catches only ~36% of failing drives, against ~64% with all 24 attributes. The paper's reported 99%
   accuracy cannot be reproduced with the method as described.
3. **The paper's own feature lists, applied to our data:** their 12 GA attributes do well (NB 86.8% accuracy, 65% FDR),
   but their final 9 do *worse* (82.4%, 53% FDR), because tier 2 removes #187, the most useful attribute in our data.
4. **Extension: with a classifier-based fitness, GA, PSO and GWO all find ~7-attribute subsets that beat all 24 attributes
   on drives they never saw *for Naive Bayes, the model the fitness optimizes*** (accuracy 82.5% -> 87.4%, false alarms
   10.4% -> 5.0%, detection 63.6% -> 67%), with up to 2.5x faster Naive Bayes predictions.
5. **The choice of fitness matters far more than the choice of optimizer.** On the classifier fitness, GA is the most
   consistent, GWO converges fastest, PSO is slowest; but on unseen drives their masks perform the same.
6. **Random Forest is the strongest model overall, but selection does not improve it.** With all 24 attributes it reaches
   91.9% test accuracy / 73.8% FDR; no selected mask beats that (87.9-89.7% / 69.0-70.1% for the NB-tuned masks). The
   fitness function is model-specific. Silhouette ranks the masks by geometry, not by failures caught.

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

Random Forest is in section 6 so this table stays directly comparable with the paper's NB/SVM results.

Leakage-free version (GA + tier 2 re-run inside each training fold): NB 81.9% / FPR 0.4% / FDR 34.4%, i.e. the same
story; with a one-feature mask there is little room for leakage to inflate anything.

Paper, Table 3, for comparison: all 42 NB 86.98% / FPR 1.03% / FDR 55.2%; GA (12) NB 92.0% / 0.92% / 72.0%;
GA + tier 2 (9) NB **99.01% / 0.24% / 98.4%**.

What matches the paper: the all-features baseline (NB 83% vs their 87% accuracy, FDR 64% vs 55%); the paper's 12 GA
attributes beating all attributes (87% vs 83% here, 92% vs 87% there); SVM detecting failures much worse than NB
(27-31% FDR here, 40-44% there). What does not: our GA's output, and the tier-2 improvement to 99%.

## 2. Why the paper's fitness picks one feature

Implemented exactly as written (eq. 5-10), the fitness is minimized by #187 alone (0.811 on all drives); this holds for
every seed and every variant we tried: raw values, z-scored values, and Backblaze's normalized values. On the
1,000-failure table the same collapse lands on #197 instead (section 8). The paper's own 12 attributes score 0.955,
worse under the paper's own formula.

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
evaluations. Each final mask is scored on the test drives with NB, SVM and RF. "Reached" = mean iteration at which the
final best was first found. p = Mann-Whitney U test of the 30 final fitness values against GA's.

All 24 attributes on the test drives: NB accuracy 82.5% / FPR 10.4% / FDR 63.6%; SVM 77.9% / 2.6% / 25.7%; RF 91.9% /
1.4% / 73.8%. Silhouette 0.191.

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
- **On the test drives, all four are within 0.5 percentage points on every NB metric.** Fitness differences of 0.0004 are
  smaller than what 687 test drives can resolve. All of them beat using all 24 attributes with NB.
- **Random Forest does not share that gain.** On the same test split, RF scores 84.2-84.3% accuracy / 44-45% FDR with the
  paper-fitness masks and 87.9-89.7% / 69.0-70.1% with the classifier-fitness masks, against 91.9% / 73.8% using all 24
  attributes. The classifier fitness is tuned to NB; its gain does not transfer to a nonlinear model.
- **Silhouette does not track detection.** On the same split: 0.191 (all 24), 0.397-0.488 (paper-fitness masks),
  0.268-0.305 (classifier-fitness masks). The masks with the highest silhouette have the lowest FDR.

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

| Features | NB us/drive | NB model size | SVM us/drive | SVM model size | RF us/drive | RF model size |
|---|---|---|---|---|---|---|
| all 24 | 0.80 | 12.0 KB | 96.0 | 230 KB | 21.6 | 6.3 MB |
| classifier-fitness masks (7-8) | 0.33-0.38 | 4.7 KB | 55.5-57.4 | 88-89 KB | 22.0-22.4 | 7.8-8.0 MB |
| paper-fitness masks (2-3) | 0.13-0.16 | 1.9-2.3 KB | 49.1-52.1 | 36-46 KB | 7.7-11.3 | 0.5-2.1 MB |

NB: 2-2.4x faster and 2.5x smaller on the classifier-fitness masks, 5-6x faster and 5-6x smaller on the paper-fitness
masks. SVM: 1.7-2x faster and 2.6-6x smaller. In absolute terms Naive Bayes is already under a microsecond per drive, so
speed is not a practical reason to select features for it; accuracy is. (SVM time depends largely on its number of
support vectors, so it shrinks less than the feature count.) Random Forest only benefits from the very small
paper-fitness masks (2-3x faster, 3-13x smaller); the ~8-feature classifier masks are the same speed and slightly larger
than using all 24, because shallower feature competition lets each tree grow deeper.

## 6. Random Forest as a second model

`python experiments/run_replication.py` trains Naive Bayes, SVM and Random Forest (200 trees, fixed seed, one job) on
exactly the same folds and masks. Random Forest is nonlinear and makes no feature-independence assumption, so it checks
whether a conclusion is a Naive Bayes artifact.

Paper-literal table (561 failed + 1,500 healthy):

| Features | RF accuracy | RF FPR | RF FDR | NB accuracy | NB FDR |
|---|---|---|---|---|---|
| all 24 | **91.1%** | 2.5% | **74.1%** | 82.7% | 64.3% |
| our GA (1: #187) | 85.4% | 1.1% | 49.3% | 82.0% | 35.8% |
| paper's GA list (12) | 90.0% | 2.6% | 70.1% | 86.8% | 65.4% |
| paper's final list (9) | 84.2% | 3.6% | 51.8% | 82.4% | 53.2% |

Random Forest is stronger than Naive Bayes on every mask, but the **ordering is unchanged**: all 24 attributes and the
paper's 12 GA attributes are within one point of each other, while the single-feature mask and the paper's final 9 lose
5-7 accuracy points and about 24 FDR points. The paper's over-pruning hurts a nonlinear model too, so it is not an
artifact of NB's independence assumption.

1,000-failure table (1,000 failed + 1,500 healthy):

| Features | RF accuracy | RF FPR | RF FDR | NB accuracy | NB FDR |
|---|---|---|---|---|---|
| all 24 | **85.9%** | 7.3% | **75.7%** | 72.7% | 58.9% |
| our GA (1: #197) | 74.9% | 0.1% | 37.5% | 70.5% | 26.3% |
| paper's GA list (12) | 81.8% | 8.7% | 67.6% | 75.6% | 58.6% |
| paper's final list (9) | 77.6% | 10.8% | 60.1% | 71.9% | 50.9% |

The same ordering holds. Section 8 explains why these accuracies are not comparable with the 561-drive table.

The held-out extension tells the same story from the other side. On the 561-drive test split, RF with all 24 attributes
scores 91.9% / 73.8% FDR; the paper-fitness masks score 84.2-84.3% / 44-45%, and the classifier-fitness ~7-feature masks
87.9-89.7% / 69.0-70.1%. On the 1,000-drive test split: all 24 85.5% / 78.7%; paper-fitness masks 74.2-77.4% /
39.8-61.9%; classifier-fitness masks 82.6-83.5% / 76.8-77.7%. **RF with all features is the strongest model in the
project.** The classifier fitness improves NB but does not transfer to RF, so feature selection here is a model-specific
decision, not a universally better subset.

## 7. Silhouette index

`silhouette_index` in `src/hddfs/evaluate.py`: mean `(b - a) / max(a, b)` over test-fold drives, where `a` is the mean
Euclidean distance to the same class and `b` to the other class, after z-scoring the selected columns. Higher is better
(range [-1, 1]). It is model-free, so a mask has one silhouette regardless of whether NB, SVM or RF is trained on it.

| Mask | 561 table | 1,000 table |
|---|---|---|
| all 24 | 0.162 | 0.090 |
| our GA from the paper fitness (1) | **0.500** | **0.259** |
| paper's GA list (12) | 0.221 | 0.105 |
| paper's final list (9) | 0.202 | 0.089 |

Silhouette prefers the one-feature mask on both tables: a single variable has almost no within-class spread, so the two
class clouds look far apart. That is exactly the mask with the worst FDR (35.8% on 561, 26.3% on 1,000). **Geometric
separation is not the same as detecting the minority class.** Report silhouette next to FDR/FPR; do not select on it
alone. The extension's ~7-feature masks sit between the extremes: on the 561 test split, 0.268-0.305 for the
classifier-fitness masks versus 0.191 for all 24 and 0.397-0.488 for the paper-fitness masks; on the 1,000 split,
0.129-0.147 versus 0.077 and 0.167-0.245. Higher silhouette consistently means fewer features, not better detection.

## 8. The 1,000-failure dataset

The paper-literal cleaning leaves 561 of 1,146 failed drives; its data card records 582 failed drives with a blank on
the failure-day row and 1 above the 10-year power-on-hours cap (a drive can fail both checks, so they do not simply add
up). The optional table fills blanks with the column median, removes the hours cap, takes the
failure-day row, and caps the failed pool at 1,000 with a seeded sample (`docs/04-data.md`). The same 24 attributes and
one row per drive are kept; only the failed roster grows.

| | 561 table | 1,000 table |
|---|---|---|
| failed / healthy | 561 / 1,500 | 1,000 / 1,500 |
| failed share | 27% | 40% |
| GA's informative feature from the paper fitness (full data / extension split) | #187 / #187 | #197 / #5 |
| all 24, NB accuracy / FDR | 82.7% / 64.3% | 72.7% / 58.9% |
| all 24, RF accuracy / FDR | 91.1% / 74.1% | 85.9% / 75.7% |
| our GA (1), NB accuracy / FDR | 82.0% / 35.8% | 70.5% / 26.3% |
| paper's GA list (12), NB accuracy / FDR | 86.8% / 65.4% | 75.6% / 58.6% |
| paper's final list (9), NB accuracy / FDR | 82.4% / 53.2% | 71.9% / 50.9% |

The paper fitness still collapses to a single error counter, but which one changes with the table and split: #187 on the
paper-literal full data, #197 on the 1,000-failure full data, #5 on the extension's 1,000-failure selection subset. The
collapse is robust; the identity of the single feature is not. FDR does **not** improve with more failures, so the extra
drives are not "easier": they change the class prior (27% -> 40%), and Naive Bayes reacts by raising its false-alarm rate
(10.4% -> 18.2%), which is why raw accuracy falls. Random Forest is more stable (FPR 2.5% -> 7.3%) and keeps FDR at
74-76% on both tables. This is why the report uses FPR and FDR for cross-table comparisons and quotes accuracy only
together with the table it came from.

The extension on the 1,000-failure table (2,500 drives: 1,666 selection / 834 test) gives the same optimizer ranking and
the same model split. All 24 attributes: NB 76.0% / FDR 67.1%, RF 85.5% / 78.7%. Classifier-fitness masks (6.6-7.9
features): NB 80.9-81.2% / FDR 65.0-66.0% (FPR 8.1-9.2%, against 18.0% for all 24); RF 82.6-83.5% / 76.8-77.7%. The NB
gain is again a false-alarm reduction, and again does not transfer to RF. Paper-fitness masks collapse to one informative
feature (#5) and are the weakest option for every model.

![comparison on the 1,000-failure table](figures/comparison_drives_1000.png)

### 8.1 Does healthy-pool undersampling explain the gap?

No. The paper itself random-under-samples the healthy class to 1,500 drives, and our paper-literal table uses the
same 1,500 (561 vs 565 failed, 27.2% vs 27.4% failed). To test the alternative explanation directly, we rebuilt the
table with 5,000 and 20,000 healthy drives, keeping the same 561 failures and the same 24 features, then scored the
same masks with NB 3-fold x 10 (`experiments/run_undersampling_check.py`, `results/undersampling_check.json`).

| Healthy pool | Total | Failed share | NB 24 features acc / FDR | NB paper's 9 acc / FDR |
|---:|---:|---:|---:|---:|
| 1,500 (paper) | 2,061 | 27.2% | 82.7% / 64.3% | 82.4% / 53.2% |
| 5,000 | 5,561 | 10.1% | 82.3% / 26.8% | 86.7% / 19.8% |
| 20,000 | 20,561 | 2.7% | 91.7% / 20.5% | 97.1% / 1.3% |

Adding healthy drives raises raw accuracy toward the majority-class baseline but **destroys FDR**: at 20,000 healthy
drives the one-feature #187 mask reaches 97.3% accuracy with 0% FDR, exactly the all-healthy baseline
(20,000/20,561). The paper claims 99% accuracy *with 98.4% FDR*, so a larger healthy pool cannot be the missing
ingredient. The paper fitness also still prefers one feature at every pool size (#187 scores 0.811 / 0.815 / 0.822,
versus 2.749 / 2.710 / 2.356 for all 24). Undersampling is not the cause; the selection criterion is.

## 9. Where we differ from the paper, and why

| Topic | Paper | Ours | Reason |
|---|---|---|---|
| attributes | 42 | 24 | only 24 are reported by most drives (`04-data.md`) |
| drives | 565 + 1,500 | 561 + 1,500 | same cleaning rules; small difference in details |
| NB | MATLAB `mvmn` | 10 quantile bins + CategoricalNB | closest sklearn equivalent |
| software | MATLAB (implied) | Python / NumPy / scikit-learn | |
| repeats | none reported | extension runs 30 seeds | metaheuristics are random; the GWO paper uses 30 runs |
| held-out test | none | extension keeps 1/3 of drives unseen | honest estimate of how selected features generalize |

## 10. Assumptions (details the paper does not give)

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
| 1,000-failure table | median fill of blanks, no power-on-hours cap, failure-day row, seeded cap at 1,000 |

## 11. GA tuning and early stopping (`ga-paper-tuning` branch)

To test whether the paper's 12-feature GA output could come from its unstated GA hyperparameters and stopping criterion ("stop when the fitness stops improving", up to 80 generations), `GeneticAlgorithm` was extended with optional `selection` (`uniform`, `tournament`, `rank`, `roulette`), `crossover_type` (`two_point`, `one_point`, `scattered`), `replacement` (`mu_plus_lambda`, `pairwise`, `generational`), and early stopping (`patience`, `tol`), keeping the original baseline defaults intact. Thirty configurations x 10 seeds were swept via `experiments/tune_ga_replication.py` on four datasets:

- **Default 24 raw features (`results/tune_ga.json`, `standardize=True`):**
  - Every configuration running the full 80 generations (`baseline`, `pairwise_uniform_full`, `roulette_mu_full`, `tournament_mu_full`) still collapsed to `1.00 +- 0.00` feature (`#187`, fitness `0.8106`, NB `81.97%` accuracy / `35.83%` FDR).
  - Early stopping and pairwise replacement halted mid-descent at **8-10 features** (`patience_1`, `patience_2`: mean `6.6-7.8` features, up to 10; `pairwise_scattered_p3`: mean `6.3`, up to 10). Without tier-2 pruning, those 10-feature GA masks raised Naive Bayes to **`87.04%-87.23%` accuracy / `62.9%-63.8%` FDR** (FPR `4.0%`), matching or slightly beating the paper's 12-feature list (`86.8%`) on our data. In `pairwise_scattered_p3`, 8 of its 10 features (`#3, 4, 10, 12, 187, 189, 197, 198`) matched the paper's 12-feature GA set.
- **24 raw features, unscaled paper-literal fitness (`results/tune_ga_rawfit.json`, `--raw-fitness`):**
  - Full-budget configs still collapsed to `1.7-2.8` features (`#187` plus constant zero columns `#3`/`#10`; baseline NB `83.45%` / `39.75%` FDR).
  - Early stopping / low crossover / pairwise configs stopped at **11-12 features** (`lowcr_0.4_nomut_p3`: 11 features, NB `87.23%` / `63.74%` FDR; `default_mut_lowcr`: 12 features, NB `85.45%` / `66.79%` FDR; `pairwise_onept_p3`: 11 features, NB `85.38%` / `66.95%` FDR).
- **24 normalized features (`results/tune_ga_norm.json`) and 48 raw+normalized features (`results/tune_ga_both.json`):**
  - Normalized values alone never exceeded `81.5%` NB accuracy / `35%` FDR even at 12 features, confirming the paper used raw values.
  - On 48 features (`raw + normalized`), early-stopping configs averaged `9.9-14.1` features (`patience_3_tol1e-2`: 11 features, NB `87.64%` / `56.79%` FDR).
- **Tier 2 remains the blocker for full pipeline replication:** Across all datasets and thresholds tested (`0.15`, `0.25`, `0.5`), `prune_by_significance` (eq. 11) discarded the zero-inflated error counters from the 8-12 feature GA masks and dropped NB accuracy to `~70%-73%` (except on `norm`, which stayed near `81%`), preventing reproduction of the paper's `99.01%` / `98.4%` FDR claim.
- **No-50%-filter preprocessing comparison (`P1` 42-feature drop vs `P2` 41-feature zero-fill vs 41-feature median-fill):**
  - On raw Backblaze Jan-Sep 2015 CSVs, keeping `>= 25` raw attributes with strict blank-row dropping yields **0 failed drives** (at most 28 raw attributes are ever non-null on one row).
  - **P1 (`--top-k-attributes 21 --value both --missing drop`, 42 features, 566 failed + 1,500 healthy, `results/tune_ga_p1_42drop.json`):** No imputation; all-42 NB `84.13%` (`FDR 67.98%`); GA `patience_2` (12 features) reached **NB `87.75%` (`FPR 2.23%`, `FDR 61.18%`), SVM `84.21%`**, closest to the paper's GA-only pattern, though Tier 2 (`>= 0.5`) still dropped it to 1 feature (`74.13%` / `19.97%` FDR).
  - **P2 (`--min-coverage 0.0001 --missing zero --n-failed 565`, 41 raw features, `results/tune_ga_p2_41zero.json`):** All-41 NB `76.85%` (`FDR 62.00%`); GA `pairwise_scattered_p3` (12 features) `85.94%` (`FDR 52.17%`), worse than clean 24-attribute `drives.parquet`.
  - **41 raw features with median fill (`results/tune_ga_no50_median.json`):** All-41 NB `78.27%` (`FDR 61.36%`); GA `pairwise_scattered_p3` (12 features) `86.12%` (`FDR 52.93%`), also worse than clean 24-attribute `drives.parquet`.

## Reproduce

```bash
python scripts/build_dataset.py              # data (see 04-data.md for the download)
python scripts/build_dataset.py --missing median --max-power-on-hours 0 --n-failed 1000 \
    --out data/processed/drives_1000.parquet # 1,000-failure table
python experiments/run_replication.py        # sections 1-3, 6-8, writes results/replication_ga_real.json
python experiments/run_replication.py --data data/processed/drives_1000.parquet
python experiments/run_extension.py          # sections 4-5, 6-8, writes results/extension.json + 4 plots
python experiments/run_extension.py --data data/processed/drives_1000.parquet
cp results/{convergence,comparison,selection_frequency,timing}.png docs/figures/   # refresh the committed copies
cp results/*_drives_1000.png docs/figures/
```

# 00 - Overview

## The assignment

Find a paper about implementing an algorithm (GA, GWO, or anything) for a case study, then implement it.

## Our case study

Hard disk drives report **SMART** health attributes (reallocated sectors, power-on hours, temperature, ...).
Predicting which drives will fail from those attributes is a classic storage-reliability problem. Not every
SMART attribute is useful, and a classifier trained on all of them is slower and less accurate. The paper we
replicate uses a **Genetic Algorithm** to choose a good subset of attributes, then a second step based on
**significance scores** to prune it further, then a **Naive Bayes** classifier to detect failures.

## What the paper does (replication target)

1. **Data.** Backblaze SMART data from a commercial datacenter. The paper used 2,065 drives: all 565 failed
   drives plus 1,500 randomly sampled healthy drives (random under-sampling of the majority class), starting from
   42 SMART attributes.
2. **Tier 1 - GA feature selection.** Binary chromosome, one bit per attribute (1 = keep). Population 100, up to 80
   generations, crossover + mutation. Fitness = *average class compactness / average class separability*
   (compactness: mean distance of samples to their class centroid; separability: distance between class
   centroids). **Lower is better.** The paper's GA went from 42 attributes to 12.
3. **Tier 2 - significance scores.** For each GA-selected feature, the score is the probability that a failed-drive
   sample lies closer to the failed-class mean than to the healthy-class mean. Weak features are dropped (the
   paper dropped 3, leaving 9).
4. **Classifier + evaluation.** Naive Bayes, with an SVM as the comparison. 3-fold cross-validation. Metrics:
   accuracy, false positive rate (FPR), failure detection rate (FDR = recall on failed drives).
5. **Paper's headline result.** With the 9 features, Naive Bayes reached about 99% accuracy and about 98.4% FDR,
   versus about 87% accuracy using all 42 attributes.

Treat these numbers as a *target to compare against*, not something we must match exactly. We re-sample the
drives ourselves, so our numbers will differ. Be honest about the gap in the slides.

## What we add (extension)

- **Swap the optimizer.** Run **GWO** (the algorithm paper we have) and **PSO** in place of the GA, on the same
  fitness function and the same budget (population 100, 80 iterations), so the comparison is fair. A random-search
  baseline is already in the repo.
- **Repeat runs.** Metaheuristics are stochastic. Run each optimizer 30 times (different seeds) and report mean and
  standard deviation, as the GWO paper does for its benchmarks. The case-study paper reports no variance.
- **Measure inference cost.** The case-study paper motivates feature selection by speed but never measures it. We
  measure inference time per sample and model size for all features vs. selected features.
- **Add a second geometry metric.** The **silhouette index** measures how tight and separated the two classes are in
  the selected feature space (range [-1, 1], higher is better). It is reported on every test fold and every final mask.
- **Add a model.** **Random Forest** (200 trees, fixed seed) checks that the selected features help a nonlinear,
  scale-free tabular model, not only Naive Bayes.
- **Keep more failures.** The paper-literal cleaning leaves 561 failed drives. A documented, optional dataset keeps
  **1,000 failed drives** (median fill of blanks, no 10-year power-on-hours cap, seeded cap), so the extension is not
  limited by the 561-drive replication table. `docs/04-data.md` records every variant.

Results of the extension additions (`05-findings.md` §6-8): Random Forest with all 24 attributes is the strongest model
(91.9% held-out accuracy, 73.8% FDR), and the NB-tuned classifier fitness does not improve it; silhouette is highest for
the degenerate one-feature mask, so it describes class geometry rather than detection. The 1,000-failure table keeps the
same conclusions but shifts the class prior, so its raw accuracy is not comparable with the 561-drive table.

The replication is the graded core. The extension is the bonus; do not let it endanger the replication.

## Pipeline

```
Backblaze CSVs -> build_dataset -> Dataset(X, y, feature_names)
                                      |
                 fitness_fn(mask) -> float (lower better)
                                      |
        GA   GWO   PSO   (random search baseline)  -> best_mask
                                      |
              significance prune -> final_mask
                                      |
              NB / SVM / RF, 3-fold CV -> accuracy, FPR, FDR, silhouette
                                      |
              30-seed runs, convergence plots, timing -> results/
```

Plain-words explanation of every box: `03-how-it-works.md`. Results and differences from the paper: `05-findings.md`.

## Methodological cautions (put these in the slides)

- **Leakage.** If feature selection sees the whole dataset and cross-validation comes after, the CV scores are
  optimistic. It is unclear from what we read whether the paper selects inside or outside the folds. For our own
  numbers, run selection on the training split only (`evaluate.cross_validate(select_inside_folds=...)` supports this). If time allows, also report
  the "select on everything" number so it can be compared with the paper.
- **Which day's row per drive.** A drive's last snapshot before failure is far easier to classify than one from weeks
  earlier. Whatever we choose must be written down (we use the failure day; see `04-data.md`), because it changes how impressive the result is.
- **Attribute count.** The paper says 42 attributes. Backblaze's files expose raw and normalized values for many SMART
  stats, so reaching exactly 42 may not be possible. Use a consistent set, document it, and do not hardcode 42 anywhere
  in the code: use `X.shape[1]`.
- **Class imbalance.** Even after under-sampling, failed drives are the minority. Report FDR and FPR, not accuracy alone.
  The 1,000-failure table is 40% failed (1,000/2,500), so do not compare its raw accuracy with the 27%-failed table
  without saying which table produced it.

## Out of scope

Deep learning, time-series windows, remaining-useful-life regression, SSDs.

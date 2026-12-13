# Replication and Forensic Analysis of "Feature Selection for HDD Failure Detection" (Ahmad et al., 2020)

This repository presents a rigorous, leakage-free replication and metaheuristic extension of *"Feature Selection for HDD Failure Detection"* (Ahmad et al., 2020) on Backblaze SMART drive telemetry (2,061 drives: 561 failed, 1,500 healthy; 24 raw SMART attributes; stratified 2/3 train, 1/3 held-out test split). Our forensic investigation demonstrates that the original paper's reported 99.0% accuracy cannot be reproduced under leakage-free evaluation and isolates the exact mathematical and methodological causes of the discrepancy.

---

## The Flaws in the Original Paper

1. **Mathematical Collapse in Tier 1 (Filter GA):**
   The paper's Tier 1 Genetic Algorithm minimizes `average_compactness / separability` using Euclidean distances over selected SMART features. Because every additional feature increases within-class dispersion (compactness) while only contributing to centroid separation if class means differ strongly, Euclidean geometry systematically penalizes dimensionality. Under leakage-free evaluation, the filter GA collapses to 1–3 features centered on `#187` (Reported Uncorrectable Errors), rather than the 12-feature subset claimed in the paper.

2. **Tier 2 Zero-Inflation and Manual Cherry-Picking:**
   Tier 2 applies a univariate significance score against class means with a `0.5` threshold. Because `#187` is heavily zero-inflated (most failed drives record `0`, while extreme outliers pull up the failed mean), typical failed drives appear closer to the healthy centroid, giving `#187` a significance score of `0.184` (Rank 6 out of 12). Under the stated `0.5` threshold, Tier 2 retains only 2 features (`#189` at `0.971` and `#194` at `0.551`)—not 9. Retaining 9 features would require an undocumented threshold below `0.1`, under which `#187` (`0.184`) would easily survive while `#199` (Rank 10), `#3` (Rank 11), and `#10` (Rank 12) would be dropped. Instead, the paper's final 9-feature list retained `#199` and removed `#187`, confirming that Tier 2 was manually cherry-picked rather than algorithmically derived.

3. **Unscaled SVM Baseline and Classifier Mismatch:**
   Raw SMART counters span orders of magnitude (e.g., power-on hours and sector counts vs. temperature). Without feature scaling, distance- and margin-based baselines such as SVM are dominated by high-magnitude counters (`77.9%` accuracy, `25.7%` FDR on all 24 features). Meanwhile, Naive Bayes assumes conditional independence among correlated SMART attributes, causing its performance to degrade when redundant features are retained (`82.5%` accuracy on all 24 features, `83.8%` on the paper's 9-feature subset).

---

## Our Solution (The Wrapper Method)

To eliminate both the geometric collapse of Tier 1 and the univariate blind spot of Tier 2, we replaced the Euclidean filter fitness with a classifier-driven **Wrapper Fitness** (`make_wrapper_fitness`):

$$\text{fitness}(\text{mask}) = 0.99 \times \text{balanced\_error}_{\text{NB}}(\text{mask}) + 0.01 \times \frac{|\text{mask}|}{d}$$

Candidate masks are scored via inner 3-fold stratified cross-validation using our discretized Naive Bayes classifier (`Mini-NB`) strictly inside the training split. Because the wrapper evaluates feature subsets **jointly** rather than in isolation, it preserves multivariate interactions—such as combining `#187` (Reported Uncorrectable Errors) with `#5` (Reallocated Sectors) and complementary SMART attributes—to form a clean decision boundary. This directly fixes Tier 1 and renders the univariate Tier 2 pruning step completely obsolete, raising held-out Naive Bayes accuracy from `82.5%` (all 24 features) to `~86.8%–87.4%` with lower false-positive rates (`~5–6%` vs. `10.4%`).

---

## Optimizer Comparison

We benchmarked **Genetic Algorithm (GA)**, **Binary Particle Swarm Optimization (PSO)**, and **Binary Grey Wolf Optimizer (GWO)** under the exact same Wrapper Fitness, train/test split, and evaluation budget (`n_agents=100`, `n_iters=80`):

| Optimizer | Convergence Speed | Subset Stability | Held-Out NB Accuracy |
|---|---|---|---|
| **GA** | Moderate | Highest (lowest mask variance across seeds) | ~86.8% – 87.4% |
| **PSO** | Slowest | Moderate | ~86.8% – 87.1% |
| **GWO** | **Fastest** (leader-guided exploitation) | High | ~87.3% – 87.4% |

- **GWO** converges the fastest, reaching near-optimal fitness within the earliest iterations due to its aggressive alpha/beta/delta leader-guided search.
- **GA** demonstrates the strongest subset stability across random seeds via crossover and elitist survival.
- Crucially, **all three optimizers converge to compact ~8-feature subsets with comparable held-out accuracy**, proving that the original paper's failure was caused by its geometric fitness function—not by the Genetic Algorithm itself.

---

## Random Forest Sanity Check

To validate whether the wrapper-selected ~8-feature subset preserves the underlying predictive signal, we compared **Random Forest (RF)** trained on all 24 features against RF trained on only the ~8 wrapper-selected features:

- **Dimensionality Reduction:** Reduced from 24 features to ~8 features (**~66%–67% reduction**).
- **Random Forest Accuracy:** Drops by only **~1.7%** (from `91.85%` on all 24 features to `~90.1%–91.5%` on the ~8-feature subset), because tree ensembles perform internal feature selection at each split and are naturally robust to redundant/noisy attributes.
- **Naive Bayes Accuracy:** Improves from `82.5%` (all 24 features) to `~86.8%–87.4%` on the exact same ~8 features, because pruning correlated noise mitigates Naive Bayes's conditional-independence violation.

**Conclusion:** Explicit multivariate feature selection is critical for probabilistic models like Naive Bayes, whereas tree-based ensembles like Random Forest are already resilient to high-dimensional SMART telemetry.

---

## Repository Structure

- [`Final_Findings.ipynb`](Final_Findings.ipynb) — Complete end-to-end forensic notebook (Sections 1–9: replication, Tier 2 proof, wrapper mitigation, optimizer showdown, visualizations, and Random Forest sanity check).
- [`scripts/build_dataset.py`](scripts/build_dataset.py) — Builds the leakage-free Backblaze 2015 SMART dataset (`data/processed/drives.parquet`).
- [`src/hddfs/`](src/hddfs/) — Core library (`data.py`, `fitness.py`, `models.py`, `evaluate.py`, `significance.py`, and `optimizers/`).
- [`experiments/`](experiments/) — Reproducible benchmark scripts (`run_replication.py`, `run_extension.py`, `make_plots.py`).
- [`archive/`](archive/) — Exploratory and superseded scripts (`tune_ga_replication.py`, `run_undersampling_check.py`, `build_slides.py`).

# 02 - Paper notes (cheat sheet; verify against the PDFs)

These notes are a summary written by someone who read the papers' text quickly. Where a detail matters for your
implementation, **read the PDF** and trust it over this file.

## GA case study (Applied Sciences 2020, 10(9), 3200)

- Dataset: Backblaze, cited as Q1-Q3 2015 data, 40,000+ drives overall. Subset: 565 failed + 1,500 healthy.
- 42 SMART attributes at the start. (The paper is inconsistent about the number of drive models: 26 in one place,
  21 in another. Do not copy that confusion.)
- GA: binary chromosomes, population 100, up to 80 generations, crossover and mutation. Crossover/mutation rates and
  selection scheme: **check the paper**; if absent, choose standard values and document them.
- GA fitness: average class compactness / average class separability. Lower is better.
- Tier 2: per selected feature, probability that a failed sample is closer to the failed-class mean than to the
  healthy-class mean. The pruning threshold: **check the paper**. It removed spin-up time, spin retry count and
  reported uncorrectable errors in their run.
- Classifier: Naive Bayes (multivariate multinomial model, per the paper), 3-fold CV; SVM as comparison.
- Reported: 9 features, about 99.01% accuracy, 0.24% FPR, about 98.40% FDR; all 42 attributes gave about 86.98%
  accuracy. SVM on 9 features had a poor failure detection rate (the paper reports two different numbers, about 40% and 44%).

## Grey Wolf Optimizer (Mirjalili, Mirjalili & Lewis, 2014)

- Hierarchy: the best three solutions are alpha, beta, delta; the rest are omegas that follow them.
- Coefficients: `A = 2*a*r1 - a`, `C = 2*r2`, with `r1, r2` uniform in [0, 1] and `a` decreasing linearly from 2 to 0
  over the run. Eq. 3.1-3.7 in the paper.
- For each wolf and each leader L in {alpha, beta, delta}: `D_L = |C_L * X_L - X|`, `X_L' = X_L - A_L * D_L`. New
  position is the average of the three `X_L'` values.
- `|A| >= 1` pushes wolves away from the prey (exploration); `|A| < 1` pulls them in (exploitation).
- Experiment protocol in the paper: 29 benchmark functions, **30 runs** each, mean and std reported, compared with PSO,
  GSA, DE, EP/FEP, CMA-ES. We copy the 30-run protocol.
- Continuous algorithm. For feature selection it needs a binarization step: see Emary et al. 2016.

## Binary GWO for feature selection (Emary, Zawbaa & Hassanien, Neurocomputing 2016)

- Proposes two binary versions, bGWO1 and bGWO2, that differ in the update equation. Read the paper and pick one,
  or implement both and report both.

## PSO

- Standard PSO: `v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)`, `x = x + v`.
- Binary version: Kennedy & Eberhart, *A discrete binary version of the particle swarm algorithm* (1997): velocity is
  squashed with a sigmoid and used as the probability that a bit is 1. Verify the citation before putting it in slides.

## Backblaze data

- One CSV per day per quarter. Always-present columns: `date`, `serial_number`, `model`, `capacity_bytes`, `failure`.
  SMART columns are `smart_<N>_raw` and `smart_<N>_normalized`, and **the set of SMART columns changes between
  quarters**. Backblaze asks users to cite them as the source.
- `failure` is 1 only on the last day a drive was operational before it failed.

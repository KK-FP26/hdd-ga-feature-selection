# 02 - Paper notes

The GA case-study section is checked line by line against the PDF in `papers/`. The GWO, binary GWO and binary PSO
sections are standard formulations not re-checked against those PDFs (we do not have them locally); verify before quoting
exact numbers from them in slides.

## GA case study: Ahmad et al., Applied Sciences 2020, 10(9), 3200

Everything below is from the PDF; "not stated" means the paper is silent.

**Data (Section 3).** Backblaze, Q1-Q3 2015 (ref. [5]), >40,000 drives, 273 days, 45 SMART attributes recorded.
Records with blank fields removed; records with impossible values removed (example: raw #9 power-on hours suggesting
more than 10 years). Random under-sampling: all 565 failed drives + 1,500 random healthy drives = 2,065 drives,
42 attributes. The paper says 26 drive models in Section 3 and 21 in the conclusions. Which day's record is used per drive:
not stated. Raw vs normalized: not stated explicitly (the text discusses raw values).

**Fitness (Section 2.2, eq. 5-10).**
- `F = C / S` (eq. 5), minimized.
- `C = (1/L) sum_i C_i` (eq. 6), average compactness over the L = 2 classes.
- `S = 2/(L(L-1)) sum_{i != j} S_ij` (eq. 7), average separability over class pairs (one pair here).
- class centroid `mu(i) = (1/N) sum_j X_j` (eq. 8)
- `C_i = (1/N) sum_j ||X_j - mu(i)||` (eq. 9), Euclidean
- `S_ij = ||mu(i) - mu(j)||` (eq. 10), Euclidean
- Scaling/normalization before the fitness: not stated.

**GA (Section 2.2, Section 4).** Binary chromosome, 1 = attribute selected. Random initial population. Crossover:
"swapping of fragments between two parent chromosomes at randomly selected points". Mutation: "flipping of bits on a
single chromosome at randomly selected positions". Survival: "the first 100 chromosomes, which have the smallest fitness
function values ... are selected to produce the next generation"; children replace parents only if better. Population
100, "a maximum of 80 generations", stop when the fitness stops improving. Crossover/mutation rates and the number of
cut points: not stated.

**Tier 2 (Section 2.3, eq. 11).** `Psi = P(||x_i - mean_f|| < ||x_i - mean_h||)`, "a feature is considered significant
... if most of its values for failed drives lie closer to the mean value of that feature for the failed disk drives".
Threshold: "features with statistical scores lower than a certain value were discarded" (Section 5), value not stated.
(The abstract also claims the method needs no thresholds.)

**Results (Section 4).** GA: 42 -> 12 (Table 1: #3, 4, 7, 10, 12, 187, 189, 193, 194, 197, 198, 199). Tier 2 drops #3
spin-up time, #10 spin retry count, #187 reported uncorrectable errors -> 9 (Table 2). Classifier: Naive Bayes with a
multivariate multinomial distribution (MVMN, i.e. MATLAB `fitcnb`); SVM as comparison, kernel not stated. 3-fold CV,
"10 test iterations".

Table 3:

| Method | Features | FPR % | TPR (FDR) % | Accuracy % |
|---|---|---|---|---|
| NB, no selection | 42 | 1.03 | 55.2 | 86.98 |
| NB, GA only | 12 | 0.92 | 72.0 | 92.0 |
| NB, two-tier | 9 | 0.24 | 98.4 | 99.01 |
| SVM, no selection | 42 | 74.95 | 75.0 | 20.56 |
| SVM, GA only | 12 | 0.26 | 40.0 | 83.3 |
| SVM, two-tier | 9 | 0.6 | 44.15 | 84.3 |

Inconsistencies worth knowing: FPR 1.03% with FDR 55.2% gives about 87% accuracy (consistent), but SVM "no selection"
with FPR 74.95% and TPR 75% cannot give 20.56% accuracy. Whether features were selected inside or outside the CV folds:
not stated (the text implies outside).

## Grey Wolf Optimizer (Mirjalili, Mirjalili & Lewis, 2014)

- Best three wolves: alpha, beta, delta; the rest (omegas) follow them.
- `A = 2a*r1 - a`, `C = 2*r2`, `r1, r2 ~ U[0,1]`, `a` decreases linearly from 2 to 0.
- `D_L = |C*X_L - X|`, `X_L' = X_L - A*D_L` for L in {alpha, beta, delta}; new position = mean of the three.
- `|A| > 1` = exploration, `|A| < 1` = exploitation.
- Benchmarks: 29 functions, 30 runs each, mean and std reported. f1 = Sphere, 30-D, bounds +-100.

## Binary GWO (Emary, Zawbaa & Hassanien, Neurocomputing 2016)

Two binary versions. bGWO2 squashes the continuous GWO position with `sigmoid(10(x - 0.5))` and compares it to a random
number to get bits; we use that transfer. Their feature-selection fitness is `alpha * error + beta * |S|/|N|` with
alpha = 0.99, beta = 0.01 (candidate fitness for our extension, see `05-findings.md`).

## Binary PSO (Kennedy & Eberhart, 1997)

`v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)`; each bit is 1 with probability `sigmoid(v)`; velocity is clamped
to `[-Vmax, Vmax]`.

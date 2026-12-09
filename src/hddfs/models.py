"""Classifiers used in the paper: Naive Bayes and SVM.

- "nb": the paper describes a *multivariate multinomial* Naive Bayes, i.e. every predictor is treated as a
  categorical variable (MATLAB's fitcnb 'mvmn'). The closest sklearn equivalent: discretize each feature into
  `NB_BINS` quantile bins, then CategoricalNB. Binning is fit on the training fold only (it lives in the Pipeline).
- "svm": StandardScaler + SVC with an RBF kernel, C = 1, gamma = "scale" (sklearn defaults).
- "rf": Random Forest (200 trees, fixed seed, one job). A nonlinear, scale-free tabular baseline that
  does not assume feature independence like NB; it is the standard strong baseline for SMART data.
"""

from __future__ import annotations

import warnings

from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.svm import SVC

NB_BINS = 10
MODEL_NAMES = ("nb", "svm", "rf")

# SMART counters have many ties (lots of zeros), so quantile binning merges bins; that is expected.
warnings.filterwarnings("ignore", message=".*Bins whose width are too small.*")
warnings.filterwarnings("ignore", message=".*Feature .* is constant.*")


def make_model(name: str):
    """name in MODEL_NAMES. Return an UNFITTED sklearn estimator/pipeline (preprocessing inside, so no fold leakage)."""
    if name == "nb":
        return Pipeline(
            [
                ("bin", KBinsDiscretizer(n_bins=NB_BINS, encode="ordinal", strategy="quantile",
                                         quantile_method="averaged_inverted_cdf")),
                ("nb", CategoricalNB(min_categories=NB_BINS)),
            ]
        )
    if name == "svm":
        return Pipeline([("scale", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0, gamma="scale"))])
    if name == "rf":
        # n_jobs=1 keeps results and timing deterministic; 200 trees is enough for 2k rows.
        return RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1)
    raise ValueError(f"unknown model {name!r}; use one of {MODEL_NAMES}")

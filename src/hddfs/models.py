"""Classifiers used in the paper: Naive Bayes and SVM (owner: Nazwar)."""

from __future__ import annotations


def make_model(name: str):
    """name in {"nb", "svm"}. Return an UNFITTED sklearn estimator or Pipeline.

    Scaling must live inside the Pipeline so it is fit on training folds only.

    TODO(Nazwar): implement.
    """
    raise NotImplementedError("TODO(Nazwar): implement make_model")

"""Estimator subclasses shared by training and evaluation.

They live in their own module on purpose. ``model_training.py`` is also run as a
script (``python model_training.py``), and a class defined there would be pickled
under the module name ``__main__``. The API imports the pickle from a different
entry point (``uvicorn main:app``), where ``__main__`` is uvicorn, and loading
failed with ``Can't get attribute 'BalancedXGBClassifier' on <module
'uvicorn.__main__'>``. A stable module name keeps the artifacts portable.
"""

from __future__ import annotations

from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


class BalancedXGBClassifier(XGBClassifier):
    """XGBoost that applies balanced class weights inside ``fit``.

    ``cross_val_score`` calls ``pipeline.fit(X, y)`` without extra arguments, so
    the weighting has to live inside the estimator. Before this class the CV
    pipeline trained an *unweighted* XGBoost while the served model was fitted
    with balanced sample weights: model selection compared a weaker model than
    the one it shipped, which biased selection against XGBoost on the
    imbalanced Critical/Moderate/Safe split.
    """

    def fit(self, X, y, sample_weight=None, **kwargs):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight, **kwargs)

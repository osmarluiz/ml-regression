"""Recursive Feature Elimination."""

from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.feature_selection import RFECV, RFE

from ..config import get_config


def recursive_feature_elimination(
    X: pd.DataFrame,
    y: pd.Series,
    estimator: BaseEstimator,
    cv=None,
    scoring: str = None,
    n_features: int = None,
    step: int = 1,
    verbose: bool = True
) -> List[str]:
    """
    Perform Recursive Feature Elimination.

    Uses model feature importances or coefficients to iteratively
    remove the least important features.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    estimator : BaseEstimator
        Model with feature_importances_ or coef_ attribute.
    cv : int or cross-validator, optional
        Cross-validation strategy. If None, uses RFE without CV.
    scoring : str, optional
        Scoring metric for RFECV. Defaults to config value.
    n_features : int, optional
        Number of features to select (for RFE without CV).
    step : int, default=1
        Number of features to remove per iteration.
    verbose : bool, default=True
        Whether to print progress.

    Returns
    -------
    list
        List of selected feature names.
    """
    config = get_config()
    scoring = scoring or config.cross_validation.scoring

    feature_names = list(X.columns)

    if cv is not None:
        # Use RFECV for automatic selection
        selector = RFECV(
            estimator=clone(estimator),
            step=step,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )
    else:
        # Use RFE with fixed number of features
        n_features = n_features or len(feature_names) // 2
        selector = RFE(
            estimator=clone(estimator),
            n_features_to_select=n_features,
            step=step
        )

    selector.fit(X.values, y.values)

    selected_mask = selector.support_
    selected_features = [f for f, s in zip(feature_names, selected_mask) if s]

    if verbose:
        print(f"Selected {len(selected_features)} features via RFE")
        if hasattr(selector, "cv_results_"):
            print(f"Optimal number: {selector.n_features_}")

    return selected_features

"""Backward elimination algorithm."""

from typing import List
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import cross_val_score

from ..config import get_config


def backward_elimination(
    X: pd.DataFrame,
    y: pd.Series,
    estimator: BaseEstimator,
    cv,
    scoring: str = None,
    min_features: int = 1,
    max_degradation: float = 0.0,
    verbose: bool = True
) -> List[str]:
    """
    Perform backward feature elimination.

    Iteratively removes the feature whose removal least degrades
    (or most improves) the model until min_features is reached
    or degradation exceeds threshold.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    estimator : BaseEstimator
        Model to use for evaluation.
    cv : int or cross-validator
        Cross-validation strategy.
    scoring : str, optional
        Scoring metric. Defaults to config value.
    min_features : int, default=1
        Minimum number of features to keep.
    max_degradation : float, default=0.0
        Maximum allowed score degradation per step.
    verbose : bool, default=True
        Whether to print progress.

    Returns
    -------
    list
        List of remaining feature names.
    """
    config = get_config()
    scoring = scoring or config.cross_validation.scoring

    current_features = list(X.columns)

    # Initial score with all features
    cv_scores = cross_val_score(
        clone(estimator),
        X.values,
        y.values,
        cv=cv,
        scoring=scoring
    )
    best_score = cv_scores.mean()

    if verbose:
        print(f"Initial score with {len(current_features)} features: {best_score:.4f}")

    while len(current_features) > min_features:
        scores = {}

        for feature in current_features:
            candidate_features = [f for f in current_features if f != feature]
            X_subset = X[candidate_features].values

            cv_scores = cross_val_score(
                clone(estimator),
                X_subset,
                y.values,
                cv=cv,
                scoring=scoring
            )
            scores[feature] = cv_scores.mean()

        # Find feature whose removal causes least degradation
        worst_feature = max(scores, key=scores.get)
        new_score = scores[worst_feature]

        # Check degradation
        degradation = best_score - new_score
        if degradation > max_degradation:
            if verbose:
                print(f"Stopping: Degradation {degradation:.4f} > {max_degradation}")
            break

        # Remove feature
        current_features.remove(worst_feature)
        best_score = new_score

        if verbose:
            print(f"Removed '{worst_feature}': score={new_score:.4f}")

    return current_features

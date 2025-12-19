"""Forward selection algorithm."""

from typing import List, Callable, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import cross_val_score

from ..config import get_config


def forward_selection(
    X: pd.DataFrame,
    y: pd.Series,
    estimator: BaseEstimator,
    cv,
    scoring: str = None,
    max_features: int = None,
    min_improvement: float = 0.0,
    verbose: bool = True
) -> List[str]:
    """
    Perform forward feature selection.

    Iteratively adds the feature that most improves the model until
    no improvement is observed or max_features is reached.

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
    max_features : int, optional
        Maximum number of features to select.
    min_improvement : float, default=0.0
        Minimum improvement required to add a feature.
    verbose : bool, default=True
        Whether to print progress.

    Returns
    -------
    list
        List of selected feature names in order of selection.
    """
    config = get_config()
    scoring = scoring or config.cross_validation.scoring

    all_features = list(X.columns)
    selected_features = []
    remaining_features = all_features.copy()

    best_score = -np.inf

    while remaining_features:
        if max_features and len(selected_features) >= max_features:
            break

        scores = {}

        for feature in remaining_features:
            candidate_features = selected_features + [feature]
            X_subset = X[candidate_features].values

            cv_scores = cross_val_score(
                clone(estimator),
                X_subset,
                y.values,
                cv=cv,
                scoring=scoring
            )
            scores[feature] = cv_scores.mean()

        # Find best feature
        best_feature = max(scores, key=scores.get)
        new_score = scores[best_feature]

        # Check improvement
        if new_score <= best_score + min_improvement:
            if verbose:
                print(f"Stopping: No improvement (best={best_score:.4f})")
            break

        # Add feature
        selected_features.append(best_feature)
        remaining_features.remove(best_feature)
        best_score = new_score

        if verbose:
            print(f"Added '{best_feature}': score={new_score:.4f}")

    return selected_features

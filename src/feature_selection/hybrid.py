"""Hybrid feature selection (exhaustive + forward expansion)."""

from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from ..config import get_config
from .exhaustive import exhaustive_search
from .forward import forward_selection


def hybrid_selection(
    X: pd.DataFrame,
    y: pd.Series,
    estimator: BaseEstimator,
    cv,
    k_initial: int = 2,
    scoring: str = None,
    max_features: int = None,
    min_improvement: float = 0.0,
    verbose: bool = True
) -> Tuple[List[str], float]:
    """
    Hybrid feature selection: exhaustive search + forward expansion.

    First finds the best k_initial features via exhaustive search,
    then expands using forward selection.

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
    k_initial : int, default=2
        Number of initial features to find via exhaustive search.
    scoring : str, optional
        Scoring metric. Defaults to config value.
    max_features : int, optional
        Maximum total features to select.
    min_improvement : float, default=0.0
        Minimum improvement for forward selection.
    verbose : bool, default=True
        Whether to print progress.

    Returns
    -------
    selected_features : list
        Selected feature names.
    final_score : float
        Final CV score.
    """
    config = get_config()
    scoring = scoring or config.cross_validation.scoring

    if verbose:
        print("Phase 1: Exhaustive search for initial features")

    # Phase 1: Find best initial features
    initial_features, initial_score = exhaustive_search(
        X, y, estimator, cv,
        k=k_initial,
        scoring=scoring,
        verbose=verbose
    )

    if verbose:
        print(f"\nPhase 2: Forward expansion from {initial_features}")

    # Phase 2: Forward selection starting from initial features
    # Create reduced feature set (exclude already selected)
    remaining_cols = [c for c in X.columns if c not in initial_features]

    if not remaining_cols:
        return initial_features, initial_score

    # Combine initial features with remaining for forward selection
    X_reordered = X[initial_features + remaining_cols]

    # Custom forward selection that starts with initial features
    selected = initial_features.copy()
    best_score = initial_score

    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score

    while remaining_cols:
        if max_features and len(selected) >= max_features:
            break

        scores = {}

        for feature in remaining_cols:
            candidate = selected + [feature]
            X_subset = X[candidate].values

            cv_scores = cross_val_score(
                clone(estimator),
                X_subset,
                y.values,
                cv=cv,
                scoring=scoring
            )
            scores[feature] = cv_scores.mean()

        best_feature = max(scores, key=scores.get)
        new_score = scores[best_feature]

        if new_score <= best_score + min_improvement:
            if verbose:
                print(f"Stopping forward expansion (no improvement)")
            break

        selected.append(best_feature)
        remaining_cols.remove(best_feature)
        best_score = new_score

        if verbose:
            print(f"Added '{best_feature}': score={new_score:.4f}")

    return selected, best_score

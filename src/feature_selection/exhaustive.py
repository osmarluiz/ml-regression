"""Exhaustive feature search for small feature subsets."""

from typing import List, Tuple
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import cross_val_score

from ..config import get_config


def exhaustive_search(
    X: pd.DataFrame,
    y: pd.Series,
    estimator: BaseEstimator,
    cv,
    k: int = 2,
    scoring: str = None,
    n_jobs: int = None,
    verbose: bool = True
) -> Tuple[List[str], float]:
    """
    Exhaustive search over all feature combinations of size k.

    Warning: Computational complexity is C(n, k) where n is number of features.
    Use only for small k (2-3) or small number of features.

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
    k : int, default=2
        Size of feature combinations to search.
    scoring : str, optional
        Scoring metric. Defaults to config value.
    n_jobs : int, optional
        Number of parallel jobs. Defaults to config value.
    verbose : bool, default=True
        Whether to print progress.

    Returns
    -------
    best_features : list
        Best feature combination.
    best_score : float
        Score of best combination.
    """
    config = get_config()
    scoring = scoring or config.cross_validation.scoring
    n_jobs = n_jobs if n_jobs is not None else config.cross_validation.n_jobs

    feature_names = list(X.columns)
    n_features = len(feature_names)

    if k > n_features:
        raise ValueError(f"k={k} > number of features ({n_features})")

    # Generate all combinations
    all_combinations = list(combinations(feature_names, k))
    n_combinations = len(all_combinations)

    if verbose:
        print(f"Evaluating {n_combinations} combinations of {k} features")

    best_score = -np.inf
    best_features = None

    for i, feature_combo in enumerate(all_combinations):
        feature_list = list(feature_combo)
        X_subset = X[feature_list].values

        cv_scores = cross_val_score(
            clone(estimator),
            X_subset,
            y.values,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs
        )
        score = cv_scores.mean()

        if score > best_score:
            best_score = score
            best_features = feature_list

        if verbose and (i + 1) % 100 == 0:
            print(f"  Progress: {i + 1}/{n_combinations}")

    if verbose:
        print(f"Best combination: {best_features} (score={best_score:.4f})")

    return best_features, best_score


def exhaustive_search_range(
    X: pd.DataFrame,
    y: pd.Series,
    estimator: BaseEstimator,
    cv,
    k_min: int = 2,
    k_max: int = 3,
    scoring: str = None,
    verbose: bool = True
) -> Tuple[List[str], float, int]:
    """
    Exhaustive search over a range of k values.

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
    k_min : int, default=2
        Minimum number of features.
    k_max : int, default=3
        Maximum number of features.
    scoring : str, optional
        Scoring metric.
    verbose : bool, default=True
        Whether to print progress.

    Returns
    -------
    best_features : list
        Best feature combination.
    best_score : float
        Score of best combination.
    best_k : int
        Number of features in best combination.
    """
    overall_best_score = -np.inf
    overall_best_features = None
    overall_best_k = None

    for k in range(k_min, k_max + 1):
        if verbose:
            print(f"\n--- k={k} ---")

        features, score = exhaustive_search(
            X, y, estimator, cv, k=k, scoring=scoring, verbose=verbose
        )

        if score > overall_best_score:
            overall_best_score = score
            overall_best_features = features
            overall_best_k = k

    if verbose:
        print(f"\nOverall best: k={overall_best_k}, features={overall_best_features}")

    return overall_best_features, overall_best_score, overall_best_k

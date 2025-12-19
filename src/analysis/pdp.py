"""Partial Dependence Plot analysis utilities."""

from typing import List, Optional, Tuple, Dict
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.inspection import partial_dependence

from ..config import get_config


def get_top_features(
    model: BaseEstimator,
    feature_names: List[str],
    n_top: int = 10
) -> List[str]:
    """
    Get top features by importance from a trained model.

    Parameters
    ----------
    model : BaseEstimator
        Trained model (must have feature_importances_ or coef_).
    feature_names : list
        List of feature names.
    n_top : int, default=10
        Number of top features to return.

    Returns
    -------
    list
        Top feature names sorted by importance.
    """
    # Handle pipeline
    if hasattr(model, "named_steps"):
        estimator = model.named_steps.get("estimator", model)
    else:
        estimator = model

    # Get importances
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_)
    else:
        raise ValueError("Model doesn't have feature_importances_ or coef_")

    # Sort by importance
    indices = np.argsort(importances)[::-1]
    top_indices = indices[:n_top]

    return [feature_names[i] for i in top_indices]


def compute_pdp(
    model: BaseEstimator,
    X: pd.DataFrame,
    features: List[str],
    feature: str,
    grid_resolution: int = 50
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute partial dependence for a single feature.

    Parameters
    ----------
    model : BaseEstimator
        Trained model or pipeline.
    X : pd.DataFrame
        Feature matrix (used for grid points).
    features : list
        List of feature names used in training.
    feature : str
        Feature to compute PDP for.
    grid_resolution : int, default=50
        Number of grid points.

    Returns
    -------
    grid_values : np.ndarray
        Feature values on the grid.
    pdp_values : np.ndarray
        Partial dependence values.
    """
    feature_idx = features.index(feature)

    X_subset = X[features].values

    result = partial_dependence(
        model,
        X_subset,
        features=[feature_idx],
        grid_resolution=grid_resolution,
        kind="average"
    )

    grid_values = result["grid_values"][0]
    pdp_values = result["average"][0]

    return grid_values, pdp_values


def compute_pdp_summary(
    model: BaseEstimator,
    X: pd.DataFrame,
    features: List[str],
    top_n: int = 10,
    grid_resolution: int = 50
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Compute PDP for top features.

    Parameters
    ----------
    model : BaseEstimator
        Trained model.
    X : pd.DataFrame
        Feature matrix.
    features : list
        Feature names.
    top_n : int, default=10
        Number of top features to analyze.
    grid_resolution : int, default=50
        Number of grid points.

    Returns
    -------
    dict
        Dictionary mapping feature name to (grid_values, pdp_values).
    """
    try:
        top_features = get_top_features(model, features, n_top=top_n)
    except ValueError:
        # If model doesn't support feature importance, use all features
        top_features = features[:top_n]

    pdp_results = {}

    for feature in top_features:
        grid_values, pdp_values = compute_pdp(
            model, X, features, feature, grid_resolution
        )
        pdp_results[feature] = (grid_values, pdp_values)

    return pdp_results


def save_pdp_data(
    pdp_results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    name: str,
    output_dir=None
):
    """
    Save PDP data to CSV files.

    Parameters
    ----------
    pdp_results : dict
        PDP results from compute_pdp_summary.
    name : str
        Base name for output files.
    output_dir : Path, optional
        Output directory. Defaults to results/pdp.
    """
    config = get_config()
    output_dir = output_dir or config.results_path / "pdp"
    output_dir.mkdir(parents=True, exist_ok=True)

    for feature, (grid_values, pdp_values) in pdp_results.items():
        df = pd.DataFrame({
            "grid": grid_values,
            "pdp": pdp_values
        })
        output_path = output_dir / f"{name}_{feature}_pdp.csv"
        df.to_csv(output_path, index=False)

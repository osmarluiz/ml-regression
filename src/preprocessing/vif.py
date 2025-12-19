"""Variance Inflation Factor (VIF) calculations for multicollinearity detection."""

from typing import List, Tuple
import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from ..config import get_config


def calculate_vif(X: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Variance Inflation Factor for all features.

    VIF measures multicollinearity. Values > 10 typically indicate
    problematic collinearity.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['feature', 'vif'] sorted by VIF descending.
    """
    # Add constant for VIF calculation
    X_with_const = X.copy()
    X_with_const.insert(0, "const", 1)

    vif_data = []
    for i, col in enumerate(X_with_const.columns):
        if col == "const":
            continue
        vif_value = variance_inflation_factor(X_with_const.values, i)
        vif_data.append({"feature": col, "vif": vif_value})

    vif_df = pd.DataFrame(vif_data)
    vif_df = vif_df.sort_values("vif", ascending=False).reset_index(drop=True)

    return vif_df


def remove_high_vif_features(
    X: pd.DataFrame,
    threshold: float = None,
    verbose: bool = True
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Iteratively remove features with VIF above threshold.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    threshold : float, optional
        VIF threshold. Defaults to config value.
    verbose : bool, default=True
        Whether to print removed features.

    Returns
    -------
    X_reduced : pd.DataFrame
        Feature matrix with high-VIF features removed.
    removed_features : list
        List of removed feature names.
    """
    config = get_config()
    threshold = threshold or config.feature_selection.vif_threshold

    X_current = X.copy()
    removed_features = []

    while True:
        vif_df = calculate_vif(X_current)
        max_vif = vif_df["vif"].max()

        if max_vif <= threshold:
            break

        # Remove feature with highest VIF
        worst_feature = vif_df.iloc[0]["feature"]
        removed_features.append(worst_feature)

        if verbose:
            print(f"Removing '{worst_feature}' with VIF={max_vif:.2f}")

        X_current = X_current.drop(columns=[worst_feature])

    return X_current, removed_features

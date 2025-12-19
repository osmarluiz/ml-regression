"""Residual analysis utilities."""

from typing import Optional, Dict
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ..config import get_config


def generate_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    coords: Optional[pd.DataFrame] = None,
    index: Optional[pd.Index] = None
) -> pd.DataFrame:
    """
    Generate residual analysis DataFrame.

    Parameters
    ----------
    y_true : np.ndarray
        True target values.
    y_pred : np.ndarray
        Predicted values.
    coords : pd.DataFrame, optional
        Coordinate columns (if coordinates enabled in config).
    index : pd.Index, optional
        Index for the DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with observed, predicted, residual, and optionally coordinates.
    """
    config = get_config()

    residuals = y_true - y_pred
    abs_residuals = np.abs(residuals)

    data = {
        "observed": y_true,
        "predicted": y_pred,
        "residual": residuals,
        "abs_residual": abs_residuals
    }

    # Add coordinates if available and enabled
    if config.coordinates.enabled and coords is not None:
        for col in config.coordinates.columns:
            if col in coords.columns:
                data[col] = coords[col].values

    df = pd.DataFrame(data, index=index)

    return df


def compute_residual_stats(residuals_df: pd.DataFrame) -> Dict[str, float]:
    """
    Compute summary statistics for residuals.

    Parameters
    ----------
    residuals_df : pd.DataFrame
        DataFrame from generate_residuals.

    Returns
    -------
    dict
        Summary statistics including R², MAE, RMSE, bias, etc.
    """
    y_true = residuals_df["observed"].values
    y_pred = residuals_df["predicted"].values
    residuals = residuals_df["residual"].values

    stats = {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "bias": np.mean(residuals),
        "residual_std": np.std(residuals),
        "residual_min": np.min(residuals),
        "residual_max": np.max(residuals),
        "residual_median": np.median(residuals)
    }

    return stats


def save_residuals(
    residuals_df: pd.DataFrame,
    name: str,
    output_dir=None
):
    """
    Save residuals to CSV file.

    Parameters
    ----------
    residuals_df : pd.DataFrame
        Residuals DataFrame.
    name : str
        Name for the output file.
    output_dir : Path, optional
        Output directory. Defaults to results/residuals.

    Returns
    -------
    Path
        Path to saved file.
    """
    config = get_config()
    output_dir = output_dir or config.results_path / "residuals"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{name}_residuals.csv"
    residuals_df.to_csv(output_path, index=False)

    return output_path
